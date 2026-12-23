const { test, expect } = require('@playwright/test');
const { createHash } = require('node:crypto');
const fs = require('node:fs/promises');
const { crc32, inflateRawSync } = require('node:zlib');

function track(frequency) {
  const rate = 22050;
  const seconds = 6;
  const pcm = Buffer.alloc(rate * seconds * 2);
  const pulseLength = Math.round(rate * 0.07);
  for (let sample = 0; sample < rate * seconds; sample++) {
    const beatSample = sample % (rate / 2);
    const envelope = beatSample < pulseLength ? 1 - beatSample / pulseLength : 0;
    const value = Math.sin(2 * Math.PI * frequency * sample / rate) * envelope * 12000;
    pcm.writeInt16LE(Math.round(value), sample * 2);
  }
  const wav = Buffer.alloc(44 + pcm.length);
  wav.write('RIFF', 0);
  wav.writeUInt32LE(wav.length - 8, 4);
  wav.write('WAVEfmt ', 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(rate, 24);
  wav.writeUInt32LE(rate * 2, 28);
  wav.writeUInt16LE(2, 32);
  wav.writeUInt16LE(16, 34);
  wav.write('data', 36);
  wav.writeUInt32LE(pcm.length, 40);
  pcm.copy(wav, 44);
  return wav;
}

function verifyZip(buffer) {
  expect(buffer.length).toBeGreaterThan(22);
  const end = buffer.length - 22;
  expect(buffer.readUInt32LE(end)).toBe(0x06054b50);
  const count = buffer.readUInt16LE(end + 10);
  let offset = buffer.readUInt32LE(end + 16);
  const files = new Map();
  for (let index = 0; index < count; index++) {
    expect(buffer.readUInt32LE(offset)).toBe(0x02014b50);
    const method = buffer.readUInt16LE(offset + 10);
    const checksum = buffer.readUInt32LE(offset + 16);
    const compressedSize = buffer.readUInt32LE(offset + 20);
    const uncompressedSize = buffer.readUInt32LE(offset + 24);
    const nameLength = buffer.readUInt16LE(offset + 28);
    const extraLength = buffer.readUInt16LE(offset + 30);
    const commentLength = buffer.readUInt16LE(offset + 32);
    const localOffset = buffer.readUInt32LE(offset + 42);
    const name = buffer.toString('utf8', offset + 46, offset + 46 + nameLength);
    expect(buffer.readUInt32LE(localOffset)).toBe(0x04034b50);
    const dataStart = localOffset + 30
      + buffer.readUInt16LE(localOffset + 26)
      + buffer.readUInt16LE(localOffset + 28);
    const compressed = buffer.subarray(dataStart, dataStart + compressedSize);
    const data = method === 8 ? inflateRawSync(compressed) : compressed;
    expect([0, 8]).toContain(method);
    expect(data.length).toBe(uncompressedSize);
    expect(crc32(data)).toBe(checksum);
    expect(files.has(name)).toBe(false);
    files.set(name, data);
    offset += 46 + nameLength + extraLength + commentLength;
  }
  expect(offset).toBe(end);
  return files;
}

async function verifyOriginalAudio(page, zipBytes, projectId) {
  const project = await (await page.request.get(`/api/projects/${projectId}`)).json();
  const expected = project.analysis.audio_sha256;
  const files = verifyZip(zipBytes);
  const charts = [...files].filter(([name]) => name.endsWith('.osu'));
  expect(charts.length).toBeGreaterThan(0);
  for (const [, content] of charts) {
    const text = content.toString('utf8');
    expect(text).toMatch(/^\[HitObjects\]\r?\n\d+,\d+,\d+,/m);
    const audioName = text.match(/^AudioFilename:\s*([^\r\n]+)/m)?.[1];
    expect(audioName).toBeTruthy();
    expect(files.has(audioName)).toBe(true);
    expect(createHash('sha256').update(files.get(audioName)).digest('hex')).toBe(expected);
  }
}

async function verifyKiaiTiming(page, zipBytes, projectId) {
  const project = await (await page.request.get(`/api/projects/${projectId}`)).json();
  const candidate = project.variants[project.active];
  const expected = candidate.native_timing_points.filter(line => line.trim());
  const files = verifyZip(zipBytes);
  const chartName = [...files.keys()].find(name => name.endsWith('.osu'));
  const rows = chartName ? files.get(chartName).toString('utf8').split(/\r?\n/) : [];
  const timingStart = rows.indexOf('[TimingPoints]') + 1;
  const timing = [];
  if (timingStart > 0) {
    for (const line of rows.slice(timingStart)) {
      if (!line.trim() || line.startsWith('[')) break;
      timing.push(line);
    }
  }
  expect(timing).toEqual(expected);
  expect(timing.filter(line => line.split(',')[6]?.trim() === '1')).toEqual(
    expected.filter(line => line.split(',')[6]?.trim() === '1'),
  );
  expect(timing).toContain('2000,-100,4,2,0,100,0,1');
  expect(timing).toContain('4000,-100,4,2,0,100,0,0');
  const editorStart = rows.indexOf('[Editor]') + 1;
  const editorRows = [];
  if (editorStart > 0) {
    for (const line of rows.slice(editorStart)) {
      if (!line.trim() || line.startsWith('[')) break;
      editorRows.push(line);
    }
  }
  const bookmarkRow = editorRows.find(line => line.startsWith('Bookmarks:'));
  const bookmarks = bookmarkRow
    ? bookmarkRow.slice('Bookmarks:'.length).split(',').filter(Boolean).map(Number)
    : [];
  expect(bookmarks).toEqual(candidate.report.v32.structure_bookmarks || []);
  expect(bookmarks.length).toBeLessThanOrEqual(3);
}

function timingRowsFromChart(text) {
  const rows = text.split(/\r?\n/);
  const timingStart = rows.indexOf('[TimingPoints]') + 1;
  const timing = [];
  if (timingStart > 0) {
    for (const line of rows.slice(timingStart)) {
      if (!line.trim() || line.startsWith('[')) break;
      timing.push(line);
    }
  }
  return timing;
}

function expectDefaultV32Options(payload) {
  expect(payload).toMatchObject({
    timing_source: 'local_timing',
    timeshift_bias: 0.4,
    vocal_boost_mode: 'demucs',
    vocal_gap_fill: true,
    pattern_composer_mode: 'ranked_composer',
    ranked_polish_mode: 'balanced',
    auto_kiai: true,
    key_style: 'auto',
    cfg_scale: 1,
    positive_descriptors: [],
    force_lora_descriptors: false,
    symmetrical: false,
    negative_filters_enabled: false,
    star_lock_enabled: false,
    paragraph_guard_enabled: false,
    anti_capsule_mode: 'off',
    motif_mode: 'off',
    leak_radar: false,
  });
}

test.afterEach(async ({ page }) => {
  const token = await page.locator('meta[name="manialab-token"]')
    .getAttribute('content').catch(() => null);
  if (token) {
    await page.request.post('/__fixture/disable-v32-inference', {
      headers: { 'X-ManiaLab-Token': token },
    });
  }
});

test('single and batch live V32 routes accept default anti-leak options and export original audio', async ({ page }) => {
  test.setTimeout(120000);
  await page.goto('/');
  const token = await page.locator('meta[name="manialab-token"]').getAttribute('content');
  const headers = { 'X-ManiaLab-Token': token };
  // Keep the Flask/API/UI path live; only V32 model inference is replaced by the fixture.
  const enabled = await page.request.post('/__fixture/enable-v32-inference', { headers });
  expect(enabled.status()).toBe(200);
  await page.reload();

  const errors = [];
  const generationPayloads = [];
  page.on('response', response => {
    const path = new URL(response.url()).pathname;
    if (response.status() === 400
        && (path.endsWith('/v32-generate') || path.endsWith('/v32/generate')
            || path === '/api/batch/generate')) errors.push({ path, status: response.status() });
    if ((path.endsWith('/v32-generate') || path.endsWith('/v32/generate')
        || path === '/api/batch/generate') && response.request().method() === 'POST') {
      generationPayloads.push({ path, payload: response.request().postDataJSON() });
    }
  });

  await page.locator('#recent').selectOption({ label: 'UI synthetic' });
  const singleId = await page.locator('#recent').inputValue();
  await page.locator('#preset').selectOption('hybrid_adaptive');
  await page.locator('.v32-panel').evaluate(element => { element.open = true; });
  await page.locator('#generate').click();
  await expect(page.locator('#message')).toContainText('V32 候选已保存', { timeout: 60000 });
  const singlePayload = generationPayloads.find(row => row.path.endsWith('/v32-generate'))?.payload;
  expectDefaultV32Options(singlePayload);
  expect(singlePayload).toMatchObject({
    model_variant: 'v32-mini',
    preset: 'hybrid_adaptive',
    generation_strategy: '7k_to_torosu',
    difficulty: 5.5,
    mania_column_temperature: 1,
    torosu_density: 'dense',
    torosu_ln_mode: 'keep',
    metadata: { creator: 'zhyzx35607', version_suffix: '' },
    timing_confirmed: false,
  });
  const forcedArc = await page.request.post('/__fixture/force-ranked-chorus', { headers });
  expect(forcedArc.status()).toBe(200);
  const singleAliasResponse = await page.request.post(
    `/api/projects/${singleId}/v32/generate`,
    {
      headers,
      data: {
        ...singlePayload,
        metadata: { ...singlePayload.metadata, version_suffix: 'RC5 live route' },
      },
    },
  );
  expect(singleAliasResponse.status()).toBe(200);
  const singleAliasJobId = (await singleAliasResponse.json()).id;
  let singleAliasJob;
  for (let attempt = 0; attempt < 120; attempt++) {
    singleAliasJob = await (await page.request.get(`/api/jobs/${singleAliasJobId}`)).json();
    if (!['queued', 'running'].includes(singleAliasJob.status)) break;
    await page.waitForTimeout(250);
  }
  expect(singleAliasJob.status).toBe('done');
  const singleExport = await page.request.get(`/api/projects/${singleId}/export/osz`);
  expect(singleExport.status()).toBe(200);
  const singleBytes = await singleExport.body();
  await verifyOriginalAudio(page, singleBytes, singleId);
  await verifyKiaiTiming(page, singleBytes, singleId);

  await page.locator('[data-work-mode="batch"]').click();
  await page.locator('#batchFiles').setInputFiles([
    { name: 'RC5 Live Artist - First.wav', mimeType: 'audio/wav', buffer: track(660) },
    { name: 'RC5 Live Artist - Second.wav', mimeType: 'audio/wav', buffer: track(880) },
  ]);
  await expect(page.locator('#batchAnalyze')).toBeEnabled();
  await page.locator('#batchAnalyze').click();
  await expect(page.locator('#batchStatus')).toContainText('批次完成：2/2 首成功', {
    timeout: 60000,
  });
  await expect(page.locator('#batchGenerate')).toBeEnabled();
  await page.locator('#batchTimingConfirmed').check();
  const batchResponse = page.waitForResponse(response =>
    new URL(response.url()).pathname === '/api/batch/generate'
      && response.request().method() === 'POST',
  );
  await page.getByRole('button', { name: '统一预设并生成全部' }).click();
  const response = await batchResponse;
  expect(response.status()).toBe(200);
  const batchPayload = response.request().postDataJSON();
  expectDefaultV32Options(batchPayload);
  expect(batchPayload).toMatchObject({
    engine: 'v32-mini',
    model_variant: 'v32-mini',
    preset: 'hybrid_adaptive',
    generation_strategy: '7k_to_torosu',
    difficulty: 5.5,
    cfg_scale: 1,
    hold_note_ratio: 0.3,
    torosu_density: 'dense',
    torosu_ln_mode: 'keep',
    scribe: 'zhyzx35607',
    version_suffix: '',
    timing_confirmed: true,
  });
  const batchJobId = (await response.json()).id;
  await expect(page.locator('#batchStatus')).toContainText('统一生成结束：2/2 首成功', {
    timeout: 60000,
  });
  const pack = page.locator('#batchDownloadPack');
  await expect(pack).toBeVisible();
  const href = await pack.getAttribute('href');
  const downloadPromise = page.waitForEvent('download');
  await pack.click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toMatch(/\.osz$/i);
  const bytes = await fs.readFile(await download.path());
  expect((await page.request.get(download.url())).status()).toBe(200);
  const files = verifyZip(bytes);
  const chartMembers = [...files].filter(([name]) => name.endsWith('.osu'));
  expect(chartMembers).toHaveLength(2);
  const job = await (await page.request.get(`/api/jobs/${batchJobId}`)).json();
  expect(job.status).toBe('done');
  const expectedAudioHashes = new Set();
  const expectedProjectsByAudioHash = new Map();
  for (const item of job.items) {
    const project = await (await page.request.get(`/api/projects/${item.project}`)).json();
    const audioHash = project.analysis.audio_sha256;
    expectedAudioHashes.add(audioHash);
    expectedProjectsByAudioHash.set(audioHash, project);
  }
  const exportedAudioHashes = new Set();
  for (const [, content] of chartMembers) {
    const text = content.toString('utf8');
    expect(text).toMatch(/^\[HitObjects\]\r?\n\d+,\d+,\d+,/m);
    const audioName = text.match(/^AudioFilename:\s*([^\r\n]+)/m)?.[1];
    expect(audioName).toBeTruthy();
    expect(files.has(audioName)).toBe(true);
    const audioHash = createHash('sha256').update(files.get(audioName)).digest('hex');
    exportedAudioHashes.add(audioHash);
    const project = expectedProjectsByAudioHash.get(audioHash);
    expect(project).toBeTruthy();
    const candidate = project.variants[project.active];
    const timing = timingRowsFromChart(text);
    expect(timing).toEqual(candidate.native_timing_points.filter(line => line.trim()));
    expect(timing).toContain('2000,-100,4,2,0,100,0,1');
    expect(timing).toContain('4000,-100,4,2,0,100,0,0');
  }
  const generatedRows = generationPayloads.filter(row => row.path === '/api/batch/generate');
  expect(generatedRows).toHaveLength(1);
  expect(errors).toEqual([]);
  expect(exportedAudioHashes).toEqual(expectedAudioHashes);
  expect(href).toMatch(/^\/api\/batch\/export-pack\?/);
});
