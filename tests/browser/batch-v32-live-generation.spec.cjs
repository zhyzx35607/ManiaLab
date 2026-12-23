const { test, expect } = require('@playwright/test');
const fs = require('node:fs/promises');
const { crc32, inflateRawSync } = require('node:zlib');

function clickTrack(frequency) {
  const sampleRate = 22050;
  const seconds = 6;
  const sampleCount = sampleRate * seconds;
  const pcm = Buffer.alloc(sampleCount * 2);
  for (let sample = 0; sample < sampleCount; sample++) {
    const beatSample = sample % (sampleRate / 2);
    const pulseLength = Math.round(sampleRate * 0.07);
    let value = 0;
    if (beatSample < pulseLength) {
      const envelope = 1 - beatSample / pulseLength;
      value = Math.sin(2 * Math.PI * frequency * sample / sampleRate) * envelope * 12000;
    }
    pcm.writeInt16LE(Math.round(value), sample * 2);
  }

  const wav = Buffer.alloc(44 + pcm.length);
  wav.write('RIFF', 0);
  wav.writeUInt32LE(wav.length - 8, 4);
  wav.write('WAVEfmt ', 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(sampleRate, 24);
  wav.writeUInt32LE(sampleRate * 2, 28);
  wav.writeUInt16LE(2, 32);
  wav.writeUInt16LE(16, 34);
  wav.write('data', 36);
  wav.writeUInt32LE(pcm.length, 40);
  pcm.copy(wav, 44);
  return wav;
}

function verifiedZip(buffer) {
  expect(buffer.length).toBeGreaterThan(22);
  const end = buffer.length - 22;
  expect(buffer.readUInt32LE(end)).toBe(0x06054b50);
  const count = buffer.readUInt16LE(end + 10);
  let offset = buffer.readUInt32LE(end + 16);
  const members = new Map();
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
    expect([0, 8]).toContain(method);
    const data = method === 8 ? inflateRawSync(compressed) : compressed;
    expect(data.length).toBe(uncompressedSize);
    expect(crc32(data)).toBe(checksum);
    expect(members.has(name)).toBe(false);
    members.set(name, data);
    offset += 46 + nameLength + extraLength + commentLength;
  }
  expect(offset).toBe(end);
  return members;
}

function expectDefaultV32BatchOptions(payload) {
  expect(payload).toMatchObject({
    engine: 'v32-mini',
    model_variant: 'v32-mini',
    preset: 'hybrid_adaptive',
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
    generation_strategy: '7k_to_torosu',
    difficulty: 5.5,
    hold_note_ratio: 0.3,
    torosu_density: 'dense',
    torosu_ln_mode: 'keep',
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

test('default V32 batch generation uses the real Flask route and exports a playable OSZ', async ({ page }) => {
  test.setTimeout(90000);
  await page.goto('/');
  const token = await page.locator('meta[name="manialab-token"]').getAttribute('content');
  // This fixture replaces model inference only; the UI request still traverses Flask's API.
  const fixture = await page.request.post('/__fixture/enable-v32-inference', {
    headers: { 'X-ManiaLab-Token': token },
  });
  expect(fixture.status()).toBe(200);
  const generationErrors = [];
  page.on('response', response => {
    if (new URL(response.url()).pathname === '/api/batch/generate'
        && response.status() === 400) {
      generationErrors.push(response.status());
    }
  });

  await page.reload();
  await page.locator('[data-work-mode="batch"]').click();
  await page.locator('#batchFiles').setInputFiles([
    { name: 'Fixture Artist - RC4 Live One.wav', mimeType: 'audio/wav', buffer: clickTrack(660) },
    { name: 'Fixture Artist - RC4 Live Two.wav', mimeType: 'audio/wav', buffer: clickTrack(880) },
  ]);
  await expect(page.locator('#batchAnalyze')).toBeEnabled();
  await page.locator('#batchAnalyze').click();
  await expect(page.locator('#batchStatus')).toContainText('批次完成：2/2 首成功', {
    timeout: 45000,
  });
  await expect(page.locator('#batchGenerate')).toBeEnabled();
  await page.locator('#batchTimingConfirmed').check();

  const generateResponse = page.waitForResponse(response =>
    new URL(response.url()).pathname === '/api/batch/generate'
      && response.request().method() === 'POST',
  );
  await page.getByRole('button', { name: '统一预设并生成全部' }).click();
  const response = await generateResponse;
  expect(response.status()).toBe(200);
  const payload = response.request().postDataJSON();
  expectDefaultV32BatchOptions(payload);
  expect(generationErrors).toEqual([]);
  await expect(page.locator('#batchStatus')).toContainText('统一生成结束：2/2 首成功', {
    timeout: 60000,
  });

  const pack = page.locator('#batchDownloadPack');
  await expect(pack).toBeVisible();
  const href = await pack.getAttribute('href');
  expect(href).toMatch(/^\/api\/batch\/export-pack\?/);
  const downloadPromise = page.waitForEvent('download');
  await pack.click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toMatch(/\.osz$/i);
  const downloaded = await fs.readFile(await download.path());
  const responseBytes = await page.request.get(download.url());
  expect(responseBytes.status()).toBe(200);
  const members = verifiedZip(downloaded);
  expect([...verifiedZip(await responseBytes.body()).keys()].sort()).toEqual(
    [...members.keys()].sort(),
  );

  const charts = [...members].filter(([name]) => name.toLowerCase().endsWith('.osu'));
  expect(charts).toHaveLength(2);
  const audioNames = [];
  for (const [, bytes] of charts) {
    const chart = bytes.toString('utf8');
    expect(chart).toMatch(/^\[HitObjects\]\r?\n\d+,\d+,\d+,/m);
    const audioName = chart.match(/^AudioFilename:\s*([^\r\n]+)/m)?.[1];
    expect(audioName).toBeTruthy();
    expect(members.has(audioName)).toBe(true);
    audioNames.push(audioName);
  }
  expect(new Set(audioNames).size).toBe(2);
});
