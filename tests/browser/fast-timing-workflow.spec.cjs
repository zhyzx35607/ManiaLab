const { test, expect } = require('@playwright/test');

function project(id, title, analysis = null) {
  return {
    id, title, artist: 'Fast timing fixture', mode: 'audio', settings: { keys: 10 },
    variants: [], active: -1, charts: [], audio: `${id}.wav`, original: null,
    input_notes: [], audio_shift_ms: 0, analysis,
  };
}

function analysis(fast) {
  return {
    revision: 9, duration: 12, audio_sha256: 'a'.repeat(64), waveform: [0, .2, .4],
    candidates: [], timing_attacks: [], fast_timing_only: fast,
    tempo: { bpm: 120, offset: 0, division: 4, stable: !fast, reliability: 'fixture' },
  };
}

const audioFile = name => ({
  name, mimeType: 'audio/wav', buffer: Buffer.from('fast timing fixture audio'),
});

async function mockV32Ready(page) {
  await page.route('**/api/status', async route => {
    const response = await route.fetch();
    const status = await response.json();
    const current = status.engine?.v32_engine || status.v32_engine || {};
    status.engine = {
      ...(status.engine || {}),
      v32_engine: {
        ...current, available: true, runtime_available: true, install_available: false,
        models: { 'v32-mini': { ready: true }, v32: { ready: true } },
      },
    };
    status.v32_engine = status.engine.v32_engine;
    await route.fulfill({ response, json: status });
  });
}

test('single V32 uses fast timing and submits selected controls', async ({ page }) => {
  await mockV32Ready(page);
  let current = project('fast-single', 'Fast single');
  const requests = [];
  const v32GenerationRequests = [];
  await page.route('**/api/import', route => route.fulfill({ json: current }));
  await page.route('**/api/projects/fast-single/analyze', async route => {
    requests.push(route.request().postDataJSON());
    current = { ...current, analysis: analysis(requests.at(-1).engine === 'fast_timing') };
    return route.fulfill({ json: { id: `single-analysis-${requests.length}` } });
  });
  await page.route(/\/api\/jobs\/single-analysis-\d+$/, route => route.fulfill({ json: {
    status: 'done', progress: 100, message: 'fixture analysis complete',
  } }));
  await page.route('**/api/projects/fast-single/v32-generate', async route => {
    v32GenerationRequests.push(route.request().postDataJSON());
    return route.fulfill({ json: { id: `single-v32-generation-${v32GenerationRequests.length}` } });
  });
  await page.route(/\/api\/jobs\/single-v32-generation-\d+$/, route => route.fulfill({ json: {
    status: 'done', progress: 100, message: 'fixture V32 generation complete',
  } }));
  await page.route(/\/api\/projects\/fast-single$/, route => route.fulfill({ json: current }));

  await page.goto('/');
  await expect(page.locator('#singleEngine')).toHaveValue('v32-mini');
  await expect(page.locator('#v32KeyStyle')).toHaveValue('auto');
  await expect(page.locator('#v32CfgScale')).toHaveValue('1.0');
  await expect(page.locator('#motifMode')).toHaveValue('off');
  await expect(page.locator('#starLockEnabled')).not.toBeChecked();
  await expect(page.locator('#paragraphGuardEnabled')).not.toBeChecked();
  await expect(page.locator('#division')).toHaveValue('12');
  await page.locator('#files').setInputFiles(audioFile('fast-single.wav'));
  await expect(page.locator('#projectTitle')).toHaveText('Fast single');
  await expect(page.locator('#analyze')).toHaveText('V32 极速测拍线');
  await page.locator('.v32-panel').evaluate(element => { element.open = true; });
  await page.locator('#v32AdvancedControls > summary').click();
  await expect(page.locator('#v32TimingSource')).toHaveValue('local_timing');
  await expect(page.locator('#v32TimingSource option')).toHaveCount(2);
  await expect(page.locator('#v32PositiveRepetition')).not.toBeChecked();
  await expect(page.locator('#v32PositiveClean')).not.toBeChecked();
  await expect(page.locator('#v32PositiveProgression')).not.toBeChecked();
  await expect(page.locator('#v32SafetyFilters')).not.toBeChecked();
  await expect(page.locator('#v32ForceLoraDescriptors')).toBeHidden();
  await page.locator('#v32KeyStyle').selectOption('ln_mixed');
  await page.locator('#v32PositiveProgression').uncheck();
  await page.locator('#v32Symmetrical').check();
  await page.locator('#v32SafetyFilters').uncheck();
  await expect(page.locator('#starLockEnabled')).not.toBeChecked();
  await expect(page.locator('#paragraphGuardEnabled')).not.toBeChecked();
  await page.locator('#starLockEnabled').check();
  await page.locator('#paragraphGuardEnabled').check();
  await page.locator('#starLockEnabled').uncheck();
  await page.locator('#paragraphGuardEnabled').uncheck();
  await page.locator('#analyze').click();
  expect(requests[0]).toMatchObject({ engine: 'fast_timing' });
  await expect(page.locator('#v32TimingHint')).toBeVisible();
  await expect(page.locator('#v32TimingHint')).toContainText('勾选下方确认后再生成');
  await expect(page.locator('#generate')).toBeDisabled();
  await expect(page.locator('#timingConfirmed').locator('..')).toBeVisible();
  await page.locator('#timingConfirmed').check();
  await expect(page.locator('#generate')).toBeEnabled();
  await page.locator('#referenceTiming').evaluate(element => { element.closest('details').open = true; });
  await page.locator('#referenceTiming').fill('BPM: 150\nOffset: 37');
  await page.locator('#applyTiming').click();
  await expect(page.locator('#bpm')).toHaveValue('150');
  await expect(page.locator('#offset')).toHaveValue('37');
  await page.locator('#timingConfirmed').check();
  await page.locator('#generate').click();
  await expect.poll(() => v32GenerationRequests.length).toBe(1);
  expect(v32GenerationRequests[0]).toMatchObject({
    timing_source: 'local_timing', bpm: 150, offset: 37, timing_confirmed: true,
    force_lora_descriptors: false,
    key_style: 'ln_mixed',
    cfg_scale: 1.5,
    positive_descriptors: ['style/symmetrical'],
    symmetrical: true,
    negative_filters_enabled: false,
    star_lock_enabled: false,
    paragraph_guard_enabled: false,
  });

  await page.locator('#v32TimingSource').selectOption('v32_super');
  await expect(page.locator('#timingConfirmed')).not.toBeChecked();
  await page.locator('#generate').click();
  await expect.poll(() => v32GenerationRequests.length).toBe(2);
  expect(v32GenerationRequests[1].timing_source).toBe('v32_super');

  await expect(page.locator('#timingConfirmed').locator('..')).toBeHidden();
  await page.unrouteAll({ behavior: 'ignoreErrors' });
});

test('batch V32 analysis uses fast timing and forwards selected controls', async ({ page }) => {
  await mockV32Ready(page);
  const ids = ['fast-batch-a', 'fast-batch-b'];
  const projects = new Map(ids.map((id, index) => [id, project(id, `Fast batch ${index + 1}`)]));
  const analysisRequests = [];
  let generationRequest;
  let analysisNumber = 0;
  await page.route('**/api/import', async route => {
    const body = route.request().postData() || '';
    const id = ids.find(candidate => body.includes(`${candidate}.wav`));
    await route.fulfill({ json: projects.get(id) });
  });
  await page.route(/\/api\/projects\/(fast-batch-a|fast-batch-b)$/, route => {
    const id = new URL(route.request().url()).pathname.split('/').at(-1);
    return route.fulfill({ json: projects.get(id) });
  });
  await page.route('**/api/batch/analyze', async route => {
    analysisNumber += 1;
    const body = route.request().postDataJSON();
    analysisRequests.push(body);
    for (const id of body.projects) {
      const existing = projects.get(id);
      projects.set(id, { ...existing, analysis: analysis(body.engine === 'fast_timing') });
    }
    return route.fulfill({ json: {
      id: `fast-batch-analysis-${analysisNumber}`, status: 'queued', batch: true, progress: 0,
      items: body.projects.map(id => ({ project: id, title: projects.get(id).title, status: 'queued', progress: 0 })),
    } });
  });
  await page.route('**/api/jobs/fast-batch-analysis-*', async route => {
    return route.fulfill({ json: {
      id: 'fast-batch-analysis-1',
      status: 'done', batch: true, progress: 100, message: '批量分析完成',
      items: ids.map(id => ({
        project: id, title: projects.get(id).title, status: 'done', progress: 100,
        result: { candidates: 0, fast_timing_only: true },
      })),
    } });
  });
  await page.route('**/api/batch/generate', async route => {
    generationRequest = route.request().postDataJSON();
    return route.fulfill({ json: {
      id: 'fast-batch-generation', status: 'queued', batch: true, progress: 0,
      items: ids.map(id => ({ project: id, title: projects.get(id).title, status: 'queued', progress: 0 })),
    } });
  });
  await page.route('**/api/jobs/fast-batch-generation', route => route.fulfill({ json: {
    id: 'fast-batch-generation', status: 'done', batch: true, progress: 100,
    items: ids.map((id, index) => ({ project: id, title: projects.get(id).title, status: 'done', progress: 100,
      result: { candidate_id: String(index + 1).repeat(32) },
    })),
  } }));

  await page.goto('/');
  await page.locator('[data-work-mode="batch"]').click();
  await page.locator('#batchFiles').setInputFiles(ids.map(id => audioFile(`${id}.wav`)));
  await page.locator('#batchAnalyze').click();
  await expect(page.locator('#batchStatus')).toContainText('2/2 首成功');
  expect(analysisRequests[0]).toMatchObject({ engine: 'fast_timing' });
  await expect(page.locator('#batchGenerate')).toBeEnabled();
  await page.locator('#batchAdvancedV32 > summary').click();
  await expect(page.locator('#batchTimingConfirmed')).not.toBeChecked();
  await expect(page.locator('#batchTimingSource')).toHaveValue('local_timing');
  await expect(page.locator('#batchTimingSource option')).toHaveCount(2);
  await expect(page.locator('#batchPositiveRepetition')).not.toBeChecked();
  await expect(page.locator('#batchPositiveClean')).not.toBeChecked();
  await expect(page.locator('#batchPositiveProgression')).not.toBeChecked();
  await expect(page.locator('#batchSafetyFilters')).not.toBeChecked();
  await expect(page.locator('#batchForceLoraDescriptors')).toBeHidden();
  await expect(page.locator('#batchTimingConfirmed').locator('..')).toBeVisible();
  await expect(page.locator('#batchTimingConfirmHint')).toContainText('确认后生成');
  await expect(page.locator('#batchKeyStyle')).toHaveValue('auto');
  await expect(page.locator('#batchCfgScale')).toHaveValue('1.0');
  await expect(page.locator('#batchMotifMode')).toHaveValue('off');
  await expect(page.locator('#batchDivision')).toHaveValue('12');
  await page.locator('#batchKeyStyle').selectOption('ln_coordination');
  await page.locator('#batchPositiveClean').uncheck();
  await page.locator('#batchSymmetrical').check();
  await page.locator('#batchSafetyFilters').uncheck();
  await expect(page.locator('#batchStarLockEnabled')).not.toBeChecked();
  await expect(page.locator('#batchParagraphGuardEnabled')).not.toBeChecked();
  await page.locator('#batchStarLockEnabled').check();
  await page.locator('#batchParagraphGuardEnabled').check();
  await page.locator('#batchStarLockEnabled').uncheck();
  await page.locator('#batchParagraphGuardEnabled').uncheck();
  await page.locator('#batchTimingConfirmed').check();
  await page.locator('#batchGenerate').click();
  await expect.poll(() => generationRequest).toBeDefined();
  expect(generationRequest).toMatchObject({
    engine: 'v32-mini', key_style: 'ln_coordination',
    timing_source: 'local_timing', cfg_scale: 1.5,
    positive_descriptors: ['style/symmetrical'],
    symmetrical: true, negative_filters_enabled: false, force_lora_descriptors: false,
    star_lock_enabled: false, paragraph_guard_enabled: false,
    timing_confirmed: true,
  });

  await page.locator('#batchTimingSource').selectOption('v32_super');
  await page.locator('#batchGenerate').click();
  await expect.poll(() => generationRequest.timing_source).toBe('v32_super');
});
