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

test('single V32 uses fast timing and traditional generation waits for full analysis', async ({ page }) => {
  await mockV32Ready(page);
  let current = project('fast-single', 'Fast single');
  const requests = [];
  const v32GenerationRequests=[];
  await page.route('**/api/import', route => route.fulfill({ json: current }));
  await page.route('**/api/projects/fast-single/analyze', async route => {
    requests.push(route.request().postDataJSON());
    const isFast = requests.at(-1).engine === 'fast_timing';
    current = { ...current, analysis: analysis(isFast) };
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
  await page.locator('#v32TimingGroup > summary').click();
  await page.locator('#v32PatternGroup > summary').click();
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
  await page.evaluate(() => {
    window.pianoSelection = () => 'specialist';
    window.guitarSelection = () => ({ guitar_engine: 'fl', allow_guitar_predicted_releases: true });
    window.instrumentSelection = () => ({ instrument_engine: 'tsumugi', allow_predicted_releases: true });
  });
  await page.locator('#analyze').click();
  await expect(page.locator('#message')).toContainText('未运行 Basic Pitch');
  expect(requests[0]).toMatchObject({ engine: 'fast_timing' });
  expect(requests[0]).not.toHaveProperty('piano_engine');
  expect(requests[0]).not.toHaveProperty('guitar_engine');
  expect(requests[0]).not.toHaveProperty('instrument_engine');
  await expect(page.locator('#v32TimingHint')).toBeVisible();
  await expect(page.locator('#v32TimingHint')).toContainText('仍可直接生成');
  await expect(page.locator('#generate')).toBeEnabled();
  await expect(page.locator('#timingConfirmed').locator('..')).toBeHidden();
  await page.locator('#referenceTiming').evaluate(element => { element.closest('details').open = true; });
  await page.locator('#referenceTiming').fill('BPM: 150\nOffset: 37');
  await page.locator('#applyTiming').click();
  await expect(page.locator('#bpm')).toHaveValue('150');
  await expect(page.locator('#offset')).toHaveValue('37');
  await page.locator('#generate').click();
  await expect.poll(() => v32GenerationRequests.length).toBe(1);
  expect(v32GenerationRequests[0]).toMatchObject({
    timing_source: 'local_timing', bpm: 150, offset: 37, timing_confirmed: false,
    force_lora_descriptors: false,
  });

  await page.locator('#singleEngine').selectOption('traditional');
  await expect(page.locator('#generate')).toBeDisabled();
  expect(await page.locator('.v32-panel .v32-native-controls')
    .evaluateAll(elements => elements.every(element => element.classList.contains('hidden')))).toBe(true);
  await expect(page.locator('#v32KeyStyle')).toBeHidden();
  await expect(page.locator('#paragraphGuardEnabled')).toBeHidden();
  await expect(page.locator('#fastTimingNote')).toContainText('传统 CPU 生谱已停用');
  await expect(page.locator('#analyze')).toHaveText('补跑完整传统采音');
  const fullAnalysisEngine = await page.locator('#analysisEngine').inputValue();
  await page.locator('#analyze').click();
  await expect(page.locator('#generate')).toBeEnabled();
  expect(requests[1]).toMatchObject({
    engine: fullAnalysisEngine, piano_engine: 'specialist', guitar_engine: 'fl', instrument_engine: 'tsumugi',
  });

  await page.locator('#singleEngine').selectOption('v32-mini');
  await expect(page.locator('#timingConfirmed')).not.toBeChecked();
  await page.locator('#generate').click();
  await expect.poll(() => v32GenerationRequests.length).toBe(2);
  expect(v32GenerationRequests[1]).toMatchObject({
    timing_source: 'local_timing',
    key_style: 'ln_mixed',
    cfg_scale: 1.5,
    positive_descriptors: ['style/symmetrical'],
    symmetrical: true,
    negative_filters_enabled: false,
    force_lora_descriptors: false,
    star_lock_enabled: false,
    paragraph_guard_enabled: false,
  });

  await page.locator('#v32TimingSource').selectOption('v32_super');
  await expect(page.locator('#timingConfirmed')).not.toBeChecked();
  await page.locator('#generate').click();
  await expect.poll(() => v32GenerationRequests.length).toBe(3);
  expect(v32GenerationRequests[2].timing_source).toBe('v32_super');

  await expect(page.locator('#timingConfirmed').locator('..')).toBeHidden();
  await page.unrouteAll({ behavior: 'ignoreErrors' });
});

test('batch V32 analysis uses fast timing, then full traditional analysis unlocks generation', async ({ page }) => {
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
    const url = new URL(route.request().url());
    const full = url.pathname.endsWith('fast-batch-analysis-2');
    return route.fulfill({ json: {
      id: full ? 'fast-batch-analysis-2' : 'fast-batch-analysis-1',
      status: 'done', batch: true, progress: 100, message: '批量分析完成',
      items: ids.map(id => ({
        project: id, title: projects.get(id).title, status: 'done', progress: 100,
        result: { candidates: full ? 18 : 0, fast_timing_only: !full },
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
  await page.locator('#batchGridGroup > summary').click();
  await page.locator('#batchPatternGroup > summary').click();
  await expect(page.locator('#batchTimingConfirmed')).not.toBeChecked();
  await expect(page.locator('#batchTimingSource')).toHaveValue('local_timing');
  await expect(page.locator('#batchTimingSource option')).toHaveCount(2);
  await expect(page.locator('#batchPositiveRepetition')).not.toBeChecked();
  await expect(page.locator('#batchPositiveClean')).not.toBeChecked();
  await expect(page.locator('#batchPositiveProgression')).not.toBeChecked();
  await expect(page.locator('#batchSafetyFilters')).not.toBeChecked();
  await expect(page.locator('#batchForceLoraDescriptors')).toBeHidden();
  await expect(page.locator('#batchTimingConfirmed').locator('..')).toBeHidden();
  await expect(page.locator('#batchTimingConfirmHint')).toContainText('仍可统一生成');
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
  await page.locator('#batchGenerate').click();
  await expect.poll(() => generationRequest).toBeDefined();
  expect(generationRequest).toMatchObject({
    engine: 'v32-mini', key_style: 'ln_coordination',
    timing_source: 'local_timing', cfg_scale: 1.5,
    positive_descriptors: ['style/symmetrical'],
    symmetrical: true, negative_filters_enabled: false, force_lora_descriptors: false,
    star_lock_enabled: false, paragraph_guard_enabled: false,
  });

  await page.locator('#batchTimingSource').selectOption('v32_super');
  await page.locator('#batchGenerate').click();
  await expect.poll(() => generationRequest.timing_source).toBe('v32_super');

  await page.locator('#batchEngine').selectOption('traditional');
  await expect(page.locator('#batchGenerate')).toBeDisabled();
  expect(await page.locator('.batch-panel .v32-native-controls')
    .evaluateAll(elements => elements.every(element => element.classList.contains('hidden')))).toBe(true);
  await expect(page.locator('#batchKeyStyle')).toBeHidden();
  await expect(page.locator('#batchParagraphGuardEnabled')).toBeHidden();
  await expect(page.locator('#batchCompleteAnalysis')).toBeVisible();
  await page.locator('#batchCompleteAnalysis').click();
  await expect(page.locator('#batchGenerate')).toBeEnabled();
  await expect(page.locator('#batchCompleteAnalysis')).toBeHidden();
  expect(analysisRequests[1]).toMatchObject({
    projects: ids, engine: await page.locator('#analysisEngine').inputValue(),
  });
});

test('one successful fast song can be upgraded through the single-project route', async ({ page }) => {
  await mockV32Ready(page);
  const ids = ['one-fast-song', 'one-failed-song'];
  const projects = new Map(ids.map((id, index) => [id, project(id, `Single fallback ${index + 1}`)]));
  let fullAnalysisRequest;
  await page.route('**/api/import', async route => {
    const body = route.request().postData() || '';
    const id = ids.find(candidate => body.includes(`${candidate}.wav`));
    await route.fulfill({ json: projects.get(id) });
  });
  await page.route('**/api/batch/analyze', route => route.fulfill({ json: {
    id: 'one-fast-batch', status: 'queued', batch: true, progress: 0,
    items: ids.map(id => ({ project: id, status: 'queued', progress: 0 })),
  } }));
  await page.route('**/api/jobs/one-fast-batch', route => route.fulfill({ json: {
    id: 'one-fast-batch', status: 'done', batch: true, progress: 100,
    items: [
      { project: ids[0], title: 'Single fallback 1', status: 'done', progress: 100,
        result: { fast_timing_only: true } },
      { project: ids[1], title: 'Single fallback 2', status: 'error', progress: 100, message: 'fixture failure' },
    ],
  } }));
  await page.route(`**/api/projects/${ids[0]}/analyze`, async route => {
    fullAnalysisRequest = route.request().postDataJSON();
    projects.set(ids[0], { ...projects.get(ids[0]), analysis: analysis(false) });
    return route.fulfill({ json: { id: 'one-song-full-analysis' } });
  });
  await page.route('**/api/jobs/one-song-full-analysis', route => route.fulfill({ json: {
    id: 'one-song-full-analysis', status: 'done', progress: 100, message: '完整分析完成',
  } }));
  await page.route(/\/api\/projects\/(one-fast-song|one-failed-song)$/, route => {
    const id = new URL(route.request().url()).pathname.split('/').at(-1);
    return route.fulfill({ json: projects.get(id) });
  });

  await page.goto('/');
  await page.locator('[data-work-mode="batch"]').click();
  await page.locator('#batchFiles').setInputFiles(ids.map(id => audioFile(`${id}.wav`)));
  await page.locator('#batchAnalyze').click();
  await expect(page.locator('#batchGenerate')).toBeEnabled();
  await page.locator('#batchEngine').selectOption('traditional');
  await expect(page.locator('#batchGenerate')).toBeDisabled();
  await page.locator('#batchCompleteAnalysis').click();
  await expect(page.locator('#batchGenerate')).toBeEnabled();
  expect(fullAnalysisRequest.engine).toBe(await page.locator('#analysisEngine').inputValue());
});

test('persistent fast-analysis resume retains per-project timing mode and offers traditional completion', async ({ page }) => {
  await mockV32Ready(page);
  const ids = ['resume-fast-a', 'resume-fast-b'];
  const titles = ['Resume Fast A', 'Resume Fast B'];
  let resumeBody;
  const summary = {
    id: 'persisted-fast-batch', resume_kind: 'analysis', status: 'interrupted',
    resume_available: true, reconnect_available: false, view_results_available: false,
    items: [
      { project: ids[0], title: titles[0], status: 'done', progress: 100,
        result: { fast_timing_only: true } },
      { project: ids[1], title: titles[1], status: 'interrupted', progress: 0 },
    ],
  };
  await page.route('**/api/batch/jobs?limit=12', route => route.fulfill({ json: { items: [summary] } }));
  await page.route('**/api/batch/jobs/persisted-fast-batch', route => route.fulfill({ json: summary }));
  await page.route('**/api/batch/jobs/persisted-fast-batch/resume', async route => {
    resumeBody = route.request().postDataJSON();
    return route.fulfill({ json: {
      id: 'resumed-fast-analysis', status: 'queued', batch: true, progress: 0,
      items: [{ project: ids[1], title: titles[1], status: 'queued', progress: 0 }],
    } });
  });
  await page.route('**/api/jobs/resumed-fast-analysis', route => route.fulfill({ json: {
    id: 'resumed-fast-analysis', status: 'done', batch: true, progress: 100,
    items: [{ project: ids[1], title: titles[1], status: 'done', progress: 100,
      result: { fast_timing_only: true } }],
  } }));

  await page.goto('/');
  await page.locator('[data-work-mode="batch"]').click();
  await expect(page.locator('#batchHistory [data-resume-batch="persisted-fast-batch"]')).toBeVisible();
  await page.locator('#batchEngine').selectOption('traditional');
  await page.locator('#batchHistory [data-resume-batch="persisted-fast-batch"]').click();
  await expect(page.locator('#batchCompleteAnalysis')).toBeVisible();
  await expect(page.locator('#batchGenerate')).toBeDisabled();
  expect(resumeBody).toEqual({});
});
