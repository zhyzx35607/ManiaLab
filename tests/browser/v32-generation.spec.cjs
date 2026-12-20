const { test, expect } = require('@playwright/test');

const v32Status = {
  available: true,
  source_available: true,
  runtime_available: true,
  device: {
    type: 'cuda',
    name: 'RTX 4050',
    memory_gib: 6,
    precision: 'bf16',
    fast_decoder_loop: true,
  },
  models: {
    v32: { ready: true, revision: '74f22583400d' },
    'v32-mini': { ready: true, revision: '7807f0dc70ca' },
  },
  lora: { loaded: false, path: null },
  separation_available: true,
};

async function openV32Project(page, { canInstall = false, separationAvailable = true } = {}) {
  const response = await page.request.get('/api/status');
  const status = await response.json();
  status.v32_engine = {
    ...v32Status,
    available: !canInstall,
    source_available: !canInstall,
    runtime_available: !canInstall,
    install_available: canInstall,
    separation_available: separationAvailable,
  };
  await page.route('**/api/status', route => {
    return route.fulfill({ json: status });
  });
  await page.goto('/');
  await expect(page.locator('#recent option')).toContainText(['UI synthetic']);
  await page.locator('#recent').selectOption({ label: 'UI synthetic' });
  await expect(page.locator('#projectTitle')).toHaveText('UI synthetic');
  await page.locator('#preset').selectOption('hybrid_adaptive');
  await page.locator('.v32-panel').evaluate(node => { node.open = true; });
  await expect(page.locator('#v32Status')).toContainText('RTX 4050');
  if (canInstall) {
    await expect(page.locator('#v32Install')).toBeVisible();
  } else {
    await expect(page.locator('#generate')).toBeEnabled();
  }
  return page.locator('#recent').inputValue();
}

test('V32 controls submit the selected model and generation settings through the task queue', async ({ page }) => {
  const projectId = await openV32Project(page);
  await page.locator('#v32AdvancedControls > summary').click();
  await page.locator('#v32ModelGroup > summary').click();
  await page.locator('#v32TimingGroup > summary').click();
  await page.locator('#v32PatternGroup > summary').click();
  await page.locator('#v32TimingSource').selectOption('local_timing');
  await expect(page.locator('#timingConfirmed')).not.toBeChecked();
  await expect(page.locator('#v32SafetyFilters')).not.toBeChecked();
  let submitted;
  await page.route(`**/api/projects/${projectId}/v32-generate`, async route => {
    submitted = route.request().postDataJSON();
    await route.fulfill({ json: { id: 'v32-ui-job' } });
  });
  await page.route('**/api/jobs/v32-ui-job', route => route.fulfill({
    json: { id: 'v32-ui-job', status: 'done', progress: 100, message: '完成' },
  }));
  await page.locator('#v32Model').selectOption('v32-mini');
  await page.locator('#v32Strategy').selectOption('native');
  await page.locator('#v32Density').selectOption('more-dense');
  await page.locator('#v32Difficulty').fill('6.2');
  await page.locator('#v32CfgScale').fill('1.4');
  await page.locator('#singleMultiKeysetDrawer > summary').click();
  await page.locator('[name="singleKeyset"][value="7"]').check();
  await page.locator('#v32HoldRatio').fill('0.65');
  await page.locator('#v32Temperature').fill('1.3');
  await page.locator('#singleLoraAdvanced > summary').click();
  await page.locator('#v32LoraPath').fill('models/10k-lora');
  await expect(page.locator('#v32ForceLoraDescriptors')).toBeHidden();
  await page.route('**/api/v32/lora-check', route => route.fulfill({
    json: { base_model: 'v32-mini', compatible: true },
  }));
  await page.locator('#verifySingleLora').click();
  await expect(page.locator('#v32ForceLoraDescriptors')).toBeVisible();
  await expect(page.locator('#v32ForceLoraDescriptors')).not.toBeChecked();
  await expect(page.locator('#v32LoraDescriptorHint')).toContainText('默认不注入已选标签或年份');
  await expect(page.locator('#generate')).toBeEnabled();

  await page.locator('#generate').click();

  await expect.poll(() => submitted).toBeDefined();
  await expect.poll(() => submitted).toEqual({
    preset: 'hybrid_adaptive',
    keys: 7,
    keysets: [7, 10],
    key_layout: '7k_3_1_3',
    bpm: 120,
    offset: 0,
    division: 12,
    audio_shift_ms: 0,
    model_variant: 'v32-mini',
    generation_strategy: 'native',
    torosu_density: 'more-dense',
    torosu_keep_jacks: true,
    torosu_ln_mode: 'keep',
    anti_capsule_mode: 'off',
    motif_mode: 'off',
    leak_radar: false,
    mapper_style: 'auto',
    key_style: 'auto',
    timing_source: 'local_timing',
    timeshift_bias: 0.4,
    vocal_boost_mode: 'demucs',
    vocal_gap_fill: true,
    pattern_composer_mode: 'ranked_composer',
    ranked_polish_mode: 'balanced',
    auto_kiai: true,
    positive_descriptors: [],
    symmetrical: false,
    negative_filters_enabled: false,
    force_lora_descriptors: false,
    star_lock_enabled: false,
    paragraph_guard_enabled: false,
    difficulty: 6.2,
    cfg_scale: 1.4,
    hold_note_ratio: 0.65,
    mania_column_temperature: 1.3,
    lora_path: 'models/10k-lora',
    metadata: { creator: 'zhyzx35607', version_suffix: '' },
    timing_confirmed: false,
  });
  await expect(page.locator('#job')).toHaveClass(/hidden/);
});

test('the visible full-song style controls the primary generation action', async ({ page }) => {
  const projectId = await openV32Project(page);
  await page.locator('#singleEngine').selectOption('sculptural');
  await expect(page.locator('#sculpturalControls')).toBeVisible();
  await expect(page.locator('#v32Panel')).toBeHidden();
  await expect(page.locator('#generate')).toHaveText(/生成全曲构型谱面/);
  await expect(page.locator('#generate')).toBeEnabled();

  let submitted;
  await page.route(`**/api/projects/${projectId}/generate`, async route => {
    submitted = route.request().postDataJSON();
    await route.fulfill({ json: { id: 'sculptural-ui-job' } });
  });
  await page.route('**/api/jobs/sculptural-ui-job', route => route.fulfill({
    json: { id: 'sculptural-ui-job', status: 'done', progress: 100, message: '完成' },
  }));
  await page.locator('#sculpturalStyle').selectOption('legato_release');
  await page.locator('#generate').click();

  await expect.poll(() => submitted).toMatchObject({
    mode: 'sculptural',
    sculptural_style: 'legato_release',
    target_difficulty: 5.5,
  });
});

test('unstable local V32 timing must be confirmed before the main generator is enabled', async ({ page }) => {
  const projectId = await openV32Project(page);
  const project = await page.evaluate(async id => {
    const response = await fetch(`/api/projects/${id}`);
    return response.json();
  }, projectId);
  project.analysis.tempo.stable = false;
  await page.route(`**/api/projects/${projectId}`, route => route.fulfill({ json: project }));
  await page.reload();
  await page.locator('#recent').selectOption(projectId);
  await expect(page.locator('#generate')).toBeDisabled();
  await expect(page.locator('#v32TimingHint')).toBeVisible();
  await page.locator('#timingConfirmed').check();
  await expect(page.locator('#generate')).toBeEnabled();
});

test('V32 release-focused composition submits through the main style control', async ({ page }) => {
  const projectId = await openV32Project(page);
  let submitted;
  await page.route(`**/api/projects/${projectId}/v32-generate`, async route => {
    submitted = route.request().postDataJSON();
    await route.fulfill({ json: { id: 'v32-release-style-job' } });
  });
  await page.route('**/api/jobs/v32-release-style-job', route => route.fulfill({
    json: { id: 'v32-release-style-job', status: 'done', progress: 100, message: '完成' },
  }));

  await page.locator('#v32PatternComposerMode').selectOption('release_composer');
  await page.locator('#generate').click();
  await expect.poll(() => submitted).toMatchObject({
    pattern_composer_mode: 'release_composer',
    ranked_polish_mode: 'release_focus',
  });
});

test('multi-key V32 candidates export together as one mapset', async ({ page }) => {
  const projectId = await openV32Project(page);
  let includeCandidates = false;
  let exportedIds = null;
  const candidate = (keys, candidateId) => ({
    candidate_id: candidateId,
    mode: 'audio',
    notes: [],
    settings: {
      keys, key_layout: keys === 7 ? '7k_3_1_3' : '10k_5_5', seed: 1,
      density: 7, ln_ratio: .3, phrase_ln: .45, min_ln: 240, max_held: 5,
      chord_size: 4, focus: 'balanced', layout_engine: 'torosu',
      torosu_keep_jacks: true, torosu_density: 'dense', torosu_ln_mode: 'keep',
    },
    report: {
      notes: 0, ln: 0, ln_ratio: 0, max_held: 0, longest_ln_ms: 0,
      valid: true, grid: { endpoints: 0, off_grid: 0, max_error_ms: 0 },
      review: { counts: {}, locations: [] },
      v32: { lora_loaded: false, lora_path: null },
    },
    selection: { message: '', generation_strategy: '7k_to_torosu', preset: 'hybrid_adaptive' },
    preset: 'hybrid_adaptive',
    bpm: 120, offset: 0, division: 4, audio_shift_ms: 0,
    timing_revision: 3, timing_confirmed: true, created: Date.now(),
    generation_origin: { kind: 'full_song_generation' },
    source_audio_sha256: 'a'.repeat(64),
  });
  await page.route(`**/api/projects/${projectId}`, async route => {
    const response = await route.fetch();
    const project = await response.json();
    if (includeCandidates) {
      project.variants = [
        candidate(7, 'b'.repeat(32)),
        candidate(10, 'c'.repeat(32)),
      ];
      project.active = 1;
    }
    await route.fulfill({ response, json: project });
  });
  await page.route(`**/api/projects/${projectId}/v32-generate`, route => route.fulfill({
    json: { id: 'multi-v32-ui-job' },
  }));
  await page.route('**/api/jobs/multi-v32-ui-job', route => {
    includeCandidates = true;
    return route.fulfill({
      json: { id: 'multi-v32-ui-job', status: 'done', progress: 100, message: '完成' },
    });
  });
  await page.route(`**/api/projects/${projectId}/export/osz?*`, async route => {
    exportedIds = new URL(route.request().url()).searchParams.get('candidate_ids');
    await route.fulfill({
      status: 200,
      headers: {
        'content-type': 'application/zip',
        'content-disposition': 'attachment; filename="multi-keyset.osz"',
      },
      body: Buffer.from('PK\x03\x04'),
    });
  });
  await page.locator('#singleMultiKeysetDrawer > summary').click();
  await page.locator('[name="singleKeyset"][value="7"]').check();
  await page.locator('#generate').click();
  await expect(page.locator('#exportMultiOsz')).toBeVisible();
  await expect(page.locator('#candidateLora')).toContainText('未使用 LoRA');
  const downloadPromise = page.waitForEvent('download');
  await page.locator('#exportMultiOsz').click();
  expect(await (await downloadPromise).failure()).toBeNull();
  expect(exportedIds).toBe(`${'b'.repeat(32)},${'c'.repeat(32)}`);
});

test('lightweight workbench keeps V32 available through the mixed-audio RMS fallback', async ({ page }) => {
  const projectId = await openV32Project(page, { separationAvailable: false });
  await expect(page.locator('#generate')).toBeEnabled();
  await expect(page.locator('#v32Status')).toContainText('原混音 RMS fallback');
  await expect(page.locator('#v32ReadyStatus')).toContainText('混音 RMS fallback');

  let submitted;
  await page.route(`**/api/projects/${projectId}/v32-generate`, async route => {
    submitted = route.request().postDataJSON();
    await route.fulfill({ json: { id: 'v32-rms-fallback-job' } });
  });
  await page.route('**/api/jobs/v32-rms-fallback-job', route => route.fulfill({
    json: { id: 'v32-rms-fallback-job', status: 'done', progress: 100, message: '完成' },
  }));
  await page.locator('#generate').click();
  await expect.poll(() => submitted).toBeDefined();
  expect(submitted).toMatchObject({
    model_variant: 'v32-mini',
    preset: 'hybrid_adaptive',
  });
});

test('V32 queued jobs use the shared cancellation endpoint', async ({ page }) => {
  await openV32Project(page);
  let cancelled = false;
  await page.route('**/api/projects/*/v32-generate', route => route.fulfill({
    json: { id: 'v32-cancel-job' },
  }));
  await page.route('**/api/jobs/v32-cancel-job/cancel', async route => {
    cancelled = true;
    await route.fulfill({ json: { ok: true } });
  });
  await page.route('**/api/jobs/v32-cancel-job', route => route.fulfill({
    json: {
      id: 'v32-cancel-job',
      status: cancelled ? 'cancelled' : 'running',
      progress: 25,
      message: cancelled ? '已取消，原有候选已保留' : '正在 V32 推理',
    },
  }));
  await page.locator('#generate').click();
  await expect(page.locator('#cancel')).toBeVisible();
  await page.locator('#cancel').click();
  await expect.poll(() => cancelled).toBe(true);
  await expect(page.locator('#message')).toContainText('已取消');
});

test('V32 first-run setup runs through the shared cancellable task queue', async ({ page }) => {
  await openV32Project(page, { canInstall: true });
  let submitted;
  await page.route('**/api/v32/install', route => {
    submitted = route.request().postDataJSON();
    return route.fulfill({ json: { id: 'v32-install-job', global: true } });
  });
  await page.route('**/api/jobs/v32-install-job', route => route.fulfill({
    json: {
      id: 'v32-install-job',
      status: 'done',
      progress: 100,
      message: 'V32 推理环境已就绪',
    },
  }));
  await page.locator('#v32UseMirrors').check();
  await page.locator('#v32Install').click();
  await expect.poll(() => submitted).toEqual({ use_mirrors: true });
  await expect(page.locator('#job')).toHaveClass(/hidden/);
});

test('V32 setup is available globally before a project is open', async ({ page }) => {
  const response = await page.request.get('/api/status');
  const status = await response.json();
  status.v32_engine = {
    ...v32Status,
    available: false,
    source_available: true,
    runtime_available: false,
    install_available: true,
    separation_available: false,
  };
  let installRequested = false;
  await page.route('**/api/status', route => route.fulfill({ json: status }));
  await page.route('**/api/v32/install', async route => {
    installRequested = true;
    await route.fulfill({ json: { id: 'v32-global-install-job', global: true } });
  });
  await page.route('**/api/jobs/v32-global-install-job', route => route.fulfill({
    json: {
      id: 'v32-global-install-job',
      status: 'done',
      progress: 100,
      message: 'V32 推理环境已就绪',
    },
  }));

  await page.goto('/');
  await expect(page.locator('#recent')).toHaveValue('');
  await expect(page.locator('#headerV32Install')).toBeVisible();
  await expect(page.locator('#headerV32Install')).toBeEnabled();
  await page.locator('#headerV32Install').click();

  await expect.poll(() => installRequested).toBe(true);
  await expect(page.locator('#message')).toContainText('V32 全局运行环境已准备完成');
});
