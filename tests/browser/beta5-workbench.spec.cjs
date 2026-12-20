const { test, expect } = require('@playwright/test');

const audioFile = name => ({
  name,
  mimeType: 'audio/wav',
  buffer: Buffer.from(`beta5 ${name}`),
});

async function installV32Status(page) {
  const status = await (await page.request.get('/api/status')).json();
  status.v32_engine = {
    ...(status.v32_engine || {}),
    available: true,
    source_available: true,
    runtime_available: true,
    device: { type: 'cuda', name: 'RTX 4050', memory_gib: 6, precision: 'bf16' },
    models: {
      v32: { ready: true, revision: 'beta5-test-full' },
      'v32-mini': { ready: true, revision: 'beta5-test-mini' },
    },
    lora: { loaded: false, path: null },
    separation_available: false,
  };
  await page.route('**/api/status', route => route.fulfill({ json: status }));
}

test('legacy CPU tools are collected under one collapsed footer and diagnostics wrap', async ({ page }) => {
  await installV32Status(page);
  await page.goto('/');

  await expect(page.locator('.left .section-title .step')).toHaveText(['01', '02']);
  await expect(page.locator('.right .section-title .step')).toHaveText(['03']);
  await expect(page.locator('.right h2')).toContainText('V32');
  expect(await page.locator('#legacyTools').evaluate(node => node.open)).toBe(false);
  expect(await page.locator('#singleTraditionalSettings').evaluate(node => !!node.closest('#legacyTools'))).toBe(true);
  await expect(page.locator('#referenceStyleFile').locator('xpath=ancestor::details[1]'))
    .toHaveClass(/reference-style/);
  await expect(page.locator('#legacyDynamicTools #providedStemsPanel')).toHaveCount(1);
  await expect(page.locator('#legacyDynamicTools #instrumentDetector')).toHaveCount(1);
  await expect(page.locator('#legacyDynamicTools #guitarDetector')).toHaveCount(1);
  await expect(page.locator('#legacyDynamicTools #pianoSpecialist')).toHaveCount(1);
  await expect(page.locator('#division')).toHaveValue('12');

  const layout = await page.locator('#batchStatus').evaluate(node => ({
    minWidth: getComputedStyle(node).minWidth,
    overflowWrap: getComputedStyle(node).overflowWrap,
  }));
  expect(layout.minWidth).toBe('0px');
  expect(layout.overflowWrap).toBe('anywhere');
  await page.setViewportSize({ width: 390, height: 844 });
  await page.locator('#batchStatus').evaluate(node => {
    node.textContent = 'model-cache/adapter-with-an-extremely-long-path/'.repeat(80);
  });
  const overflow = await page.evaluate(() => ({
    document: document.documentElement.scrollWidth - document.documentElement.clientWidth,
    status: document.querySelector('#batchStatus').scrollWidth
      - document.querySelector('#batchStatus').clientWidth,
  }));
  expect(overflow.document).toBeLessThanOrEqual(1);
  expect(overflow.status).toBeLessThanOrEqual(1);

  await page.locator('#legacyTools > summary').click();
  expect(await page.locator('#legacyTools').evaluate(node => node.open)).toBe(true);
  await page.locator('#legacyTools .analysis-advanced > summary').click();
  await expect(page.locator('#onset_threshold')).toBeVisible();
  await expect(page.locator('#engineGenerate')).toBeAttached();
});

test('a V32 LoRA mismatch blocks generation until the matching engine is selected', async ({ page }) => {
  await installV32Status(page);
  await page.route('**/api/loras', route => route.fulfill({ json: { items: [
    { id: 'full-adapter', label: 'Full model adapter', path: 'assets/lora/full-adapter', base_model: 'v32' },
  ] } }));
  await page.goto('/');
  await expect(page.locator('#recent option')).toContainText(['UI synthetic']);
  await page.locator('#recent').selectOption({ label: 'UI synthetic' });
  await expect(page.locator('#projectTitle')).toHaveText('UI synthetic');
  await page.locator('.v32-panel').evaluate(node => { node.open = true; });
  await page.locator('#v32AdvancedControls > summary').click();
  await page.locator('#v32ModelGroup > summary').click();
  await page.locator('#singleLoraAdvanced > summary').click();
  await expect(page.locator('#v32LoraSelect option[value="assets/lora/full-adapter"]')).toHaveCount(1);

  await page.locator('#v32LoraSelect').selectOption('assets/lora/full-adapter');
  await expect(page.locator('#loraEffectiveStatus')).toContainText('LoRA 底座为 v32');
  await expect(page.locator('#generate')).toBeDisabled();

  await page.locator('#v32Model').selectOption('v32');
  await expect(page.locator('#generate')).toBeEnabled();
});

test('custom LoRA paths require a manifest check and follow the selected base', async ({ page }) => {
  await installV32Status(page);
  await page.route('**/api/loras', route => route.fulfill({ json: { items: [] } }));
  await page.route('**/api/v32/lora-check', route => route.fulfill({ json: {
    base_model: 'v32-mini', compatible: route.request().postDataJSON().model_variant === 'v32-mini',
  } }));
  await page.goto('/');
  await page.locator('#recent').selectOption({ label: 'UI synthetic' });
  await page.locator('.v32-panel').evaluate(node => { node.open = true; });
  await page.locator('#v32AdvancedControls > summary').click();
  await page.locator('#v32ModelGroup > summary').click();
  await page.locator('#singleLoraAdvanced > summary').click();
  await page.locator('#v32Model').selectOption('v32');
  await page.locator('#v32LoraPath').fill('custom/unlisted-adapter');
  await expect(page.locator('#generate')).toBeDisabled();
  await page.locator('#verifySingleLora').click();
  await expect(page.locator('#loraEffectiveStatus')).toContainText('底座为 v32-mini');
  await expect(page.locator('#generate')).toBeDisabled();

  await page.locator('#v32Model').selectOption('v32-mini');
  await expect(page.locator('#generate')).toBeEnabled();
});

test('batch V32 preflights LoRA compatibility and forwards pattern controls', async ({ page }) => {
  await installV32Status(page);
  await page.route('**/api/loras', route => route.fulfill({ json: { items: [
    { id: 'mini-adapter', label: 'Mini adapter', path: 'assets/lora/mini-adapter', base_model: 'v32-mini' },
  ] } }));
  await page.route('**/api/v32/lora-check', route => route.fulfill({ json: {
    base_model: 'v32-mini', compatible: route.request().postDataJSON().model_variant === 'v32-mini',
  } }));

  const ids = ['beta5-batch-a', 'beta5-batch-b'];
  const projects = new Map(ids.map((id, index) => [id, {
    id,
    title: `Beta5 song ${index + 1}`,
    artist: 'Fixture',
    mode: 'audio',
    settings: { keys: 10 },
    variants: [],
    active: -1,
    charts: [],
    audio: `${id}.wav`,
    original: null,
    input_notes: [],
    audio_shift_ms: 0,
    analysis: { revision: 1, tempo: { bpm: 120, offset: 0, division: 4, stable: true } },
  }]));
  let batchPayload;
  await page.route('**/api/import', async route => {
    const body = route.request().postData() || '';
    const index = ids.findIndex(id => body.includes(`${id}.wav`));
    await route.fulfill({ json: projects.get(ids[index]) });
  });
  await page.route('**/api/batch/analyze', async route => route.fulfill({ json: {
    id: 'beta5-analysis', status: 'queued', batch: true, progress: 0,
    items: ids.map(id => ({ project: id, title: projects.get(id).title, status: 'queued', progress: 0 })),
  } }));
  await page.route('**/api/jobs/beta5-analysis', async route => route.fulfill({ json: {
    id: 'beta5-analysis', status: 'done', batch: true, progress: 100,
    items: ids.map(id => ({ project: id, title: projects.get(id).title, status: 'done', progress: 100 })),
  } }));
  await page.route(/\/api\/projects\/beta5-batch-[ab]$/, async route => {
    const id = new URL(route.request().url()).pathname.split('/').at(-1);
    await route.fulfill({ json: projects.get(id) });
  });
  await page.route('**/api/batch/generate', async route => {
    batchPayload = route.request().postDataJSON();
    await route.fulfill({ json: { id: 'beta5-generation', status: 'queued', batch: true, progress: 0,
      generation_total: ids.length,
      items: ids.map(id => ({ project: id, title: projects.get(id).title, status: 'queued', progress: 0 })),
    } });
  });
  await page.route('**/api/jobs/beta5-generation', route => route.fulfill({ json: {
    id: 'beta5-generation', status: 'done', batch: true, progress: 100, generation_total: ids.length,
    items: ids.map((id, index) => ({ project: id, title: projects.get(id).title, status: 'done', progress: 100,
      result: { candidate_id: String(index + 1).repeat(32) },
    })),
  } }));

  await page.goto('/');
  await page.locator('[data-work-mode="batch"]').click();
  await page.locator('#batchFiles').setInputFiles(ids.map(id => audioFile(`${id}.wav`)));
  await page.locator('#batchAnalyze').click();
  await expect(page.locator('#batchStatus')).toContainText('2/2 首成功');
  await expect(page.locator('#batchGenerate')).toBeEnabled();
  await expect(page.locator('#batchAntiCapsuleMode')).toHaveValue('off');
  await expect(page.locator('#batchMotifMode')).toHaveValue('off');
  await expect(page.locator('#batchDivision')).toHaveValue('12');

  await page.locator('#batchEngine').selectOption('v32');
  await page.locator('#batchAdvancedV32 > summary').click();
  await page.locator('#batchPatternGroup > summary').click();
  await page.locator('#batchLoraAdvanced > summary').click();
  await page.locator('#batchLora').selectOption('assets/lora/mini-adapter');
  await expect(page.locator('#batchLoraStatus')).toContainText('LoRA 底座为 v32-mini');
  await expect(page.locator('#batchGenerate')).toBeDisabled();

  await page.locator('#batchEngine').selectOption('v32-mini');
  await expect(page.locator('#batchGenerate')).toBeEnabled();
  await page.locator('#batchLora').selectOption('');
  await page.locator('#batchLoraPath').fill('custom/batch-adapter');
  await expect(page.locator('#batchGenerate')).toBeDisabled();
  await page.locator('#verifyBatchLora').click();
  await expect(page.locator('#batchGenerate')).toBeEnabled();
  await page.locator('#batchEngine').selectOption('v32');
  await expect(page.locator('#batchGenerate')).toBeDisabled();
  await page.locator('#batchEngine').selectOption('v32-mini');
  await page.locator('#batchAntiCapsuleMode').selectOption('strong');
  await page.locator('#batchMotifMode').selectOption('repeat');
  await page.locator('#batchLeakRadar').check();
  await page.locator('#batchGenerate').click();

  await expect(page.locator('#batchStatus')).toContainText('统一生成结束：2/2 首成功');
  expect(batchPayload).toMatchObject({
    anti_capsule_mode: 'strong',
    motif_mode: 'repeat',
    leak_radar: true,
    division: 12,
    lora_path: 'custom/batch-adapter',
  });
});
