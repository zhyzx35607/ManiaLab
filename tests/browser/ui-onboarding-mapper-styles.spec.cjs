const { test, expect } = require('@playwright/test');

async function mockV32WithMappers(page) {
  const status = await (await page.request.get('/api/status')).json();
  status.v32_engine = {
    ...(status.v32_engine || {}),
    available: true,
    source_available: true,
    runtime_available: true,
    device: { type: 'cuda', name: 'RTX 4050', memory_gib: 6, precision: 'bf16' },
    models: {
      v32: { ready: true, revision: '74f22583400d' },
      'v32-mini': { ready: true, revision: '7807f0dc70ca' },
    },
    lora: { loaded: false, path: null },
  };
  await page.route('**/api/status', route => route.fulfill({ json: status }));
}

test('beginner onboarding guide, progressive disclosure, and mapper style cards work smoothly', async ({ page }) => {
  await mockV32WithMappers(page);
  await page.goto('/');

  // Advanced engineering drawers and multi-key picker start collapsed for beginners
  await expect(page.locator('#singleMultiKeysetDrawer')).toHaveJSProperty('open', false);
  await expect(page.locator('#v32AdvancedControls')).toHaveJSProperty('open', false);
  await expect(page.locator('#v32ModelGroup')).toHaveJSProperty('open', false);
  await expect(page.locator('#v32TimingGroup')).toHaveJSProperty('open', false);
  await expect(page.locator('#v32PatternGroup')).toHaveJSProperty('open', false);
  await expect(page.locator('#batchAdvancedV32')).toHaveJSProperty('open', false);
  await expect(page.locator('#batchGridGroup')).toHaveJSProperty('open', false);
  await expect(page.locator('#batchTimingGroup')).toHaveJSProperty('open', false);
  await expect(page.locator('#batchPatternGroup')).toHaveJSProperty('open', false);

  // Step 1 active before importing any song
  await expect(page.locator('#guideStep1')).toHaveClass(/active/);
  await expect(page.locator('#guideHint')).toContainText('第一步');
  await expect(page.locator('#emptyPickBtn')).toBeVisible();

  // Help dialog shows 2.0 Master Mapper guide
  await page.locator('#helpBtn').click();
  await expect(page.locator('#help')).toBeVisible();
  await expect(page.locator('#help')).toContainText('Mochineko');
  await expect(page.locator('#help')).toContainText('Syrion-');
  await expect(page.locator('#help')).toContainText('Irone OSU');
  await expect(page.locator('#help')).toContainText('Carpihat');
  await page.locator('#closeHelp').click();

  // Mapper style is visible right on the main card without opening advanced controls
  await expect(page.locator('#v32MapperStyle')).toBeVisible();
  await page.locator('#v32MapperStyle').selectOption('mochineko');
  await expect(page.locator('#v32MapperCard')).toContainText('公式感');
  await expect(page.locator('#v32MapperCard')).toContainText('~30%');
  await expect(page.locator('#v32MapperCard .mapper-caution')).toContainText('默认平衡');
  await page.locator('#v32AdvancedControls > summary').click();
  await page.locator('#v32ModelGroup > summary').click();
  await expect(page.locator('#v32CfgScale')).toHaveValue('1.3');
  await expect(page.locator('#v32CfgConflictHint')).toBeHidden();
  await page.locator('#v32PatternGroup > summary').click();
  await page.locator('#v32KeyStyle').selectOption('ln_release');
  await expect(page.locator('#v32CfgConflictHint')).toBeVisible();
  await expect(page.locator('#v32CfgConflictHint')).toContainText('跟随预设');
  await page.locator('#v32KeyStyle').selectOption('auto');
  await expect(page.locator('#v32CfgConflictHint')).toBeHidden();

  // One-click Flagship switch hint appears on v32-mini and works
  await expect(page.locator('#v32MapperCard .mapper-tip-row button')).toBeVisible();
  await page.locator('#v32MapperCard .mapper-tip-row button').click();
  await expect(page.locator('#singleEngine')).toHaveValue('v32');
  await expect(page.locator('#v32MapperCard .mapper-tip-row')).toHaveCount(0);

  // Irone OSU & Carpihat explicitly show honest caution annotations
  await page.locator('#v32MapperStyle').selectOption('irone_osu');
  await expect(page.locator('#v32MapperCard .mapper-caution')).toContainText('采音诠释相对自由');
  await page.locator('#v32MapperStyle').selectOption('carpihat');
  await expect(page.locator('#v32MapperCard .mapper-caution')).toContainText('采音诠释相对自由');

  // Switch back to Mochineko and verify submission payload on loaded project
  await page.locator('#v32MapperStyle').selectOption('mochineko');
  await page.locator('#recent').selectOption({ label: 'UI synthetic' });
  await expect(page.locator('#projectTitle')).toHaveText('UI synthetic');
  await expect(page.locator('#guideStep1')).toHaveClass(/done/);
  await expect(page.locator('#guideStep2')).toHaveClass(/done/);
  await expect(page.locator('#guideStep3.active, #guideStep4.active')).toHaveCount(1);

  const projectId = await page.locator('#recent').inputValue();
  let submitted;
  await page.route(`**/api/projects/${projectId}/v32-generate`, async route => {
    submitted = route.request().postDataJSON();
    await route.fulfill({ json: { id: 'mapper-style-job' } });
  });
  await page.route('**/api/jobs/mapper-style-job', route => route.fulfill({
    json: { id: 'mapper-style-job', status: 'done', progress: 100, message: '完成' },
  }));

  await page.locator('#generate').click();
  await expect.poll(() => submitted).toBeDefined();
  expect(submitted).toMatchObject({
    model_variant: 'v32',
    mapper_style: 'mochineko',
    cfg_scale: 1.3,
  });

  // Batch mode expands layout & updates guide bar and batch mapper card
  await page.locator('[data-work-mode="batch"]').click();
  await expect(page.locator('body')).toHaveClass(/workflow-batch/);
  await expect(page.locator('#guideStep1')).toContainText('选 2–20 首歌');
  await page.locator('#batchMapperStyle').evaluate(el => {
    el.closest('#batchGenerateControls').classList.remove('hidden');
  });
  await expect(page.locator('#batchMapperStyle')).toBeVisible();
  await page.locator('#batchAdvancedV32 > summary').click();
  await page.locator('#batchPatternGroup > summary').click();
  await page.locator('#batchMapperStyle').selectOption('syrion');
  await page.locator('#batchGenerateControls').evaluate(el => el.classList.remove('hidden'));
  await expect(page.locator('#batchMapperCard')).toContainText('放手面');
  await expect(page.locator('#batchCfgScale')).toHaveValue('1.3');
  await expect(page.locator('#batchCfgConflictHint')).toBeHidden();
  await page.locator('#batchKeyStyle').selectOption('ln_release');
  await page.locator('#batchGenerateControls').evaluate(el => el.classList.remove('hidden'));
  await expect(page.locator('#batchCfgConflictHint')).toBeVisible();
  await page.locator('#batchKeyStyle').selectOption('auto');
  await page.locator('#batchGenerateControls').evaluate(el => el.classList.remove('hidden'));
  await expect(page.locator('#batchCfgConflictHint')).toBeHidden();
});
