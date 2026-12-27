const { test, expect } = require('@playwright/test');
const { createOszFixture } = require('./helpers.cjs');

test.describe('ManiaLab 3.0 heterogeneous batch gacha workflow', () => {
  test('supports global defaults plus per-song overrides and single reroll', async ({ page }, testInfo) => {
    const fastPath = testInfo.outputPath('fast.osz');
    const slowPath = testInfo.outputPath('slow.osz');
    await createOszFixture(fastPath, { bpm: 185, offset: 0, title: 'Fast Song' });
    await createOszFixture(slowPath, { bpm: 80, offset: 0, title: 'Slow Song' });

    await page.goto('/', { waitUntil: 'networkidle' });
    await page.click('#tabBtnBatch');
    await expect(page.locator('#batchDefaultDifficulty')).toHaveValue('');
    await page.setInputFiles('#batchFileInput', [fastPath, slowPath]);

    const rows = page.locator('#batchSongRows tr[data-project-id]');
    await expect(rows).toHaveCount(2);

    const firstRow = rows.nth(0);
    await firstRow.locator('[data-role="style-select"]').selectOption('rhythm_percussive');
    await firstRow.locator('[data-role="draw-select"]').selectOption('2');

    // Open override <details> and assert polling does NOT collapse it while batch runs.
    const overrideDetail = firstRow.locator('details.override-detail');
    await overrideDetail.locator('summary').click();
    await expect(overrideDetail).toHaveJSProperty('open', true);

    await page.click('#batchRunBtn');
    await expect(page.locator('#batchStatusText')).toContainText('全部完成', { timeout: 25000 });
    await expect(overrideDetail).toHaveJSProperty('open', true);
    await expect(firstRow).toContainText('已完成');
    await expect(firstRow).toContainText('已缓存');
    await expect(firstRow.locator('[data-role="bpm-label"]')).toContainText('185.0 BPM');
    await expect(firstRow.locator('.kpi-tag').first()).toBeVisible();
    await expect(page.locator('#batchExportZipBtn')).toBeEnabled();
    await expect(page.locator('#batchExportPackBtn')).toBeEnabled();

    const batchId = await page.locator('#batchHistorySelect').inputValue();
    expect(batchId).toBeTruthy();

    await firstRow.getByRole('button', { name: '再抽一版' }).click();
    await expect(firstRow).toContainText('已重抽', { timeout: 25000 });

    // Full page reload must stay on Batch tab and automatically restore completed batch + KPIs + downloads.
    await page.reload({ waitUntil: 'networkidle' });
    await expect(page.locator('#tabBatch')).toBeVisible();
    await expect(rows).toHaveCount(2);
    await expect(rows.nth(0)).toContainText('已完成');
    await expect(rows.nth(0).locator('[data-role="bpm-label"]')).toContainText('185.0 BPM');
    await expect(rows.nth(0).locator('.kpi-tag').first()).toBeVisible();
    await expect(rows.nth(0).getByRole('button', { name: '下载 .osz' })).toBeVisible();
    await expect(page.locator('#batchExportZipBtn')).toBeEnabled();
    await expect(page.locator('#batchExportPackBtn')).toBeEnabled();
    await expect(page.locator('#batchHistorySelect option')).not.toHaveCount(1);

    // Clear list to blank, then restore the batch back from history dropdown.
    await page.click('#batchClearBtn');
    await expect(page.locator('#batchSongRows .empty-row')).toBeVisible();
    await page.selectOption('#batchHistorySelect', batchId);
    await expect(rows).toHaveCount(2);

    // Jump to Single Tab detailed view via「查看详情」and verify reload restores Single view.
    await rows.nth(0).getByRole('button', { name: '查看详情' }).click();
    await expect(page.locator('#tabSingle')).toBeVisible();
    await expect(page.locator('#singleProvenanceBar')).toBeVisible();
    await expect(page.locator('#singleStatsRow .stat-card').first()).toBeVisible();

    await page.reload({ waitUntil: 'networkidle' });
    await expect(page.locator('#tabSingle')).toBeVisible();
    await expect(page.locator('#singleResultCard')).toBeVisible();
  });
});
