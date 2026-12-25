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
    await page.setInputFiles('#batchFileInput', [fastPath, slowPath]);

    const rows = page.locator('#batchSongRows tr[data-project-id]');
    await expect(rows).toHaveCount(2);

    const firstRow = rows.nth(0);
    await firstRow.locator('[data-role="style-select"]').selectOption('rhythm_percussive');
    await firstRow.locator('[data-role="draw-select"]').selectOption('2');

    await page.click('#batchRunBtn');
    await expect(page.locator('#batchStatusText')).toContainText('全部完成', { timeout: 25000 });
    await expect(firstRow).toContainText('已完成');
    await expect(firstRow).toContainText('已缓存');
    await expect(page.locator('#batchExportZipBtn')).toBeEnabled();
    await expect(page.locator('#batchExportPackBtn')).toBeEnabled();

    await firstRow.getByRole('button', { name: '再抽一版' }).click();
    await expect(firstRow).toContainText('已重抽', { timeout: 25000 });
  });
});
