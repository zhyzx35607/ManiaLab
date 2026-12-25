const { test, expect } = require('@playwright/test');
const { createOszFixture } = require('./helpers.cjs');

test.describe('ManiaLab 3.0 single-song workflow', () => {
  test('imports .osz redline, edits timing, generates multi-take, jumps audio from notes and downloads .osz', async ({ page }, testInfo) => {
    const oszPath = testInfo.outputPath('demo-redline.osz');
    await createOszFixture(oszPath, { bpm: 152, offset: 180, title: 'Demo Redline' });

    await page.goto('/', { waitUntil: 'networkidle' });
    await page.setInputFiles('#singleFileInput', oszPath);

    await expect(page.locator('#singleSongTitle')).toHaveText('Demo Redline');
    await expect(page.locator('#singleTimingBadge')).toContainText('152.00 BPM');
    await expect(page.locator('#singleTimingBadge')).toContainText('.osz红线');

    await page.locator('details.fold summary').click();
    await page.fill('#singleBpmInput', '160');
    await page.fill('#singleOffsetInput', '120');
    await page.click('#saveTimingBtn');
    await expect(page.locator('#singleTimingBadge')).toContainText('160.00 BPM');
    await expect(page.locator('#singleTimingBadge')).toContainText('手动');

    await page.selectOption('#singleDrawCount', '2');
    await page.fill('#singleDirectorPrompt', '副歌舒展放手');
    await page.click('#singleGenerateBtn');

    await expect(page.locator('#singleResultCard')).toBeVisible({ timeout: 15000 });
    await expect(page.locator('#singleVariantList .chip')).toHaveCount(2);
    await expect(page.locator('#singleCreationNotes .note-item').first()).toBeVisible();

    await page.locator('#singleCreationNotes .note-ts').first().click();

    const downloadPromise = page.waitForEvent('download');
    await page.click('#singleDownloadOszBtn');
    const download = await downloadPromise;
    expect(download.suggestedFilename()).toMatch(/\.osz$/i);
  });
});
