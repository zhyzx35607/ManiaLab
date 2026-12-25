const { test, expect } = require('@playwright/test');

test.describe('ManiaLab 3.0 slim UI & settings drawer', () => {
  test('renders clean dual-tab UI without legacy controls and masks API keys', async ({ page }) => {
    const errors = [];
    page.on('pageerror', (err) => errors.push(err.message));
    page.on('console', (msg) => {
      if (msg.type() === 'error') errors.push(msg.text());
    });

    await page.goto('/', { waitUntil: 'networkidle' });

    await expect(page.getByRole('heading', { name: 'ManiaLab 3.0' })).toBeVisible();
    await expect(page.locator('#tabBtnSingle')).toBeVisible();
    await expect(page.locator('#tabBtnBatch')).toBeVisible();

    for (const removed of ['#chartCanvas', '#noteEditor', '#loraSelect', '#mapperStyleSelect', '#abAuditionBtn']) {
      await expect(page.locator(removed)).toHaveCount(0);
    }

    await page.click('#openSettingsBtn');
    await expect(page.locator('#settingsDrawer')).toBeVisible();
    await page.fill('#settingApiKey', 'sk-playwright-secret-key-1234567890');
    await page.selectOption('#settingStemEngine', 'htdemucs_6s');
    await page.click('#testLlmBtn');
    await expect(page.locator('#settingLlmTestResult')).toContainText('连接成功');
    await page.click('#saveSettingsBtn');

    await expect(page.locator('#settingsDrawer')).toBeHidden();
    await expect(page.locator('#statusStem')).toContainText('HTDemucs-6s');

    await page.click('#openSettingsBtn');
    await expect(page.locator('#settingApiKey')).toHaveValue('');
    const statusText = await page.locator('#settingApiKeyStatus').textContent();
    expect(statusText).toContain('sk-p');
    expect(statusText).not.toContain('1234567890');

    expect(errors).toEqual([]);
  });
});
