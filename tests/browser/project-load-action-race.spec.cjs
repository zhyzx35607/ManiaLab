const { test, expect } = require('@playwright/test');

test('a pending recent load cannot replace a project while its candidate is generating', async ({ page }) => {
  await page.goto('/');
  const token = await page.locator('meta[name="manialab-token"]').getAttribute('content');
  const headers = { 'X-ManiaLab-Token': token };
  await page.request.post('/__fixture/enable-v32-inference', { headers });
  try {
    await page.reload();
    await expect(page.locator('#recent option').filter({ hasText: 'UI project race generation' })).toHaveCount(1);
    await expect(page.locator('#recent option').filter({ hasText: 'UI timing clock' })).toHaveCount(1);
    const projects = await page.locator('#recent option').evaluateAll(options =>
      options.map(option => ({ id: option.value, title: option.textContent.trim() })),
    );
    const projectA = projects.find(project => project.title === 'UI project race generation');
    const projectB = projects.find(project => project.title === 'UI timing clock');
    expect(projectA).toBeTruthy();
    expect(projectB).toBeTruthy();

    await page.locator('#recent').selectOption(projectA.id);
    await expect(page.locator('#projectTitle')).toHaveText(projectA.title);

    let releaseRecent;
    let markRecentRequested;
    const recentRequested = new Promise(resolve => { markRecentRequested = resolve; });
    const recentGate = new Promise(resolve => { releaseRecent = resolve; });
    let releaseJobPoll;
    let markJobPollRequested;
    const jobPollRequested = new Promise(resolve => { markJobPollRequested = resolve; });
    const jobPollGate = new Promise(resolve => { releaseJobPoll = resolve; });
    let heldJobPoll = false;

    await page.route(`**/api/projects/${projectB.id}`, async route => {
      markRecentRequested();
      await recentGate;
      await route.continue();
    });
    await page.route('**/api/jobs/**', async route => {
      if (!heldJobPoll && route.request().method() === 'GET') {
        heldJobPoll = true;
        markJobPollRequested();
        await jobPollGate;
      }
      await route.continue();
    });

    await page.locator('#recent').selectOption(projectB.id);
    await recentRequested;
    const generateStarted = page.waitForRequest(request =>
      request.url().endsWith(`/api/projects/${projectA.id}/v32-generate`) && request.method() === 'POST',
    );
    await page.locator('#generate').click();
    await generateStarted;
    await jobPollRequested;

    releaseRecent();
    await expect(page.locator('#projectTitle')).toHaveText(projectA.title);
    releaseJobPoll();

    await expect(page.locator('#projectTitle')).toHaveText(projectA.title);
    await expect(page.locator('#variants option')).toHaveCount(1);
  } finally {
    await page.request.post('/__fixture/disable-v32-inference', { headers });
  }
});
