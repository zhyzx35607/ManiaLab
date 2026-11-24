const { test, expect } = require('@playwright/test');

function project(id, title) {
  return {
    id, title, artist: 'Synthetic', mode: 'audio',
    settings: { keys: 10 }, variants: [], active: -1, charts: [],
    audio: `${id}.wav`, original: null, input_notes: [], audio_shift_ms: 22.5,
    analysis: null,
  };
}

const audioFile = name => ({
  name, mimeType: 'audio/wav', buffer: Buffer.from('synthetic fixture audio'),
});

test('batch analysis imports three songs, caps parallelism, and isolates a failed song', async ({ page }) => {
  const imported = [];
  let batchRequest;
  let pollCount = 0;
  const ids = ['batch-song-1', 'batch-song-2', 'batch-song-3'];
  const titles = ['Song One', 'Song Two', 'Song Three'];

  await page.route('**/api/import', async route => {
    const index = imported.length;
    imported.push(route.request().postData() || '');
    await route.fulfill({ json: project(ids[index], titles[index]) });
  });
  await page.route('**/api/batch/analyze', async route => {
    batchRequest = JSON.parse(route.request().postData() || '{}');
    await route.fulfill({ json: {
      id: 'batch-fixture', status: 'queued', batch: true, progress: 0,
      message: '等待批量分析',
      items: ids.map((id, index) => ({
        project: id, title: titles[index], status: 'queued', progress: 0, message: '等待运行',
      })),
    } });
  });
  await page.route('**/api/jobs/batch-fixture', async route => {
    pollCount += 1;
    const finished = pollCount >= 2;
    const items = [
      { project: ids[0], title: titles[0], status: 'done', progress: 100, message: '完成', result: { candidates: 12 } },
      { project: ids[1], title: titles[1], status: 'error', progress: 35, message: '合成分析失败' },
      {
        project: ids[2], title: titles[2], status: finished ? 'done' : 'running',
        progress: finished ? 100 : 60, message: finished ? '完成' : '正在提取音符',
        ...(finished ? { result: { candidates: 9 } } : {}),
      },
    ];
    await route.fulfill({ json: {
      id: 'batch-fixture', status: finished ? 'done' : 'running', batch: true,
      progress: finished ? 100 : 65, message: finished ? '批量分析完成' : '正在分析 2 / 3', items,
    } });
  });
  await page.route(/\/api\/projects\/batch-song-1$/, async route => {
    await route.fulfill({ json: project(ids[0], titles[0]) });
  });
  await page.route('**/api/projects/batch-song-1/audio*', route => route.fulfill({ status: 404, body: '' }));

  await page.goto('/');
  await page.locator('.batch-panel > summary').click();
  await page.locator('#batchFiles').setInputFiles([
    audioFile('one.wav'), audioFile('two.wav'), audioFile('three.wav'),
  ]);
  await page.locator('#batchAnalyze').click();

  await expect(page.locator('#batchStatus [data-batch-item]')).toHaveCount(3);
  await expect(page.locator('#batchStatus')).toContainText('Song One');
  await expect(page.locator('#batchStatus')).toContainText('Song Two');
  await expect(page.locator('#batchStatus')).toContainText('Song Three');
  await expect(page.locator('#batchStatus')).toContainText('完成');
  await expect(page.locator('#batchStatus')).toContainText('失败');

  expect(imported).toHaveLength(3);
  expect(imported[0]).toContain('one.wav');
  expect(imported[1]).toContain('two.wav');
  expect(imported[2]).toContain('three.wav');
  expect(batchRequest.projects).toEqual(ids);
  expect(batchRequest.max_parallel).toBe(2);

  await page.locator('[data-open-project="batch-song-1"]').click();
  await expect(page.locator('#projectTitle')).toHaveText('Song One');
});
