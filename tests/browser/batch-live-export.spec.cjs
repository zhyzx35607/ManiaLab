const { test, expect } = require('@playwright/test');
const { createHash } = require('node:crypto');
const fs = require('node:fs/promises');
const { crc32, inflateRawSync } = require('node:zlib');

function verifiedZip(buffer) {
  const end = buffer.length - 22;
  expect(buffer.readUInt32LE(end)).toBe(0x06054b50);
  const count = buffer.readUInt16LE(end + 10);
  let offset = buffer.readUInt32LE(end + 16);
  const members = new Map();
  for (let i = 0; i < count; i++) {
    expect(buffer.readUInt32LE(offset)).toBe(0x02014b50);
    const method = buffer.readUInt16LE(offset + 10);
    const crc = buffer.readUInt32LE(offset + 16);
    const compressedSize = buffer.readUInt32LE(offset + 20);
    const nameSize = buffer.readUInt16LE(offset + 28);
    const name = buffer.toString('utf8', offset + 46, offset + 46 + nameSize);
    const local = buffer.readUInt32LE(offset + 42);
    expect(buffer.readUInt32LE(local)).toBe(0x04034b50);
    const start = local + 30 + buffer.readUInt16LE(local + 26) + buffer.readUInt16LE(local + 28);
    const compressed = buffer.subarray(start, start + compressedSize);
    expect([0, 8]).toContain(method);
    const data = method === 8 ? inflateRawSync(compressed) : compressed;
    expect(data.length).toBe(buffer.readUInt32LE(offset + 24));
    expect(crc32(data)).toBe(crc);
    expect(members.has(name)).toBe(false);
    members.set(name, data);
    offset += 46 + nameSize + buffer.readUInt16LE(offset + 30) + buffer.readUInt16LE(offset + 32);
  }
  expect(offset).toBe(end);
  return members;
}

function verifyMapset(members, expected) {
  const charts = [...members].filter(([name]) => name.endsWith('.osu'));
  const audioNames = new Set();
  const summary = charts.map(([, data]) => {
    const chart = data.toString('utf8');
    expect(chart).toMatch(/^\[HitObjects\]\r?\n\d+,\d+,\d+,/m);
    const title = chart.match(/^Title:\s*([^\r\n]+)/m)[1];
    const keys = Number(chart.match(/^CircleSize:\s*(\d+)/m)[1]);
    const audio = chart.match(/^AudioFilename:\s*([^\r\n]+)/m)[1];
    expect(members.has(audio)).toBe(true);
    audioNames.add(audio);
    const audio_sha256 = createHash('sha256').update(members.get(audio)).digest('hex');
    return { title, keys, audio_sha256 };
  });
  expect(summary).toHaveLength(expected.length);
  expect(summary).toEqual(expect.arrayContaining(expected));
  expect(audioNames.size).toBe(new Set(expected.map(chart => chart.title)).size);
}

test('real Flask exports remain playable while the batch still has a running song', async ({ page }) => {
  await page.goto('/');
  const token = await page.locator('meta[name="manialab-token"]').getAttribute('content');
  const headers = { 'X-ManiaLab-Token': token };
  const fixture = await page.request.post('/__fixture/batch-export', { headers });
  expect(fixture.status()).toBe(200);
  const { id, songs } = await fixture.json();
  const status = async () => (await page.request.get(`/api/jobs/${id}`)).json();

  async function clickDownload(link, extension) {
    const href = await link.getAttribute('href');
    const pending = page.waitForEvent('download');
    await link.click();
    const download = await pending;
    expect(download.url()).toBe(new URL(href, page.url()).href);
    expect(download.suggestedFilename()).toMatch(extension);
    const actual = await fs.readFile(await download.path());
    // Chromium does not consistently emit a page response for attachments.
    // Verify that the exact clicked URL also serves a valid archive with HTTP 200.
    const response = await page.request.get(download.url());
    expect(response.status()).toBe(200);
    const downloadedMembers = verifiedZip(actual);
    const servedMembers = verifiedZip(await response.body());
    expect([...servedMembers.keys()].sort()).toEqual([...downloadedMembers.keys()].sort());
    expect(new URL(page.url()).pathname).toBe('/');
    return actual;
  }

  try {
    await expect.poll(async () => (await status()).items.map(item => item.status))
      .toEqual(['done', 'done', 'running']);
    const batch = await status();
    const [oneId] = batch.items[0].result.candidate_ids;
    const manyIds = batch.items[1].result.candidate_ids;
    const chart = (song, keys) => ({ title: song.title, keys, audio_sha256: song.audio_sha256 });
    const one = [chart(songs[0], 7)];
    const many = [chart(songs[1], 7), chart(songs[1], 10)];

    await page.reload();
    await page.locator('[data-work-mode="batch"]').click();
    await expect(page.locator('#batchStatus')).toContainText('正在统一生成：2/3 首完成');
    await expect(page.locator('#batchGenerate')).toBeDisabled();
    const row = song => page.locator('#batchStatus .batch-item').filter({ hasText: song.title });
    const single = row(songs[0]).locator('[data-batch-download]');
    const multi = row(songs[1]).locator('[data-batch-download]');
    await expect(single).toHaveAttribute('href', `/api/projects/${songs[0].id}/export/osz?candidate_id=${oneId}`);
    await expect(multi).toHaveAttribute('href', `/api/projects/${songs[1].id}/export/osz?${new URLSearchParams({ candidate_ids: manyIds.join(',') })}`);
    await expect(row(songs[0]).locator('[data-open-project]')).toBeDisabled();
    await expect(row(songs[2]).locator('[data-batch-download]')).toHaveCount(0);

    const singleBytes = await clickDownload(single, /\.osz$/);
    verifyMapset(verifiedZip(singleBytes), one);
    verifyMapset(verifiedZip(await clickDownload(multi, /\.osz$/)), many);

    const compatUrl = `/api/projects/${songs[0].id}/export/osz?candidate_ids=${oneId}`;
    const compat = await page.request.get(compatUrl);
    expect(compat.status()).toBe(200);
    verifyMapset(verifiedZip(await compat.body()), one);

    const pack = page.locator('#batchDownloadPack');
    const zip = page.locator('#batchDownloadAll');
    await expect(pack).toHaveText('下载已完成合集（2 首 .osz）');
    await expect(zip).toHaveText('下载已完成独立谱包（2 首 ZIP）');
    verifyMapset(verifiedZip(await clickDownload(pack, /\.osz$/)), [...one, ...many]);
    const nested = [...verifiedZip(await clickDownload(zip, /\.zip$/))];
    expect(nested).toHaveLength(2);
    for (const [index, [name, data]] of nested.entries()) {
      expect(name).toMatch(/\.osz$/);
      verifyMapset(verifiedZip(data), [one, many][index]);
    }

    const blocked = await page.request.get('/api/batch/export-pack', {
      params: { items: `${songs[2].id}:${'f'.repeat(32)}` },
    });
    expect(blocked.status()).toBe(400);
    expect((await blocked.json()).error).toContain('正在运行');
    expect((await status()).status).toBe('running');
  } finally {
    await page.request.post(`/api/jobs/${id}/cancel`, { headers });
    await expect.poll(async () => (await status()).status).toBe('cancelled');
  }
});
