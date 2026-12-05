const { test, expect } = require('@playwright/test');

const viewports = [
  { width: 1440, height: 900 },
  { width: 1280, height: 800 },
];

async function openAllVisiblePanels(page) {
  await page.locator('details').evaluateAll(details => {
    details.forEach(detail => { detail.open = true; });
  });
}

async function assertGeometry(page, mode, viewport) {
  const result = await page.evaluate(() => {
    const visible = element => {
      const style = getComputedStyle(element);
      const rect = element.getBoundingClientRect();
      return style.display !== 'none' && style.visibility !== 'hidden'
        && rect.width > 0 && rect.height > 0;
    };
    const selectors = [
      'main > .left', 'main > article', 'main > .right',
      '.left > section', '.left > details', '.right > section',
      'article > .project-head', 'article > .transport', 'article > details',
      'article > .viewbar', 'article > .stage', 'article > .metrics',
      'article > .versions', 'article > .job',
      '.batch-status', '#batchGeneratedDownloads', '#message',
      'button', 'a[href]', 'summary',
      'input:not([type="hidden"]):not([type="file"]):not([type="checkbox"]):not([type="radio"])',
      'input[type="checkbox"]', 'input[type="radio"]', 'select', 'textarea',
    ];
    const elements = [...new Set(selectors.flatMap(selector =>
      [...document.querySelectorAll(selector)]))].filter(visible);
    const overlaps = [];
    for (let i = 0; i < elements.length; i++) {
      const a = elements[i];
      const ar = a.getBoundingClientRect();
      for (let j = i + 1; j < elements.length; j++) {
        const b = elements[j];
        if (a.parentElement !== b.parentElement) continue;
        const br = b.getBoundingClientRect();
        const width = Math.min(ar.right, br.right) - Math.max(ar.left, br.left);
        const height = Math.min(ar.bottom, br.bottom) - Math.max(ar.top, br.top);
        if (width > 0 && height > 0) {
          overlaps.push({
            a: `${a.tagName.toLowerCase()}#${a.id}.${a.className}`,
            b: `${b.tagName.toLowerCase()}#${b.id}.${b.className}`,
            area: width * height,
          });
        }
      }
    }
    const outOfViewport = elements.filter(element => {
      const rect = element.getBoundingClientRect();
      return rect.left < 0 || rect.right > window.innerWidth;
    }).map(element => `${element.tagName.toLowerCase()}#${element.id}.${element.className}`);
    const rectInside = (child, parent) => child.left >= parent.left
      && child.right <= parent.right && child.top >= parent.top && child.bottom <= parent.bottom;
    const batchHeading = document.querySelector('.batch-panel-summary');
    const batchTitle = document.querySelector('.batch-panel-title');
    const batchSubtitle = document.querySelector('.batch-panel-subtitle');
    const enrichLabel = document.querySelector('.batch-enrich-check');
    const enrichCheckbox = document.querySelector('#batchMetadataEnrich');
    const enrichText = enrichLabel?.querySelector('span');
    const rect = element => element?.getBoundingClientRect().toJSON() || null;
    const kiaiControls = ['batchAutoKiai', 'v32AutoKiai'].map(id => {
      const checkbox = document.querySelector(`#${id}`);
      const label = checkbox?.closest('label');
      const grid = checkbox?.closest('.batch-options');
      const labelRect = label?.getBoundingClientRect();
      const gridRect = grid?.getBoundingClientRect();
      const checkboxRect = checkbox?.getBoundingClientRect();
      return {
        id,
        visible: !!label && getComputedStyle(label).display !== 'none',
        labelInsideGrid: !!(labelRect && gridRect
          && labelRect.left >= gridRect.left && labelRect.right <= gridRect.right
          && labelRect.top >= gridRect.top && labelRect.bottom <= gridRect.bottom),
        checkboxInsideLabel: !!(checkboxRect && labelRect
          && checkboxRect.left >= labelRect.left && checkboxRect.right <= labelRect.right
          && checkboxRect.top >= labelRect.top && checkboxRect.bottom <= labelRect.bottom),
        noTextOverflow: !!label && label.scrollWidth <= label.clientWidth + 1,
      };
    });
    return {
      viewportWidth: window.innerWidth,
      documentWidth: document.documentElement.scrollWidth,
      overlaps,
      outOfViewport,
      batchHeading: {
        titleInside: !!(batchTitle && batchHeading && rectInside(batchTitle.getBoundingClientRect(), batchHeading.getBoundingClientRect())),
        subtitleInside: !!(batchSubtitle && batchHeading && rectInside(batchSubtitle.getBoundingClientRect(), batchHeading.getBoundingClientRect())),
        title: rect(batchTitle),
        subtitle: rect(batchSubtitle),
      },
      batchMetadataEnrich: {
        checkboxInside: !!(enrichCheckbox && enrichLabel && rectInside(enrichCheckbox.getBoundingClientRect(), enrichLabel.getBoundingClientRect())),
        textInside: !!(enrichText && enrichLabel && rectInside(enrichText.getBoundingClientRect(), enrichLabel.getBoundingClientRect())),
        label: rect(enrichLabel),
        checkbox: rect(enrichCheckbox),
        text: rect(enrichText),
      },
      kiaiControls,
      batchDownloads: [...document.querySelectorAll('.batch-item [data-batch-download]')].map(link => {
        const rect = link.getBoundingClientRect();
        const item = link.closest('.batch-item').getBoundingClientRect();
        const style = getComputedStyle(link);
        return {
          text: link.textContent,
          height: rect.height,
          insideItem: rect.left >= item.left && rect.right <= item.right
            && rect.top >= item.top && rect.bottom <= item.bottom,
          whiteSpace: style.whiteSpace,
          wordBreak: style.wordBreak,
          writingMode: style.writingMode,
        };
      }),
    };
  });

  expect(result.documentWidth, `${mode} ${viewport.width}: document must not overflow horizontally`)
    .toBeLessThanOrEqual(viewport.width);
  expect(result.outOfViewport, `${mode} ${viewport.width}: visible controls/panels must fit viewport`)
    .toEqual([]);
  expect(result.overlaps, `${mode} ${viewport.width}: same-parent controls/panels must not overlap`)
    .toEqual([]);
  for (const control of result.kiaiControls) {
    expect(control.visible, `${control.id} ${viewport.width}: Kiai checkbox is visible`)
      .toBe(true);
    expect(control.labelInsideGrid, `${control.id} ${viewport.width}: label stays inside its grid`)
      .toBe(true);
    expect(control.checkboxInsideLabel, `${control.id} ${viewport.width}: checkbox stays inside label`)
      .toBe(true);
    expect(control.noTextOverflow, `${control.id} ${viewport.width}: label text wraps without overflow`)
      .toBe(true);
  }
  if (mode === 'batch') {
    expect(result.batchHeading.titleInside, `${viewport.width}: batch title stays inside summary`)
      .toBe(true);
    expect(result.batchHeading.subtitleInside, `${viewport.width}: batch subtitle stays inside summary`)
      .toBe(true);
    expect(result.batchHeading.title.bottom, `${viewport.width}: title/subtitle do not overlap`)
      .toBeLessThanOrEqual(result.batchHeading.subtitle.top);
    expect(result.batchMetadataEnrich.checkboxInside, `${viewport.width}: privacy checkbox stays inside label`)
      .toBe(true);
    expect(result.batchMetadataEnrich.textInside, `${viewport.width}: privacy label stays inside panel`)
      .toBe(true);
    expect(result.batchMetadataEnrich.text.right, `${viewport.width}: privacy copy does not spill out`)
      .toBeLessThanOrEqual(result.batchMetadataEnrich.label.right);
  }
  for (const button of result.batchDownloads) {
    expect(button.height, `${mode} ${viewport.width}: ${button.text} stays one line`)
      .toBeLessThanOrEqual(36);
    expect(button.insideItem, `${mode} ${viewport.width}: ${button.text} stays inside its card`)
      .toBe(true);
    expect(button.whiteSpace).toBe('nowrap');
    expect(button.wordBreak).toBe('keep-all');
    expect(button.writingMode).toBe('horizontal-tb');
  }
}

async function addBatchErrorAndDownloadState(page) {
  await page.locator('#batchGenerateControls').evaluate(element => {
    element.classList.remove('hidden');
  });
  await page.evaluate(() => {
    busy = true;
    batchPhase = 'generation';
    renderBatchStatus({
      status: 'running', batch: true, progress: 50, generation_total: 4,
      items: [
        { project: 'layout-single', title: '下载 OSZ 按钮布局测试歌曲', status: 'done', progress: 100,
          result: { candidate_id: 'a'.repeat(32) } },
        { project: 'layout-multi', title: '超长中文曲名测试批量下载按钮不被挤压', status: 'done', progress: 100,
          result: { candidate_ids: ['b'.repeat(32), 'c'.repeat(32)] } },
        { project: 'layout-running', title: '仍在生成的歌曲', status: 'running', progress: 40 },
        { project: 'layout-failed', title: '失败歌曲', status: 'error', progress: 100, error: '合成路径 D:\\\\audio-cache\\\\song failed' },
      ],
    });
  });
  await page.locator('#batchStatus .batch-heading').evaluate(element => {
    element.textContent = '生成失败：D:\\audio-cache\\' + 'very-long-unbroken-cache-path-'.repeat(8)
      + '\\song-output.osz';
  });
  await page.locator('#message').evaluate(element => {
    element.classList.add('error');
    element.textContent = '打包失败：D:\\workspace\\' + 'deep-cache-component-'.repeat(9)
      + '\\candidate-output.zip';
  });
  await page.locator('#batchDownloadPack').evaluate(element => {
    element.classList.remove('hidden', 'disabled');
    element.setAttribute('href', '#pack');
    element.setAttribute('aria-disabled', 'false');
  });
  await page.locator('#batchDownloadAll').evaluate(element => {
    element.classList.remove('hidden', 'disabled');
    element.setAttribute('href', '#archive');
    element.setAttribute('aria-disabled', 'false');
  });
  await page.locator('#batchGeneratedDownloads').evaluate(element => {
    element.replaceChildren();
    for (const name of [
      'Track One · 7K · candidate export',
      'Track Two · 10K · candidate export',
      'A very long downloadable mapset title which should wrap cleanly in a narrow panel',
    ]) {
      const link = document.createElement('a');
      link.className = 'batch-download-link';
      link.href = '#candidate';
      link.textContent = name;
      element.append(link);
    }
  });
}

test('single and batch workspaces have zero sibling overlap at release viewports', async ({ page }) => {
  for (const viewport of viewports) {
    await page.setViewportSize(viewport);
    await page.goto('/');
    await expect(page.locator('#recent option')).toContainText(['UI synthetic']);
    await expect(page.locator('#singleLoraAdvanced')).toHaveJSProperty('open', false);
    await expect(page.locator('#batchLoraAdvanced')).toHaveJSProperty('open', false);
    await page.locator('#recent').selectOption({ label: 'UI synthetic' });
    await expect(page.locator('#projectTitle')).toHaveText('UI synthetic');
    await openAllVisiblePanels(page);
    await page.locator('#v32AutoKiai').evaluate(element => {
      element.closest('.batch-options').classList.remove('hidden');
    });
    await assertGeometry(page, 'single', viewport);

    await page.locator('[data-work-mode="batch"]').click();
    await expect(page.locator('[data-work-mode="batch"]')).toHaveAttribute('aria-selected', 'true');
    await openAllVisiblePanels(page);
    await page.locator('#batchAutoKiai').evaluate(element => {
      element.closest('.batch-options').classList.remove('hidden');
    });
    await addBatchErrorAndDownloadState(page);
    await expect(page.locator('#batchDownloadPack')).toBeVisible();
    await expect(page.locator('#batchDownloadAll')).toBeVisible();
    await expect(page.locator('#batchStatus .batch-item')).toHaveCount(4);
    await expect(page.locator('#batchStatus .batch-item [data-batch-download]')).toHaveCount(2);
    await expect(page.locator('#batchStatus .batch-item').nth(0).locator('[data-batch-download]'))
      .toHaveAttribute('aria-disabled', 'false');
    await expect(page.locator('#batchStatus .batch-item').nth(2).locator('[data-batch-download]'))
      .toHaveCount(0);
    await expect(page.locator('#batchStatus .batch-item').nth(0).locator('[data-open-project]'))
      .toBeDisabled();
    await expect(page.locator('#batchGeneratedDownloads .batch-download-link')).toHaveCount(3);
    await expect(page.locator('#batchStatus .batch-item [data-batch-download]').first())
      .toHaveAttribute('download', '');
    await assertGeometry(page, 'batch', viewport);
  }
});
