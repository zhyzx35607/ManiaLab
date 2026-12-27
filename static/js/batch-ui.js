/* Heterogeneous batch gacha UI: in-place polling updates + per-song overrides + detail jump. */
(function (root) {
  'use strict';

  const { apiJson, showToast, downloadBlob, pollJob, bindDropzone } = root.MLCore;

  const STYLE_LABELS = {
    ai_auto: 'AI 自适应',
    vocal_release: '华语放手',
    tourney_release: '赛图放手',
    pop_narrative: '流行叙事',
    rhythm_percussive: '节奏踩鼓',
    balanced: '综合平衡',
  };

  const state = {
    items: [], // { id, title, artist, bpm, offset, cached, override, status, message, candidateIds, error }
    activeBatchId: null,
    running: false,
  };

  function el(tag, attrs, text) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined || v === false) continue;
        if (k === 'class') node.className = v;
        else node.setAttribute(k, v === true ? '' : String(v));
      }
    }
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function updateSummary() {
    const countLabel = document.getElementById('batchCountLabel');
    const runBtn = document.getElementById('batchRunBtn');
    const zipBtn = document.getElementById('batchExportZipBtn');
    const packBtn = document.getElementById('batchExportPackBtn');
    const hasDone = state.items.some((item) => item.candidateIds && item.candidateIds.length > 0);
    if (countLabel) countLabel.textContent = `已加入 ${state.items.length} 首（最多 20 首）`;
    if (runBtn) runBtn.disabled = state.running || state.items.length === 0;
    if (zipBtn) zipBtn.disabled = state.running || !hasDone;
    if (packBtn) packBtn.disabled = state.running || !hasDone;
  }

  function readGlobalDefaults() {
    const keys = Number(document.getElementById('batchDefaultKeys')?.value || 7);
    const generationMode = document.getElementById('batchDefaultGenMode')?.value || 'v32_agent';
    const style = document.getElementById('batchDefaultStyle')?.value || 'ai_auto';
    const diffRaw = document.getElementById('batchDefaultDifficulty')?.value;
    const difficulty = diffRaw === '' || diffRaw === undefined ? 5.5 : Number(diffRaw);
    const drawCount = Number(document.getElementById('batchDefaultDrawCount')?.value || 1);
    const prompt = (document.getElementById('batchDefaultPrompt')?.value || '').trim();
    return {
      keysets: [keys],
      keys,
      generation_mode: generationMode,
      style_preset: style,
      difficulty: Number.isFinite(difficulty) ? difficulty : 5.5,
      draw_count: Number.isInteger(drawCount) && drawCount >= 1 && drawCount <= 4 ? drawCount : 1,
      director_prompt: prompt,
      timing_confirmed: true,
    };
  }

  function buildOverridePayload(item) {
    const ov = item.override || {};
    const out = {};
    if (ov.style_preset) out.style_preset = ov.style_preset;
    if (ov.difficulty !== undefined && ov.difficulty !== '' && Number.isFinite(Number(ov.difficulty))) {
      out.difficulty = Number(ov.difficulty);
    }
    if (ov.draw_count) out.draw_count = Number(ov.draw_count);
    if (ov.director_prompt && ov.director_prompt.trim()) out.director_prompt = ov.director_prompt.trim();
    if (ov.keys) out.keysets = [Number(ov.keys)];
    if (ov.bpm !== undefined && ov.bpm !== '' && Number.isFinite(Number(ov.bpm))) out.bpm = Number(ov.bpm);
    if (ov.offset !== undefined && ov.offset !== '' && Number.isFinite(Number(ov.offset))) out.offset = Number(ov.offset);
    return out;
  }

  function renderActions(container, item) {
    container.innerHTML = '';
    const rerollBtn = el('button', { type: 'button', class: 'btn btn-ghost btn-xs', 'data-role': 'reroll-btn' }, '再抽一版');
    rerollBtn.disabled = state.running;
    rerollBtn.addEventListener('click', () => runSingleReroll(item));
    container.appendChild(rerollBtn);

    if (item.candidateIds && item.candidateIds.length > 0) {
      const detailBtn = el('button', { type: 'button', class: 'btn btn-ghost btn-xs', 'data-role': 'detail-btn' }, '查看详情');
      detailBtn.addEventListener('click', () => {
        if (root.MLApp?.openProject) {
          root.MLApp.openProject(item.id);
        }
      });
      container.appendChild(detailBtn);

      const dlBtn = el('button', { type: 'button', class: 'btn btn-primary btn-xs', 'data-role': 'dl-btn' }, '下载 .osz');
      dlBtn.addEventListener('click', () => {
        const query = item.candidateIds.length === 1
          ? `candidate_id=${encodeURIComponent(item.candidateIds[0])}`
          : `candidate_ids=${encodeURIComponent(item.candidateIds.join(','))}`;
        root.MLCore.triggerDownload(`/api/projects/${encodeURIComponent(item.id)}/export/osz?${query}`);
      });
      container.appendChild(dlBtn);
    }
  }

  function statusPillClass(status) {
    if (status === '已完成') return 'status-chip status-ok';
    if (status === '失败' || status === '分析失败') return 'status-chip status-err';
    if (status === '生成中' || status === '重抽中' || status === '分析中') return 'status-chip status-run';
    return 'status-chip';
  }

  /**
   * Update dynamic cells in place WITHOUT destroying tbody DOM so open
   * <details> override panels and active inputs stay untouched during polling.
   */
  function syncRowsInPlace() {
    const tbody = document.getElementById('batchSongRows');
    if (!tbody) return;
    for (const item of state.items) {
      const tr = tbody.querySelector(`tr[data-project-id="${CSS.escape(item.id)}"]`);
      if (!tr) {
        renderRows();
        return;
      }
      const badge = tr.querySelector('[data-role="cache-badge"]');
      if (badge) {
        badge.className = item.cached ? 'pill pill-ok' : 'pill pill-warn';
        badge.textContent = item.cached ? '已缓存' : '首次分析';
      }
      const bpmLabel = tr.querySelector('[data-role="bpm-label"]');
      if (bpmLabel) {
        const bpmText = item.bpm ? `${Number(item.bpm).toFixed(1)} BPM` : '自动测拍';
        const offText = item.bpm && item.offset !== undefined ? ` · ${Math.round(Number(item.offset))}ms` : '';
        bpmLabel.textContent = bpmText + offText;
      }
      const stText = tr.querySelector('[data-role="status-text"]');
      if (stText) {
        stText.className = statusPillClass(item.status || '待处理');
        stText.textContent = item.status || '待处理';
      }
      const stMsg = tr.querySelector('[data-role="status-msg"]');
      if (stMsg) {
        stMsg.textContent = item.message || '';
        stMsg.classList.toggle('hidden', !item.message);
      }
      const actWrap = tr.querySelector('[data-role="actions-wrap"]');
      if (actWrap) {
        const hasDl = Boolean(actWrap.querySelector('[data-role="dl-btn"]'));
        const wantDl = Boolean(item.candidateIds && item.candidateIds.length > 0);
        if (hasDl !== wantDl) {
          renderActions(actWrap, item);
        } else {
          const reroll = actWrap.querySelector('[data-role="reroll-btn"]');
          if (reroll) reroll.disabled = state.running;
        }
      }
    }
    updateSummary();
  }

  function renderRows() {
    const tbody = document.getElementById('batchSongRows');
    if (!tbody) return;
    tbody.innerHTML = '';
    if (!state.items.length) {
      const tr = el('tr', { class: 'empty-row' });
      tr.appendChild(el('td', { colspan: '7' }, '请先导入至少 1 首音频或 .osz 音源包'));
      tbody.appendChild(tr);
      updateSummary();
      return;
    }

    for (const item of state.items) {
      const tr = el('tr', { 'data-project-id': item.id });

      // Title + expandable advanced override (stays open during polling!)
      const tdTitle = el('td');
      tdTitle.appendChild(el('strong', { class: 'song-title-cell' }, item.title || item.id));
      const detail = el('details', { class: 'override-detail' });
      detail.appendChild(el('summary', { class: 'hint' }, '专属提示词 / 键数 / BPM'));
      const grid = el('div', { class: 'override-grid' });

      const promptInput = el('input', {
        type: 'text',
        maxlength: '600',
        placeholder: '单曲专属要求（留空跟随全局）',
        value: item.override.director_prompt || '',
      });
      promptInput.addEventListener('change', () => {
        item.override.director_prompt = promptInput.value.trim();
      });

      const keySelect = el('select');
      keySelect.appendChild(el('option', { value: '' }, '键数：跟随全局'));
      for (const k of [6, 7, 8, 9, 10]) {
        const opt = el('option', { value: String(k) }, `${k}K`);
        if (String(item.override.keys || '') === String(k)) opt.selected = true;
        keySelect.appendChild(opt);
      }
      keySelect.addEventListener('change', () => {
        item.override.keys = keySelect.value || '';
      });

      const bpmInput = el('input', {
        type: 'number',
        step: '0.01',
        placeholder: item.bpm ? `BPM ${item.bpm}` : 'BPM 自动',
        value: item.override.bpm ?? '',
      });
      bpmInput.addEventListener('change', () => {
        item.override.bpm = bpmInput.value;
      });

      const offsetInput = el('input', {
        type: 'number',
        step: '0.5',
        placeholder: item.offset !== undefined ? `Offset ${item.offset}` : 'Offset 自动',
        value: item.override.offset ?? '',
      });
      offsetInput.addEventListener('change', () => {
        item.override.offset = offsetInput.value;
      });

      grid.append(promptInput, keySelect, bpmInput, offsetInput);
      detail.appendChild(grid);
      tdTitle.appendChild(detail);
      tr.appendChild(tdTitle);

      // Cache / BPM
      const tdMeta = el('td');
      const cacheBadge = el(
        'span',
        { class: item.cached ? 'pill pill-ok' : 'pill pill-warn', 'data-role': 'cache-badge' },
        item.cached ? '已缓存' : '首次分析',
      );
      tdMeta.appendChild(cacheBadge);
      const bpmText = item.bpm ? `${Number(item.bpm).toFixed(1)} BPM` : '自动测拍';
      const offText = item.bpm && item.offset !== undefined ? ` · ${Math.round(Number(item.offset))}ms` : '';
      tdMeta.appendChild(el('div', { class: 'hint mono-num', 'data-role': 'bpm-label' }, bpmText + offText));
      tr.appendChild(tdMeta);

      // Style override
      const tdStyle = el('td');
      const styleSel = el('select', { 'data-role': 'style-select' });
      styleSel.appendChild(el('option', { value: '' }, '跟随全局'));
      for (const [val, label] of Object.entries(STYLE_LABELS)) {
        const opt = el('option', { value: val }, label);
        if (item.override.style_preset === val) opt.selected = true;
        styleSel.appendChild(opt);
      }
      styleSel.addEventListener('change', () => {
        item.override.style_preset = styleSel.value || '';
      });
      tdStyle.appendChild(styleSel);
      tr.appendChild(tdStyle);

      // Difficulty override
      const tdDiff = el('td');
      const diffInput = el('input', {
        type: 'number',
        min: '0',
        max: '15',
        step: '0.1',
        placeholder: '全局',
        'data-role': 'diff-input',
        value: item.override.difficulty ?? '',
      });
      diffInput.addEventListener('change', () => {
        item.override.difficulty = diffInput.value;
      });
      tdDiff.appendChild(diffInput);
      tr.appendChild(tdDiff);

      // Draw count override
      const tdDraw = el('td');
      const drawSel = el('select', { 'data-role': 'draw-select' });
      drawSel.appendChild(el('option', { value: '' }, '全局'));
      for (const n of [1, 2, 3, 4]) {
        const opt = el('option', { value: String(n) }, `${n} 版`);
        if (String(item.override.draw_count || '') === String(n)) opt.selected = true;
        drawSel.appendChild(opt);
      }
      drawSel.addEventListener('change', () => {
        item.override.draw_count = drawSel.value || '';
      });
      tdDraw.appendChild(drawSel);
      tr.appendChild(tdDraw);

      // Status
      const tdStatus = el('td');
      tdStatus.appendChild(el('span', { class: statusPillClass(item.status || '待处理'), 'data-role': 'status-text' }, item.status || '待处理'));
      tdStatus.appendChild(el('div', { class: item.message ? 'hint status-msg' : 'hint status-msg hidden', 'data-role': 'status-msg' }, item.message || ''));
      tr.appendChild(tdStatus);

      // Actions
      const tdAct = el('td');
      const actWrap = el('div', { class: 'inline-row action-wrap', 'data-role': 'actions-wrap' });
      renderActions(actWrap, item);
      tdAct.appendChild(actWrap);
      tr.appendChild(tdAct);

      tbody.appendChild(tr);
    }
    updateSummary();
  }

  function applySnapshot(snapshot) {
    if (!Array.isArray(snapshot?.items)) return;
    for (const row of snapshot.items) {
      const target = state.items.find((x) => x.id === row.project);
      if (!target) continue;
      target.status = row.status === 'done' ? '已完成' : row.status === 'error' ? '失败' : row.status === 'running' ? '生成中' : '排队中';
      target.message = row.message || row.error || '';
      const ids = row.result?.candidate_ids || (row.result?.candidate_id ? [row.result.candidate_id] : null);
      if (ids && ids.length) target.candidateIds = ids;
      if (row.result?.bpm !== undefined) target.bpm = row.result.bpm;
      if (row.result?.offset !== undefined) target.offset = row.result.offset;
      if (row.status === 'done') target.cached = true;
    }
    syncRowsInPlace();
  }

  async function importBatchFiles(files) {
    const remaining = 20 - state.items.length;
    if (remaining <= 0) {
      showToast('批量列表已满（上限 20 首）', 'error');
      return;
    }
    const statusText = document.getElementById('batchStatusText');
    let added = 0;
    for (const file of files.slice(0, remaining)) {
      const form = new FormData();
      form.append('files', file);
      if (statusText) statusText.textContent = `正在导入 ${file.name}…`;
      try {
        const proj = await apiJson('/api/import', { method: 'POST', body: form });
        const tempo = proj.manual_timing || proj.analysis?.tempo || proj.osz_timing || null;
        state.items.push({
          id: proj.id,
          title: proj.title || file.name,
          artist: proj.artist || '',
          bpm: tempo ? tempo.bpm : null,
          offset: tempo ? tempo.offset : undefined,
          cached: Boolean(proj.cache_status?.cached),
          override: {},
          status: proj.analysis ? '已就绪' : '待分析',
          message: tempo && tempo.source === 'osz_redline' ? '已提取 .osz 红线' : '',
          candidateIds: [],
        });
        added += 1;
      } catch (err) {
        showToast(`导入 ${file.name} 失败：${err.message}`, 'error');
      }
    }
    if (statusText) statusText.textContent = `已导入 ${added} 首，共 ${state.items.length} 首`;
    renderRows();
  }

  async function runBatch() {
    if (state.running || !state.items.length) return;
    state.running = true;
    syncRowsInPlace();
    const statusText = document.getElementById('batchStatusText');
    const resumeBtn = document.getElementById('batchResumeBtn');
    if (resumeBtn) resumeBtn.classList.add('hidden');
    try {
      const defaults = readGlobalDefaults();
      const overrides = {};
      for (const item of state.items) {
        const ov = buildOverridePayload(item);
        if (Object.keys(ov).length) overrides[item.id] = ov;
      }
      const payload = {
        ...defaults,
        projects: state.items.map((item) => item.id),
        per_project_overrides: overrides,
      };
      const submitted = await apiJson('/api/batch/agent-generate', { method: 'POST', json: payload });
      state.activeBatchId = submitted.id;
      if (statusText) statusText.textContent = `批量 Agent 抽卡运行中（批次 ${submitted.id.slice(0, 8)}）…`;
      const finalJob = await pollJob(submitted.id, (snapshot) => {
        applySnapshot(snapshot);
      });
      if (finalJob.status === 'done') {
        if (statusText) statusText.textContent = '批量抽卡全部完成，可点「查看详情」审阅或打包导出';
        showToast('批量抽卡全部完成', 'ok');
      } else {
        if (statusText) statusText.textContent = `批次未全部完成：${finalJob.status}`;
        if (resumeBtn) resumeBtn.classList.remove('hidden');
      }
      document.dispatchEvent(new CustomEvent('ml:refresh-status'));
    } catch (err) {
      if (statusText) statusText.textContent = `批量失败：${err.message}`;
      showToast(err.message, 'error');
    } finally {
      state.running = false;
      syncRowsInPlace();
    }
  }

  async function runSingleReroll(item) {
    if (state.running) return;
    state.running = true;
    item.status = '重抽中';
    item.message = '';
    syncRowsInPlace();
    try {
      const defaults = readGlobalDefaults();
      const ov = buildOverridePayload(item);
      ov.variation_seed = Math.floor(Math.random() * 1_000_000);
      const submitted = await apiJson('/api/batch/agent-generate', {
        method: 'POST',
        json: {
          ...defaults,
          projects: [item.id],
          per_project_overrides: { [item.id]: ov },
        },
      });
      const finalJob = await pollJob(submitted.id, (snapshot) => {
        const row = Array.isArray(snapshot.items) ? snapshot.items[0] : null;
        if (row) {
          item.message = row.message || '';
          syncRowsInPlace();
        }
      });
      const row = Array.isArray(finalJob.items) ? finalJob.items[0] : null;
      if (finalJob.status === 'done' && row) {
        const ids = row.result?.candidate_ids || (row.result?.candidate_id ? [row.result.candidate_id] : []);
        if (ids.length) item.candidateIds = ids;
        if (row.result?.bpm !== undefined) item.bpm = row.result.bpm;
        if (row.result?.offset !== undefined) item.offset = row.result.offset;
        item.cached = true;
        item.status = '已完成';
        item.message = `已重抽（${ids.length} 版）`;
        document.dispatchEvent(new CustomEvent('ml:refresh-status'));
        showToast(`${item.title} 已重抽完成`, 'ok');
      } else {
        item.status = '失败';
        item.message = row?.error || finalJob.error || '重抽失败';
        showToast(item.message, 'error');
      }
    } catch (err) {
      item.status = '失败';
      item.message = err.message;
      showToast(err.message, 'error');
    } finally {
      state.running = false;
      syncRowsInPlace();
    }
  }

  async function resumeBatch() {
    if (!state.activeBatchId || state.running) return;
    state.running = true;
    syncRowsInPlace();
    try {
      const submitted = await apiJson(`/api/batch/jobs/${encodeURIComponent(state.activeBatchId)}/resume`, {
        method: 'POST',
        json: {},
      });
      await pollJob(submitted.id, (snapshot) => {
        applySnapshot(snapshot);
      });
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      state.running = false;
      syncRowsInPlace();
    }
  }

  async function exportBatch(pack) {
    const doneItems = state.items.filter((item) => item.candidateIds && item.candidateIds.length > 0);
    if (!doneItems.length) return;
    const payload = {
      items: doneItems.map((item) => ({
        project: item.id,
        candidate_ids: item.candidateIds,
      })),
    };
    const endpoint = pack ? '/api/batch/export-pack' : '/api/batch/export-osz';
    const filename = pack ? 'ManiaLab-Pack.osz' : 'ManiaLab-Batch.zip';
    try {
      await downloadBlob(endpoint, { method: 'POST', json: payload }, filename);
    } catch (err) {
      showToast(err.message, 'error');
    }
  }

  function init() {
    bindDropzone(
      document.querySelector('label[for="batchFileInput"]'),
      document.getElementById('batchFileInput'),
      importBatchFiles,
    );
    document.getElementById('batchRunBtn')?.addEventListener('click', runBatch);
    document.getElementById('batchResumeBtn')?.addEventListener('click', resumeBatch);
    document.getElementById('batchExportZipBtn')?.addEventListener('click', () => exportBatch(false));
    document.getElementById('batchExportPackBtn')?.addEventListener('click', () => exportBatch(true));
    renderRows();
  }

  root.MLBatchUI = { init, getState: () => state };
})(window);
