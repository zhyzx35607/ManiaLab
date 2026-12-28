/* Heterogeneous batch gacha UI: in-place polling updates + per-song overrides + detail jump. */
(function (root) {
  'use strict';

  const { apiJson, showToast, downloadBlob, pollJob, bindDropzone } = root.MLCore;

  const STYLE_LABELS = {
    ai_auto: 'AI 自适应',
    vocal_release: '华语放手',
    tourney_release: '赛图放手',
    high_diff_release: '高难压放',
    pop_narrative: '流行叙事',
    rhythm_percussive: '节奏踩鼓',
    balanced: '综合平衡',
  };

  const STORAGE_KEY_BATCH_ID = 'ml_active_batch_id';

  const state = {
    items: [], // { id, title, artist, bpm, offset, cached, override, status, message, candidateIds, summary, error }
    activeBatchId: null,
    activeJobId: null,
    viewingHistory: false,
    historyBatches: [],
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

  function extractCandidateIds(row) {
    if (!row || typeof row !== 'object') return [];
    const rawList = Array.isArray(row.candidate_ids) && row.candidate_ids.length
      ? row.candidate_ids
      : Array.isArray(row.result?.candidate_ids) && row.result.candidate_ids.length
        ? row.result.candidate_ids
        : null;
    if (rawList) {
      return Array.from(new Set(rawList.filter((v) => typeof v === 'string' && v)));
    }
    const single = typeof row.candidate_id === 'string' && row.candidate_id
      ? row.candidate_id
      : typeof row.result?.candidate_id === 'string' && row.result.candidate_id
        ? row.result.candidate_id
        : '';
    return single ? [single] : [];
  }

  function mapStatusLabel(rawStatus) {
    if (rawStatus === 'done') return '已完成';
    if (rawStatus === 'error') return '失败';
    if (rawStatus === 'running') return '生成中';
    if (rawStatus === 'queued') return '排队中';
    if (rawStatus === 'cancelled') return '已取消';
    if (rawStatus === 'interrupted') return '已中断';
    return '待处理';
  }

  function formatBatchOptionLabel(job) {
    const d = job.created_at ? new Date(Number(job.created_at) * 1000) : null;
    const pad = (n) => String(n).padStart(2, '0');
    const timeStr = d && !Number.isNaN(d.getTime())
      ? `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`
      : '未知时间';
    const total = job.counts?.total ?? (Array.isArray(job.items) ? job.items.length : 0);
    const done = job.counts?.done ?? (Array.isArray(job.items) ? job.items.filter((x) => x.status === 'done').length : 0);
    const stateTag = job.status === 'running' || job.status === 'queued'
      ? '运行中'
      : job.status === 'error'
        ? '含失败'
        : job.status === 'cancelled'
          ? '已取消'
          : job.status === 'interrupted'
            ? '已中断'
            : '已完成';
    return `${timeStr} · ${done}/${total} 首 · ${stateTag} (${String(job.id || '').slice(0, 8)})`;
  }

  function updateProgressBar(jobOrItems) {
    const wrap = document.getElementById('batchProgressWrap');
    const bar = document.getElementById('batchProgressBar');
    const countsEl = document.getElementById('batchProgressCounts');
    if (!wrap || !bar || !countsEl) return;

    const isArray = Array.isArray(jobOrItems);
    const items = isArray ? jobOrItems : (Array.isArray(jobOrItems?.items) ? jobOrItems.items : state.items);
    const total = !isArray && jobOrItems?.counts?.total !== undefined ? Number(jobOrItems.counts.total) : items.length;
    if (!total) {
      wrap.classList.add('hidden');
      bar.style.width = '0%';
      countsEl.textContent = '';
      return;
    }

    const doneCount = !isArray && jobOrItems?.counts?.done !== undefined
      ? Number(jobOrItems.counts.done)
      : items.filter((it) => it.status === 'done' || it.status === '已完成').length;
    const errCount = !isArray && jobOrItems?.counts?.error !== undefined
      ? Number(jobOrItems.counts.error)
      : items.filter((it) => it.status === 'error' || it.status === '失败').length;
    const runningCount = !isArray && jobOrItems?.counts?.running !== undefined
      ? Number(jobOrItems.counts.running)
      : items.filter((it) => it.status === 'running' || it.status === '生成中' || it.status === '重抽中').length;
    const pct = !isArray && typeof jobOrItems?.progress === 'number'
      ? Math.max(0, Math.min(100, Math.round(jobOrItems.progress)))
      : Math.round(((doneCount + errCount) / total) * 100);

    const parts = [`已完成 ${doneCount} / ${total} 首`];
    if (runningCount > 0) parts.push(`进行中 ${runningCount}`);
    if (errCount > 0) parts.push(`失败 ${errCount}`);
    countsEl.textContent = parts.join(' · ');

    if (doneCount > 0 || errCount > 0 || runningCount > 0 || state.running || (!isArray && jobOrItems?.id)) {
      wrap.classList.remove('hidden');
      bar.style.width = `${pct}%`;
    } else {
      wrap.classList.add('hidden');
      bar.style.width = '0%';
    }
  }

  function renderKpiBadges(container, summary) {
    if (!container) return;
    container.innerHTML = '';
    if (!summary || typeof summary !== 'object') {
      container.classList.add('hidden');
      return;
    }
    const tags = [];
    if (summary.keys) tags.push({ text: `${summary.keys}K`, cls: 'kpi-tag' });
    if (typeof summary.stars === 'number' && Number.isFinite(summary.stars)) {
      tags.push({ text: `${summary.stars.toFixed(2)}★`, cls: 'kpi-tag kpi-tag-accent' });
    }
    if (typeof summary.ln_ratio === 'number' && Number.isFinite(summary.ln_ratio)) {
      tags.push({ text: `${Math.round(summary.ln_ratio * 100)}% LN`, cls: 'kpi-tag' });
    }
    if (typeof summary.total_notes === 'number' && summary.total_notes > 0) {
      tags.push({ text: `${summary.total_notes} 物`, cls: 'kpi-tag' });
    }
    if (summary.agent_mode === 'llm_agent') {
      tags.push({ text: 'LLM 精修', cls: 'kpi-tag kpi-tag-ok' });
    } else if (summary.agent_mode === 'v32_pure') {
      tags.push({ text: '纯 V32', cls: 'kpi-tag kpi-tag-ok' });
    } else if (summary.agent_mode === 'adaptive_fallback') {
      tags.push({ text: '本地精修', cls: 'kpi-tag' });
    }
    if (typeof summary.applied_count === 'number' && summary.applied_count > 0) {
      tags.push({ text: `微雕 ${summary.applied_count}`, cls: 'kpi-tag kpi-tag-accent' });
    }
    if (typeof summary.leaks_filled === 'number' && summary.leaks_filled > 0) {
      tags.push({ text: `补漏 ${summary.leaks_filled}`, cls: 'kpi-tag kpi-tag-accent' });
    }
    if (!tags.length) {
      container.classList.add('hidden');
      return;
    }
    for (const t of tags) {
      container.appendChild(el('span', { class: t.cls }, t.text));
    }
    container.classList.remove('hidden');
  }

  function updateSummary() {
    const countLabel = document.getElementById('batchCountLabel');
    const runBtn = document.getElementById('batchRunBtn');
    const cancelBtn = document.getElementById('batchCancelBtn');
    const zipBtn = document.getElementById('batchExportZipBtn');
    const packBtn = document.getElementById('batchExportPackBtn');
    const hasDone = state.items.some((item) => item.candidateIds && item.candidateIds.length > 0);
    if (countLabel) countLabel.textContent = `已加入 ${state.items.length} 首（最多 20 首）`;
    if (runBtn) runBtn.disabled = state.running || state.items.length === 0;
    if (cancelBtn) {
      cancelBtn.classList.toggle('hidden', !(state.running && state.activeJobId));
      if (!state.running) {
        cancelBtn.disabled = false;
        cancelBtn.textContent = '取消生成';
      }
    }
    if (zipBtn) zipBtn.disabled = state.running || !hasDone;
    if (packBtn) packBtn.disabled = state.running || !hasDone;
  }

  function readGlobalDefaults() {
    const keys = Number(document.getElementById('batchDefaultKeys')?.value || 7);
    const generationMode = document.getElementById('batchDefaultGenMode')?.value || 'v32_agent';
    const style = document.getElementById('batchDefaultStyle')?.value || 'ai_auto';
    const diffRaw = (document.getElementById('batchDefaultDifficulty')?.value || '').trim();
    const drawCount = Number(document.getElementById('batchDefaultDrawCount')?.value || 1);
    const prompt = (document.getElementById('batchDefaultPrompt')?.value || '').trim();
    const payload = {
      keysets: [keys],
      keys,
      generation_mode: generationMode,
      style_preset: style,
      draw_count: Number.isInteger(drawCount) && drawCount >= 1 && drawCount <= 4 ? drawCount : 1,
      director_prompt: prompt,
      timing_confirmed: true,
    };
    if (diffRaw !== '' && Number.isFinite(Number(diffRaw))) {
      payload.difficulty = Number(diffRaw);
    }
    return payload;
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
      const kpiWrap = tr.querySelector('[data-role="kpi-badges"]');
      if (kpiWrap) {
        renderKpiBadges(kpiWrap, item.summary);
      }
      const isRowActive = item.status === '生成中' || item.status === '重抽中';
      tr.classList.toggle('row-active', isRowActive);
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
      const isRowActive = item.status === '生成中' || item.status === '重抽中';
      const tr = el('tr', {
        'data-project-id': item.id,
        class: isRowActive ? 'row-active' : '',
      });

      // Title + KPI inline badges + expandable advanced override (stays open during polling!)
      const tdTitle = el('td', { class: 'col-title' });
      tdTitle.appendChild(el('strong', { class: 'song-title-cell' }, item.title || item.id));
      const kpiWrap = el('div', { class: 'kpi-inline-row hidden', 'data-role': 'kpi-badges' });
      renderKpiBadges(kpiWrap, item.summary);
      tdTitle.appendChild(kpiWrap);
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
      if (row.title && (!target.title || target.title === target.id)) target.title = row.title;
      target.status = mapStatusLabel(row.status);
      target.message = row.message || row.error || '';
      const ids = extractCandidateIds(row);
      if (ids.length) target.candidateIds = ids;
      if (row.bpm !== undefined && row.bpm !== null) target.bpm = row.bpm;
      else if (row.result?.bpm !== undefined) target.bpm = row.result.bpm;
      if (row.offset !== undefined && row.offset !== null) target.offset = row.offset;
      else if (row.result?.offset !== undefined) target.offset = row.result.offset;
      if (row.cached !== undefined) target.cached = Boolean(row.cached);
      if (row.summary && typeof row.summary === 'object') target.summary = row.summary;
      if (row.status === 'done') target.cached = true;
    }
    updateProgressBar(snapshot);
    syncRowsInPlace();
  }

  function renderHistorySelect() {
    const sel = document.getElementById('batchHistorySelect');
    if (!sel) return;
    sel.innerHTML = '';
    sel.appendChild(el('option', { value: '' }, '历史批次…'));
    for (const job of state.historyBatches) {
      const opt = el('option', { value: job.id }, formatBatchOptionLabel(job));
      if (job.id === state.activeBatchId) opt.selected = true;
      sel.appendChild(opt);
    }
  }

  async function refreshHydratedJobInPlace(jobId) {
    try {
      const hydrated = await apiJson(`/api/batch/jobs/${encodeURIComponent(jobId)}`);
      applySnapshot(hydrated);
      return hydrated;
    } catch (_err) {
      return null;
    }
  }

  async function pollBatchReconnect(jobId) {
    state.running = true;
    state.activeJobId = jobId;
    syncRowsInPlace();
    const statusText = document.getElementById('batchStatusText');
    const resumeBtn = document.getElementById('batchResumeBtn');
    try {
      const finalJob = await pollJob(jobId, (snapshot) => {
        applySnapshot(snapshot);
      });
      const hydrated = await refreshHydratedJobInPlace(jobId);
      state.viewingHistory = true;
      if (finalJob.status === 'done') {
        if (statusText) statusText.textContent = '批量抽卡全部完成，可点「查看详情」审阅或打包导出';
        if (resumeBtn) resumeBtn.classList.add('hidden');
        showToast('批量抽卡全部完成', 'ok');
      } else if (finalJob.status === 'cancelled') {
        if (statusText) statusText.textContent = '生成已暂停（已完成曲目已保留，可点「续跑未完成」继续）';
        if (resumeBtn) resumeBtn.classList.toggle('hidden', hydrated?.resume_available === false);
        showToast('已暂停生成，可随时点「续跑未完成」继续', 'info');
      } else {
        if (statusText) statusText.textContent = `批次未全部完成：${mapStatusLabel(finalJob.status)}`;
        if (resumeBtn) resumeBtn.classList.remove('hidden');
      }
      document.dispatchEvent(new CustomEvent('ml:refresh-status'));
      await loadBatchHistory({ autoRestore: false });
    } catch (err) {
      if (statusText) statusText.textContent = `续接批次失败：${err.message}`;
    } finally {
      state.running = false;
      state.activeJobId = null;
      syncRowsInPlace();
    }
  }

  function restoreBatchJob(job, { reconnect = true } = {}) {
    if (!job || !Array.isArray(job.items)) return;
    const isActive = job.status === 'running' || job.status === 'queued';
    state.activeBatchId = job.id;
    state.viewingHistory = !isActive;
    try {
      sessionStorage.setItem(STORAGE_KEY_BATCH_ID, job.id);
    } catch (_err) {
      // Ignore storage quota errors.
    }
    state.items = job.items.map((row) => ({
      id: row.project,
      title: row.title || row.project,
      artist: row.artist || '',
      bpm: row.bpm ?? null,
      offset: row.offset !== undefined && row.offset !== null ? row.offset : undefined,
      cached: Boolean(row.cached || row.status === 'done'),
      override: row.override && typeof row.override === 'object' ? { ...row.override } : {},
      status: mapStatusLabel(row.status),
      message: row.message || row.error || '',
      candidateIds: extractCandidateIds(row),
      summary: row.summary && typeof row.summary === 'object' ? row.summary : null,
    }));

    const statusText = document.getElementById('batchStatusText');
    const resumeBtn = document.getElementById('batchResumeBtn');
    const sel = document.getElementById('batchHistorySelect');
    if (sel) sel.value = job.id;
    if (resumeBtn) resumeBtn.classList.toggle('hidden', !job.resume_available);
    if (statusText) {
      if (isActive) {
        statusText.textContent = `已自动续接运行中批次 ${String(job.id).slice(0, 8)}…`;
      } else {
        const doneCount = job.counts?.done ?? state.items.filter((x) => x.status === '已完成').length;
        statusText.textContent = `已恢复历史批次 ${String(job.id).slice(0, 8)}（${doneCount}/${state.items.length} 首已完成）`;
      }
    }
    updateProgressBar(job);
    renderRows();

    if (reconnect && isActive && !state.running) {
      pollBatchReconnect(job.id);
    }
  }

  async function loadBatchHistory({ autoRestore = false } = {}) {
    try {
      const data = await apiJson('/api/batch/jobs?limit=15');
      const batches = Array.isArray(data?.items) ? data.items : [];
      state.historyBatches = batches;
      renderHistorySelect();

      if (autoRestore && state.items.length === 0 && batches.length > 0) {
        let savedId = '';
        try {
          savedId = sessionStorage.getItem(STORAGE_KEY_BATCH_ID) || '';
        } catch (_err) {
          savedId = '';
        }
        const activeBatch = batches.find((b) => b.status === 'running' || b.status === 'queued');
        const savedBatch = savedId ? batches.find((b) => b.id === savedId) : null;
        const chosen = activeBatch || savedBatch || batches[0];
        if (chosen) {
          restoreBatchJob(chosen, { reconnect: true });
        }
      }
    } catch (_err) {
      // History restore is best-effort and must not block the workbench.
    }
  }

  function clearBatchList() {
    if (state.running) {
      showToast('当前有批次运行中，完成后再新建空白列表', 'info');
      return;
    }
    state.items = [];
    state.activeBatchId = null;
    state.viewingHistory = false;
    try {
      sessionStorage.removeItem(STORAGE_KEY_BATCH_ID);
    } catch (_err) {
      // Ignore storage errors.
    }
    const sel = document.getElementById('batchHistorySelect');
    if (sel) sel.value = '';
    document.getElementById('batchResumeBtn')?.classList.add('hidden');
    const statusText = document.getElementById('batchStatusText');
    if (statusText) statusText.textContent = '尚未导入歌曲';
    updateProgressBar([]);
    renderRows();
  }

  async function importBatchFiles(files) {
    if (state.viewingHistory) {
      state.items = [];
      state.activeBatchId = null;
      state.viewingHistory = false;
      try {
        sessionStorage.removeItem(STORAGE_KEY_BATCH_ID);
      } catch (_err) {
        // Ignore storage errors.
      }
      const sel = document.getElementById('batchHistorySelect');
      if (sel) sel.value = '';
      document.getElementById('batchResumeBtn')?.classList.add('hidden');
      showToast('已开始新批次（历史批次仍可在右上角下拉切换）', 'info');
    }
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
          summary: null,
        });
        added += 1;
      } catch (err) {
        showToast(`导入 ${file.name} 失败：${err.message}`, 'error');
      }
    }
    if (statusText) statusText.textContent = `已导入 ${added} 首，共 ${state.items.length} 首`;
    updateProgressBar(state.items);
    renderRows();
  }

  async function runBatch() {
    if (state.running || !state.items.length) return;
    state.running = true;
    state.viewingHistory = false;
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
      state.activeJobId = submitted.id;
      syncRowsInPlace();
      try {
        sessionStorage.setItem(STORAGE_KEY_BATCH_ID, submitted.id);
      } catch (_err) {
        // Ignore storage errors.
      }
      if (statusText) statusText.textContent = `批量 Agent 抽卡运行中（批次 ${submitted.id.slice(0, 8)}）…`;
      updateProgressBar(submitted);
      const finalJob = await pollJob(submitted.id, (snapshot) => {
        applySnapshot(snapshot);
      });
      const hydrated = await refreshHydratedJobInPlace(submitted.id);
      state.viewingHistory = true;
      if (finalJob.status === 'done') {
        if (statusText) statusText.textContent = '批量抽卡全部完成，可点「查看详情」审阅或打包导出';
        showToast('批量抽卡全部完成', 'ok');
      } else if (finalJob.status === 'cancelled') {
        if (statusText) statusText.textContent = '生成已暂停（已完成曲目已保留，可点「续跑未完成」继续）';
        if (resumeBtn) resumeBtn.classList.toggle('hidden', hydrated?.resume_available === false);
        showToast('已暂停生成，可随时点「续跑未完成」继续', 'info');
      } else {
        if (statusText) statusText.textContent = `批次未全部完成：${mapStatusLabel(finalJob.status)}`;
        if (resumeBtn) resumeBtn.classList.remove('hidden');
      }
      document.dispatchEvent(new CustomEvent('ml:refresh-status'));
      await loadBatchHistory({ autoRestore: false });
    } catch (err) {
      if (statusText) statusText.textContent = `批量失败：${err.message}`;
      showToast(err.message, 'error');
    } finally {
      state.running = false;
      state.activeJobId = null;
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
      state.activeJobId = submitted.id;
      syncRowsInPlace();
      const finalJob = await pollJob(submitted.id, (snapshot) => {
        const row = Array.isArray(snapshot.items) ? snapshot.items[0] : null;
        if (row) {
          item.message = row.message || '';
          syncRowsInPlace();
        }
      });
      let row = Array.isArray(finalJob.items) ? finalJob.items[0] : null;
      try {
        const hydrated = await apiJson(`/api/batch/jobs/${encodeURIComponent(submitted.id)}`);
        if (Array.isArray(hydrated.items) && hydrated.items[0]) {
          row = hydrated.items[0];
        }
      } catch (_err) {
        // Fallback to poll snapshot row.
      }
      if (finalJob.status === 'cancelled') {
        item.status = '已取消';
        item.message = '已暂停重抽';
        showToast('已暂停重抽', 'info');
      } else if (finalJob.status === 'done' && row) {
        const ids = extractCandidateIds(row);
        if (ids.length) item.candidateIds = ids;
        if (row.bpm !== undefined && row.bpm !== null) item.bpm = row.bpm;
        else if (row.result?.bpm !== undefined) item.bpm = row.result.bpm;
        if (row.offset !== undefined && row.offset !== null) item.offset = row.offset;
        else if (row.result?.offset !== undefined) item.offset = row.result.offset;
        if (row.summary && typeof row.summary === 'object') item.summary = row.summary;
        item.cached = true;
        item.status = '已完成';
        item.message = `已重抽（${ids.length} 版）`;
        document.dispatchEvent(new CustomEvent('ml:refresh-status'));
        await loadBatchHistory({ autoRestore: false });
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
      state.activeJobId = null;
      syncRowsInPlace();
    }
  }

  async function cancelBatch() {
    if (!state.activeJobId) return;
    const cancelBtn = document.getElementById('batchCancelBtn');
    const statusText = document.getElementById('batchStatusText');
    if (cancelBtn) {
      cancelBtn.disabled = true;
      cancelBtn.textContent = '正在停止…';
    }
    try {
      await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/cancel`, { method: 'POST', json: {} });
      if (statusText) statusText.textContent = '正在停止生成，已完成曲目将保留…';
      showToast('正在停止生成…', 'info');
    } catch (err) {
      if (cancelBtn) {
        cancelBtn.disabled = false;
        cancelBtn.textContent = '取消生成';
      }
      showToast(`取消失败：${err.message}`, 'error');
    }
  }

  async function resumeBatch() {
    if (!state.activeBatchId || state.running) return;
    state.running = true;
    state.viewingHistory = false;
    syncRowsInPlace();
    try {
      const submitted = await apiJson(`/api/batch/jobs/${encodeURIComponent(state.activeBatchId)}/resume`, {
        method: 'POST',
        json: {},
      });
      state.activeBatchId = submitted.id;
      state.activeJobId = submitted.id;
      syncRowsInPlace();
      try {
        sessionStorage.setItem(STORAGE_KEY_BATCH_ID, submitted.id);
      } catch (_err) {
        // Ignore storage errors.
      }
      const finalJob = await pollJob(submitted.id, (snapshot) => {
        applySnapshot(snapshot);
      });
      const hydrated = await refreshHydratedJobInPlace(submitted.id);
      state.viewingHistory = true;
      if (finalJob.status === 'cancelled') {
        const statusText = document.getElementById('batchStatusText');
        const resumeBtn = document.getElementById('batchResumeBtn');
        if (statusText) statusText.textContent = '生成已暂停（已完成曲目已保留，可点「续跑未完成」继续）';
        if (resumeBtn) resumeBtn.classList.toggle('hidden', hydrated?.resume_available === false);
        showToast('已暂停生成，可随时点「续跑未完成」继续', 'info');
      }
      await loadBatchHistory({ autoRestore: false });
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      state.running = false;
      state.activeJobId = null;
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
    document.getElementById('batchCancelBtn')?.addEventListener('click', cancelBatch);
    document.getElementById('batchResumeBtn')?.addEventListener('click', resumeBatch);
    document.getElementById('batchExportZipBtn')?.addEventListener('click', () => exportBatch(false));
    document.getElementById('batchExportPackBtn')?.addEventListener('click', () => exportBatch(true));
    document.getElementById('batchClearBtn')?.addEventListener('click', clearBatchList);
    document.getElementById('batchHistorySelect')?.addEventListener('change', async (e) => {
      const jobId = e.target.value;
      if (!jobId) {
        clearBatchList();
        return;
      }
      if (state.running) {
        showToast('当前批次运行中，完成后再切换历史', 'info');
        e.target.value = state.activeBatchId || '';
        return;
      }
      try {
        const job = await apiJson(`/api/batch/jobs/${encodeURIComponent(jobId)}`);
        restoreBatchJob(job, { reconnect: true });
      } catch (err) {
        showToast(`加载历史批次失败：${err.message}`, 'error');
      }
    });
    renderRows();
    loadBatchHistory({ autoRestore: true });
  }

  root.MLBatchUI = { init, getState: () => state, loadBatchHistory };
})(window);
