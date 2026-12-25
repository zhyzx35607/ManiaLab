/* ManiaLab 3.0 minimal dual-tab workbench controller. */
(function (root) {
  'use strict';

  const { apiJson, showToast, formatTime, formatBytes, triggerDownload, pollJob, bindDropzone } = root.MLCore;

  const state = {
    project: null,
    activeJobId: null,
    selectedKeys: new Set([7]),
    lastRunCandidateIds: [],
    providerPresets: {},
    clearApiKeyPending: false,
  };

  function setActiveTab(tab) {
    const isSingle = tab === 'single';
    document.getElementById('tabBtnSingle')?.classList.toggle('active', isSingle);
    document.getElementById('tabBtnSingle')?.setAttribute('aria-selected', String(isSingle));
    document.getElementById('tabBtnBatch')?.classList.toggle('active', !isSingle);
    document.getElementById('tabBtnBatch')?.setAttribute('aria-selected', String(!isSingle));
    document.getElementById('tabSingle')?.classList.toggle('hidden', !isSingle);
    document.getElementById('tabBatch')?.classList.toggle('hidden', isSingle);
  }

  async function refreshStatus() {
    try {
      const data = await apiJson('/api/status');
      const v32El = document.getElementById('statusV32');
      const torosuEl = document.getElementById('statusTorosu');
      const stemEl = document.getElementById('statusStem');
      const cacheEl = document.getElementById('statusCache');
      if (v32El) {
        const ready = Boolean(data.v32_engine?.available);
        v32El.textContent = ready ? 'V32 就绪' : 'V32 未配置';
        v32El.className = 'pill ' + (ready ? 'pill-ok' : 'pill-warn');
      }
      if (torosuEl) {
        const ready = Boolean(data.torosu?.ready);
        torosuEl.textContent = ready ? 'Torosu 就绪' : 'Torosu 未构建';
        torosuEl.className = 'pill ' + (ready ? 'pill-ok' : 'pill-warn');
      }
      if (stemEl && data.settings_summary) {
        const engine = data.settings_summary.stem_engine === 'htdemucs_6s' ? 'HTDemucs-6s' : 'BS-Roformer-SW';
        stemEl.textContent = `分轨 ${engine}`;
      }
      if (cacheEl && data.settings_summary) {
        cacheEl.textContent = `已缓存 ${data.settings_summary.cache_songs || 0} 首`;
      }
      const recent = document.getElementById('recentProjects');
      if (recent && Array.isArray(data.projects)) {
        const currentVal = state.project?.id || '';
        recent.innerHTML = '';
        const def = document.createElement('option');
        def.value = '';
        def.textContent = '最近项目…';
        recent.appendChild(def);
        for (const proj of data.projects) {
          const opt = document.createElement('option');
          opt.value = proj.id;
          opt.textContent = proj.title || proj.id.slice(0, 8);
          if (proj.id === currentVal) opt.selected = true;
          recent.appendChild(opt);
        }
      }
    } catch (err) {
      showToast(`状态检测失败：${err.message}`, 'error');
    }
  }

  function renderTimingBadge(project) {
    const badge = document.getElementById('singleTimingBadge');
    const bpmIn = document.getElementById('singleBpmInput');
    const offsetIn = document.getElementById('singleOffsetInput');
    const tempo = project.manual_timing || project.analysis?.tempo || project.osz_timing || null;
    if (badge) {
      if (tempo) {
        const src = tempo.source === 'manual' ? '手动' : tempo.source === 'osz_redline' ? '.osz红线' : '自动';
        badge.textContent = `${Number(tempo.bpm).toFixed(2)} BPM · ${Math.round(Number(tempo.offset))} ms (${src})`;
      } else {
        badge.textContent = 'BPM 自动检测';
      }
    }
    if (bpmIn) bpmIn.value = tempo ? String(tempo.bpm) : '';
    if (offsetIn) offsetIn.value = tempo ? String(tempo.offset) : '';
  }

  function renderProject(project) {
    state.project = project;
    const bar = document.getElementById('singleSongBar');
    const titleEl = document.getElementById('singleSongTitle');
    const artistEl = document.getElementById('singleSongArtist');
    const player = document.getElementById('audioPlayer');
    const genBtn = document.getElementById('singleGenerateBtn');
    const jobText = document.getElementById('singleJobText');
    const metaTitle = document.getElementById('metaTitleInput');
    const metaArtist = document.getElementById('metaArtistInput');

    if (bar) bar.classList.remove('hidden');
    if (titleEl) titleEl.textContent = project.title || 'Untitled';
    if (artistEl) artistEl.textContent = project.artist || '';
    if (metaTitle) metaTitle.value = project.export_metadata?.TitleUnicode || project.title || '';
    if (metaArtist) metaArtist.value = project.export_metadata?.ArtistUnicode || project.artist || '';
    if (player && project.audio) {
      const nextSrc = `/api/projects/${encodeURIComponent(project.id)}/audio?audio=${encodeURIComponent(project.audio)}`;
      if (player.getAttribute('src') !== nextSrc) {
        player.setAttribute('src', nextSrc);
      }
    }
    renderTimingBadge(project);
    if (genBtn) genBtn.disabled = false;
    if (jobText && !state.activeJobId) jobText.textContent = '音源已就绪，点击「开始生谱」';

    renderResult(project);
  }

  function renderResult(project) {
    const card = document.getElementById('singleResultCard');
    const list = document.getElementById('singleVariantList');
    const stats = document.getElementById('singleStatsRow');
    const notesEl = document.getElementById('singleCreationNotes');
    const badgeEl = document.getElementById('singleAgentBadge');
    const asciiFold = document.getElementById('singleAsciiFold');
    const asciiEl = document.getElementById('singleAsciiPreview');
    const variants = Array.isArray(project?.variants) ? project.variants : [];
    if (!variants.length) {
      card?.classList.add('hidden');
      return;
    }
    card?.classList.remove('hidden');
    const activeIdx = project.active >= 0 && project.active < variants.length ? project.active : variants.length - 1;
    const active = variants[activeIdx];
    const agentMode = active.agent_mode || active.report?.agent?.mode || 'adaptive_fallback';
    if (badgeEl) {
      if (agentMode === 'llm_agent') {
        badgeEl.textContent = `LLM 导演 Agent · ${active.report?.agent?.model || '已启用'}`;
        badgeEl.className = 'pill pill-ok';
      } else {
        badgeEl.textContent = '本地自适应蓝图';
        badgeEl.className = 'pill pill-accent';
      }
    }
    const asciiText = active.ascii_preview || active.report?.ascii_preview || '';
    if (asciiFold && asciiEl) {
      if (asciiText) {
        asciiEl.textContent = asciiText;
        asciiFold.classList.remove('hidden');
      } else {
        asciiEl.textContent = '';
        asciiFold.classList.add('hidden');
      }
    }

    if (list) {
      list.innerHTML = '';
      variants.forEach((v, idx) => {
        const keys = v.settings?.keys || 7;
        const take = v.take_index ? ` Take ${v.take_index}` : '';
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'chip' + (idx === activeIdx ? ' active' : '');
        btn.textContent = `${keys}K${take}`;
        btn.addEventListener('click', async () => {
          try {
            const updated = await apiJson(`/api/projects/${encodeURIComponent(project.id)}/variant`, {
              method: 'POST',
              json: { index: idx, candidate_id: v.candidate_id },
            });
            renderProject(updated);
          } catch (err) {
            showToast(err.message, 'error');
          }
        });
        list.appendChild(btn);
      });
    }

    if (stats) {
      stats.innerHTML = '';
      const notes = Array.isArray(active.notes) ? active.notes : [];
      const holds = notes.filter((n) => n.end > n.start).length;
      const lnPct = notes.length ? Math.round((holds * 100) / notes.length) : 0;
      const measuredStars = active.report?.v32?.star_measurement?.stars ?? active.report?.v32?.difficulty;
      const chips = [
        `键数：${active.settings?.keys || 7}K`,
        `物量：${notes.length}`,
        `LN 占比：${lnPct}%`,
        `星数：${measuredStars !== undefined ? Number(measuredStars).toFixed(2) : '—'}`,
        `BPM：${Number(active.bpm || 0).toFixed(1)}`,
      ];
      for (const text of chips) {
        const box = document.createElement('div');
        box.className = 'stat-box';
        box.textContent = text;
        stats.appendChild(box);
      }
    }

    if (notesEl) {
      notesEl.innerHTML = '';
      const creationNotes = active.creation_notes || active.report?.v32?.creation_notes || [];
      if (!creationNotes.length) {
        const empty = document.createElement('div');
        empty.className = 'hint';
        empty.textContent = '本次生成暂无分段落创作笔记。';
        notesEl.appendChild(empty);
      } else {
        for (const item of creationNotes) {
          const row = document.createElement('div');
          row.className = 'note-item';
          const tsBtn = document.createElement('button');
          tsBtn.type = 'button';
          tsBtn.className = 'note-ts';
          tsBtn.textContent = formatTime(item.time_ms);
          tsBtn.addEventListener('click', () => {
            const player = document.getElementById('audioPlayer');
            if (!player) return;
            player.currentTime = Math.max(0, (Number(item.time_ms) || 0) / 1000);
            player.play().catch(() => {});
          });
          const body = document.createElement('div');
          const heading = document.createElement('strong');
          heading.textContent = item.title || item.section || '段落说明';
          const desc = document.createElement('div');
          desc.className = 'hint';
          desc.textContent = item.detail || '';
          body.append(heading, desc);
          row.append(tsBtn, body);
          notesEl.appendChild(row);
        }
      }
    }
  }

  async function importSingleFile(files) {
    const file = files[0];
    if (!file) return;
    const form = new FormData();
    form.append('files', file);
    try {
      const proj = await apiJson('/api/import', { method: 'POST', body: form });
      state.lastRunCandidateIds = [];
      renderProject(proj);
      await refreshStatus();
      const extra = proj.osz_timing ? `（已提取 .osz 红线 ${proj.osz_timing.bpm} BPM）` : '';
      showToast(`已导入：${proj.title}${extra}`, 'ok');
    } catch (err) {
      showToast(err.message, 'error');
    }
  }

  async function saveMetadataIfEdited() {
    if (!state.project) return;
    const title = (document.getElementById('metaTitleInput')?.value || '').trim();
    const artist = (document.getElementById('metaArtistInput')?.value || '').trim();
    if (!title && !artist) return;
    const payload = {};
    if (title) payload.TitleUnicode = title;
    if (artist) payload.ArtistUnicode = artist;
    await apiJson(`/api/projects/${encodeURIComponent(state.project.id)}/metadata`, {
      method: 'PUT',
      json: payload,
    });
  }

  async function runSingleGenerate(isReroll) {
    if (!state.project || state.activeJobId) return;
    const genBtn = document.getElementById('singleGenerateBtn');
    const cancelBtn = document.getElementById('singleCancelBtn');
    const progressWrap = document.getElementById('singleProgressWrap');
    const progressBar = document.getElementById('singleProgressBar');
    const jobText = document.getElementById('singleJobText');
    const keysets = Array.from(state.selectedKeys).sort((a, b) => a - b);
    if (!keysets.length) {
      showToast('请至少选择一个目标键数', 'error');
      return;
    }

    genBtn.disabled = true;
    cancelBtn.classList.remove('hidden');
    progressWrap.classList.remove('hidden');
    progressBar.style.width = '5%';

    try {
      await saveMetadataIfEdited();

      const diffRaw = document.getElementById('singleDifficulty')?.value;
      const stylePreset = document.getElementById('singleStylePreset')?.value || 'ai_auto';
      const drawCount = Number(document.getElementById('singleDrawCount')?.value || 1);
      const directorPrompt = (document.getElementById('singleDirectorPrompt')?.value || '').trim();
      const creator = (document.getElementById('metaCreatorInput')?.value || 'ManiaLab').trim() || 'ManiaLab';
      const payload = {
        keys: keysets[0],
        keysets,
        style_preset: stylePreset,
        draw_count: drawCount,
        director_prompt: directorPrompt,
        metadata: { creator },
      };
      if (diffRaw !== '' && diffRaw !== undefined && Number.isFinite(Number(diffRaw))) {
        payload.difficulty = Number(diffRaw);
      }
      if (isReroll) {
        payload.variation_seed = Math.floor(Math.random() * 1_000_000);
      }

      jobText.textContent = '正在启动三阶段编舞 Agent…';
      const genJob = await apiJson(`/api/projects/${encodeURIComponent(state.project.id)}/agent-generate`, {
        method: 'POST',
        json: payload,
      });
      state.activeJobId = genJob.id;
      const done = await pollJob(genJob.id, (snap) => {
        progressBar.style.width = `${Math.max(10, Math.min(100, snap.progress || 10))}%`;
        if (snap.message) jobText.textContent = snap.message;
      });
      if (done.status === 'cancelled') {
        jobText.textContent = '任务已取消';
        return;
      }
      if (done.status !== 'done') {
        throw new Error(done.error || '生谱失败');
      }
      state.lastRunCandidateIds = done.result?.candidate_ids
        || (done.result?.candidate_id ? [done.result.candidate_id] : []);
      const updated = await apiJson(`/api/projects/${encodeURIComponent(state.project.id)}`);
      state.activeJobId = null;
      renderProject(updated);
      await refreshStatus();
      const modeLabel = done.result?.agent_mode === 'llm_agent' ? 'LLM 导演 Agent' : '本地自适应蓝图';
      jobText.textContent = `已完成（${modeLabel}），生成 ${state.lastRunCandidateIds.length || 1} 份谱面`;
      showToast('生谱完成', 'ok');
    } catch (err) {
      jobText.textContent = `出错：${err.message}`;
      showToast(err.message, 'error');
    } finally {
      state.activeJobId = null;
      genBtn.disabled = !state.project;
      cancelBtn.classList.add('hidden');
    }
  }

  async function saveManualTiming() {
    if (!state.project) return;
    const bpm = Number(document.getElementById('singleBpmInput')?.value);
    const offset = Number(document.getElementById('singleOffsetInput')?.value);
    try {
      const updated = await apiJson(`/api/projects/${encodeURIComponent(state.project.id)}/timing`, {
        method: 'POST',
        json: { bpm, offset },
      });
      renderProject(updated);
      showToast('已保存手动 BPM / Offset', 'ok');
    } catch (err) {
      showToast(err.message, 'error');
    }
  }

  async function resetManualTiming() {
    if (!state.project) return;
    try {
      const updated = await apiJson(`/api/projects/${encodeURIComponent(state.project.id)}/timing`, {
        method: 'POST',
        json: { reset: true },
      });
      renderProject(updated);
      showToast('已恢复自动/红线拍线', 'ok');
    } catch (err) {
      showToast(err.message, 'error');
    }
  }

  function downloadSingleOsz() {
    if (!state.project || !state.project.variants?.length) return;
    const ids = state.lastRunCandidateIds.length
      ? state.lastRunCandidateIds
      : [state.project.variants[Math.max(0, state.project.active)]?.candidate_id].filter(Boolean);
    const query = ids.length > 1
      ? `candidate_ids=${encodeURIComponent(ids.join(','))}`
      : `candidate_id=${encodeURIComponent(ids[0])}`;
    triggerDownload(`/api/projects/${encodeURIComponent(state.project.id)}/export/osz?${query}`);
  }

  async function openSettings() {
    try {
      const data = await apiJson('/api/settings');
      state.providerPresets = data.provider_presets || {};
      state.clearApiKeyPending = false;
      document.getElementById('settingProvider').value = data.llm.provider_preset || 'deepseek';
      document.getElementById('settingBaseUrl').value = data.llm.base_url || '';
      document.getElementById('settingModel').value = data.llm.model || '';
      document.getElementById('settingApiKey').value = '';
      document.getElementById('settingApiKeyStatus').textContent = data.llm.api_key_configured
        ? `已保存密钥：${data.llm.api_key_masked}`
        : '未配置（将自动使用本地规则回退）';
      document.getElementById('settingStemEngine').value = data.stem_engine || 'bs_roformer_sw';
      document.getElementById('settingCacheInfo').textContent =
        `已缓存 ${data.cache?.songs || 0} 首 · ${formatBytes(data.cache?.bytes || 0)}`;
      document.getElementById('settingsBackdrop')?.classList.remove('hidden');
      document.getElementById('settingsDrawer')?.classList.remove('hidden');
    } catch (err) {
      showToast(err.message, 'error');
    }
  }

  function closeSettings() {
    document.getElementById('settingsBackdrop')?.classList.add('hidden');
    document.getElementById('settingsDrawer')?.classList.add('hidden');
  }

  async function saveSettings() {
    const llm = {
      provider_preset: document.getElementById('settingProvider').value,
      base_url: document.getElementById('settingBaseUrl').value.trim(),
      model: document.getElementById('settingModel').value.trim(),
    };
    const keyVal = document.getElementById('settingApiKey').value.trim();
    if (state.clearApiKeyPending) {
      llm.clear_api_key = true;
    } else if (keyVal) {
      llm.api_key = keyVal;
    }
    const stemEngine = document.getElementById('settingStemEngine').value;
    try {
      const updated = await apiJson('/api/settings', {
        method: 'PUT',
        json: { llm, stem_engine: stemEngine },
      });
      state.clearApiKeyPending = false;
      document.getElementById('settingApiKey').value = '';
      document.getElementById('settingApiKeyStatus').textContent = updated.llm.api_key_configured
        ? `已保存密钥：${updated.llm.api_key_masked}`
        : '未配置（将自动使用本地规则回退）';
      showToast('设置已保存', 'ok');
      await refreshStatus();
      closeSettings();
    } catch (err) {
      showToast(err.message, 'error');
    }
  }

  async function testLlmConnection() {
    const out = document.getElementById('settingLlmTestResult');
    const btn = document.getElementById('testLlmBtn');
    if (out) out.textContent = '正在测试连接…';
    if (btn) btn.disabled = true;
    try {
      const payload = {
        provider_preset: document.getElementById('settingProvider').value,
        base_url: document.getElementById('settingBaseUrl').value.trim(),
        model: document.getElementById('settingModel').value.trim(),
      };
      const keyVal = document.getElementById('settingApiKey').value.trim();
      if (keyVal) payload.api_key = keyVal;
      const res = await apiJson('/api/settings/test-llm', { method: 'POST', json: payload });
      if (out) out.textContent = `连接成功 · ${res.model} (${res.latency_ms} ms)`;
      showToast('LLM 连接测试成功', 'ok');
    } catch (err) {
      if (out) out.textContent = `测试失败：${err.message}`;
      showToast(`LLM 连接失败：${err.message}`, 'error');
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function clearCache() {
    try {
      const res = await apiJson('/api/settings/cache/clear', { method: 'POST', json: {} });
      document.getElementById('settingCacheInfo').textContent =
        `已缓存 0 首 · ${formatBytes(res.freed_bytes || 0)}`;
      showToast('缓存已清理', 'ok');
      await refreshStatus();
    } catch (err) {
      showToast(err.message, 'error');
    }
  }

  function init() {
    document.getElementById('tabBtnSingle')?.addEventListener('click', () => setActiveTab('single'));
    document.getElementById('tabBtnBatch')?.addEventListener('click', () => setActiveTab('batch'));

    document.getElementById('openSettingsBtn')?.addEventListener('click', openSettings);
    document.getElementById('closeSettingsBtn')?.addEventListener('click', closeSettings);
    document.getElementById('settingsBackdrop')?.addEventListener('click', closeSettings);
    document.getElementById('saveSettingsBtn')?.addEventListener('click', saveSettings);
    document.getElementById('testLlmBtn')?.addEventListener('click', testLlmConnection);
    document.getElementById('clearCacheBtn')?.addEventListener('click', clearCache);
    document.getElementById('clearApiKeyBtn')?.addEventListener('click', () => {
      state.clearApiKeyPending = true;
      document.getElementById('settingApiKey').value = '';
      document.getElementById('settingApiKeyStatus').textContent = '保存后将清除已保存密钥';
    });
    document.getElementById('settingProvider')?.addEventListener('change', (e) => {
      const preset = state.providerPresets[e.target.value];
      if (preset && e.target.value !== 'custom') {
        document.getElementById('settingBaseUrl').value = preset.base_url || '';
        document.getElementById('settingModel').value = preset.model || '';
      }
    });

    bindDropzone(
      document.querySelector('label[for="singleFileInput"]'),
      document.getElementById('singleFileInput'),
      importSingleFile,
    );

    document.getElementById('recentProjects')?.addEventListener('change', async (e) => {
      const pid = e.target.value;
      if (!pid) return;
      try {
        const proj = await apiJson(`/api/projects/${encodeURIComponent(pid)}`);
        state.lastRunCandidateIds = [];
        renderProject(proj);
      } catch (err) {
        showToast(err.message, 'error');
      }
    });

    document.querySelectorAll('#singleKeyChips .chip').forEach((chip) => {
      chip.addEventListener('click', () => {
        const k = Number(chip.getAttribute('data-key'));
        if (state.selectedKeys.has(k)) {
          if (state.selectedKeys.size === 1) return;
          state.selectedKeys.delete(k);
          chip.classList.remove('active');
        } else {
          state.selectedKeys.add(k);
          chip.classList.add('active');
        }
      });
    });

    document.getElementById('saveTimingBtn')?.addEventListener('click', saveManualTiming);
    document.getElementById('resetTimingBtn')?.addEventListener('click', resetManualTiming);
    document.getElementById('singleGenerateBtn')?.addEventListener('click', () => runSingleGenerate(false));
    document.getElementById('singleRerollBtn')?.addEventListener('click', () => runSingleGenerate(true));
    document.getElementById('singleDownloadOszBtn')?.addEventListener('click', downloadSingleOsz);
    document.getElementById('singleCancelBtn')?.addEventListener('click', async () => {
      if (!state.activeJobId) return;
      try {
        await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/cancel`, { method: 'POST', json: {} });
      } catch (err) {
        showToast(err.message, 'error');
      }
    });

    document.addEventListener('ml:refresh-status', refreshStatus);
    root.MLBatchUI?.init();
    refreshStatus();
  }

  document.addEventListener('DOMContentLoaded', init);
})(window);
