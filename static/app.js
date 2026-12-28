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

  const STORAGE_KEY_TAB = 'ml_active_tab';
  const STORAGE_KEY_PROJECT_ID = 'ml_active_project_id';

  function setActiveTab(tab) {
    const isSingle = tab !== 'batch';
    document.getElementById('tabBtnSingle')?.classList.toggle('active', isSingle);
    document.getElementById('tabBtnSingle')?.setAttribute('aria-selected', String(isSingle));
    document.getElementById('tabBtnBatch')?.classList.toggle('active', !isSingle);
    document.getElementById('tabBtnBatch')?.setAttribute('aria-selected', String(!isSingle));
    document.getElementById('tabSingle')?.classList.toggle('hidden', !isSingle);
    document.getElementById('tabBatch')?.classList.toggle('hidden', isSingle);
    try {
      sessionStorage.setItem(STORAGE_KEY_TAB, isSingle ? 'single' : 'batch');
    } catch (_err) {
      // Ignore storage errors.
    }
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
    if (project?.id) {
      try {
        sessionStorage.setItem(STORAGE_KEY_PROJECT_ID, project.id);
      } catch (_err) {
        // Ignore storage errors.
      }
      const recent = document.getElementById('recentProjects');
      if (recent) recent.value = project.id;
    }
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
    const provBar = document.getElementById('singleProvenanceBar');
    const candBar = document.getElementById('singleTimingCandidates');
    const secPanel = document.getElementById('singleSectionPanel');
    const secBars = document.getElementById('singleSectionBars');
    const dirPanel = document.getElementById('singleDirectorPanel');
    const dirReport = document.getElementById('singleDirectorReport');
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
    const rep = active.report || {};
    const prov = rep.provenance || {};
    const metrics = rep.metrics || {};
    const guard = rep.guardrails || {};
    const agentInfo = rep.agent || {};
    const agentMode = active.agent_mode || agentInfo.mode || 'adaptive_fallback';

    if (badgeEl) {
      if (agentMode === 'v32_pure') {
        badgeEl.textContent = `纯 V32 旗舰直出 · ${prov.v32_model || 'v32'}`;
        badgeEl.className = 'pill pill-ok';
      } else if (agentMode === 'llm_agent') {
        badgeEl.textContent = `V32 旗舰 + LLM 精修 · ${agentInfo.model || '已启用'}`;
        badgeEl.className = 'pill pill-ok';
      } else {
        badgeEl.textContent = agentInfo.fallback_reason ? 'LLM 异常已回退' : '本地自适应精修';
        badgeEl.className = agentInfo.fallback_reason ? 'pill pill-warn' : 'pill pill-accent';
      }
    }

    // 1. Provenance & health badges bar
    if (provBar) {
      provBar.innerHTML = '';
      const chips = [];
      const bpmVal = Number(prov.timing_bpm ?? active.bpm ?? 0);
      const offVal = Math.round(Number(prov.timing_offset ?? active.offset ?? 0));
      const conf = prov.timing_confidence;
      const confStr = typeof conf === 'number' ? ` · 置信度 ${Math.round(conf * 100)}%` : '';
      chips.push({
        label: `拍线：${bpmVal.toFixed(2)} BPM / ${offVal}ms (${prov.timing_source || active.timing_source || 'auto'}${confStr})`,
        cls: prov.timing_stable === false ? 'pill pill-warn' : 'pill pill-ok',
      });
      const stemName = prov.stem_engine || rep.v32?.stem_engine || 'unknown';
      const isNeuralStem = Boolean(prov.neural_stems ?? rep.v32?.neural_stems);
      chips.push({
        label: `分轨：${stemName}${isNeuralStem ? ' (神经)' : ' (频谱近似)'}`,
        cls: isNeuralStem ? 'pill pill-ok' : 'pill pill-warn',
      });
      const rhythmSrc = prov.rhythm_source || rep.v32?.rhythm_source || 'acoustic_onset_fallback';
      const isV32Rhythm = rhythmSrc.includes('v32');
      chips.push({
        label: isV32Rhythm
          ? `基座引擎：${prov.v32_model || 'V32'} (${prov.skeleton_note_count || 0} 物)`
          : '采音骨架：纯声学近似（未启用 V32）',
        cls: isV32Rhythm ? 'pill pill-ok' : 'pill pill-warn',
      });
      if (prov.cpop_conditioning?.label) {
        chips.push({
          label: `华语档位：${prov.cpop_conditioning.label}`,
          cls: 'pill pill-accent',
        });
      }
      if (rep.acoustic_audit?.fixes) {
        const fx = rep.acoustic_audit.fixes;
        const parts = [];
        if (fx.removed_dead_air > 0 || fx.trimmed_dead_air_tails > 0) {
          parts.push(`清静音尾音 ${fx.removed_dead_air || 0} / 收拖尾 ${fx.trimmed_dead_air_tails || 0}`);
        }
        if (fx.repaired_seams > 0) parts.push(`修切片缝 ${fx.repaired_seams}`);
        if (fx.filled_entries > 0) parts.push(`补句首字头 ${fx.filled_entries}`);
        if (parts.length) {
          chips.push({ label: `声学边界修补：${parts.join(' · ')}`, cls: 'pill pill-ok' });
        }
      }
      if (rep.surgical_report) {
        const sr = rep.surgical_report;
        const leakStr = sr.leaks_filled_count > 0 ? ` · 补漏音 ${sr.leaks_filled_count} 处` : '';
        const resculptStr = sr.phrase_resculpts_count > 0 ? ` · 重塑 ${sr.phrase_resculpts_count} 乐句` : '';
        chips.push({
          label: `手术刀精修：保留原谱 ${Math.round((sr.retained_ratio || 0) * 100)}% · 应用 ${sr.applied_count || 0} / 拦截 ${sr.rejected_count || 0}${resculptStr}${leakStr}`,
          cls: 'pill pill-accent',
        });
      }
      if (agentInfo.token_usage?.total_tokens) {
        chips.push({
          label: `Token：${agentInfo.token_usage.total_tokens} (${agentInfo.token_usage.requests || 0} 次请求)`,
          cls: 'pill pill-muted',
        });
      }
      if (rep.compile_ms !== undefined) {
        chips.push({ label: `编译：${rep.compile_ms} ms`, cls: 'pill pill-muted' });
      }
      for (const c of chips) {
        const span = document.createElement('span');
        span.className = c.cls;
        span.textContent = c.label;
        provBar.appendChild(span);
      }
      provBar.classList.remove('hidden');
    }

    // 2. Low-confidence timing octave/half-speed one-click candidates
    if (candBar) {
      candBar.innerHTML = '';
      const cands = Array.isArray(prov.timing_candidates) ? prov.timing_candidates : [];
      if (prov.timing_stable === false && cands.length > 0) {
        const tip = document.createElement('span');
        tip.className = 'hint warn-text';
        tip.textContent = '拍线置信度偏低，可一键切换候选 BPM / Offset 并保存：';
        candBar.appendChild(tip);
        for (const c of cands.slice(0, 4)) {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'btn btn-ghost btn-xs';
          btn.textContent = `${Number(c.bpm).toFixed(2)} BPM (${Math.round(Number(c.offset))}ms)`;
          btn.addEventListener('click', async () => {
            try {
              const updated = await apiJson(`/api/projects/${encodeURIComponent(project.id)}/timing`, {
                method: 'POST',
                json: { bpm: Number(c.bpm), offset: Number(c.offset) },
              });
              renderProject(updated);
              showToast(`已切换拍线为 ${Number(c.bpm).toFixed(2)} BPM，点击「换个思路再抽一版」重新对齐`, 'ok');
            } catch (err) {
              showToast(err.message, 'error');
            }
          });
          candBar.appendChild(btn);
        }
        candBar.classList.remove('hidden');
      } else {
        candBar.classList.add('hidden');
      }
    }

    // 3. Detailed KPI metric cards grid
    if (stats) {
      stats.innerHTML = '';
      const notes = Array.isArray(active.notes) ? active.notes : [];
      const holds = notes.filter((n) => n.end > n.start).length;
      const lnPct = notes.length ? ((holds * 100) / notes.length).toFixed(1) : '0.0';
      const stars = metrics.stars ?? rep.v32?.star_measurement?.stars ?? rep.v32?.difficulty;
      const maxShare = metrics.max_lane_share !== undefined ? `${(metrics.max_lane_share * 100).toFixed(1)}%` : '—';
      const lrText = (metrics.left_hand_ratio !== undefined)
        ? `${Math.round(metrics.left_hand_ratio * 100)}/${Math.round((metrics.center_ratio || 0) * 100)}/${Math.round(metrics.right_hand_ratio * 100)}`
        : '—';
      const kpis = [
        { k: '目标键数', v: `${active.settings?.keys || 7}K` },
        { k: '星数 (rosu-pp)', v: stars !== undefined ? `${Number(stars).toFixed(2)}★` : '—' },
        { k: '总物量 / LN 占比', v: `${notes.length} · ${lnPct}%` },
        { k: '平均 / 峰值 NPS', v: metrics.avg_nps !== undefined ? `${metrics.avg_nps} / ${metrics.peak_nps}` : '—' },
        { k: '左 / 中 / 右占比', v: lrText },
        { k: '最大同押 / 同时长条', v: `${metrics.max_chord_size ?? '—'} / ${metrics.max_simultaneous_holds ?? '—'}` },
        { k: '短纵连 (自适应)', v: String(metrics.short_jack_count ?? '—'), warn: (metrics.short_jack_count || 0) > 12 },
        { k: '最高单轨占比', v: maxShare, warn: (metrics.max_lane_share || 0) > 0.28 },
        { k: '最长同轨连打', v: String(metrics.max_consecutive_same_lane ?? '—'), warn: (metrics.max_consecutive_same_lane || 0) >= 3 },
        { k: '打散纵连 / 裁重叠', v: `${guard.broken_unintended_jacks ?? 0} / ${guard.trimmed_overlaps ?? 0}` },
      ];
      for (const item of kpis) {
        const box = document.createElement('div');
        box.className = 'stat-card' + (item.warn ? ' stat-warn' : '');
        const label = document.createElement('span');
        label.className = 'stat-k';
        label.textContent = item.k;
        const val = document.createElement('strong');
        val.className = 'stat-v';
        val.textContent = item.v;
        box.append(label, val);
        stats.appendChild(box);
      }
    }

    // 4. Clickable section NPS bar chart
    const secNps = Array.isArray(metrics.section_nps) ? metrics.section_nps : [];
    const secBp = Array.isArray(rep.section_blueprint) ? rep.section_blueprint : [];
    if (secPanel && secBars && secNps.length) {
      secBars.innerHTML = '';
      const maxNps = Math.max(1, ...secNps.map((s) => Number(s.nps) || 0));
      const bpmNum = Math.max(10, Number(active.bpm || 120));
      const offNum = Number(active.offset || 0);
      const barMs = (60000 / bpmNum) * Number(active.meter || 4);
      secNps.forEach((s, i) => {
        const bp = secBp.find((b) => b.section_id === s.section_id) || secBp[i] || {};
        const startMs = Math.max(0, offNum + Number(bp.start_bar || 0) * barMs);
        const pct = Math.max(6, Math.round(((Number(s.nps) || 0) / maxNps) * 100));
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'sec-bar-row';
        const lbl = document.createElement('span');
        lbl.className = 'sec-bar-lbl';
        lbl.textContent = `${s.section_id} ${s.role || ''}`;
        const track = document.createElement('span');
        track.className = 'sec-bar-track';
        const fill = document.createElement('span');
        fill.className = `sec-bar-fill role-${s.role || 'verse'}`;
        fill.style.width = `${pct}%`;
        track.appendChild(fill);
        const meta = document.createElement('span');
        meta.className = 'sec-bar-meta';
        meta.textContent = `${Number(s.nps).toFixed(1)} NPS · ${bp.motion || ''}`;
        btn.append(lbl, track, meta);
        btn.addEventListener('click', () => {
          const player = document.getElementById('audioPlayer');
          if (!player) return;
          player.currentTime = startMs / 1000;
          player.play().catch(() => {});
        });
        secBars.appendChild(btn);
      });
      secPanel.classList.remove('hidden');
    } else if (secPanel) {
      secPanel.classList.add('hidden');
    }

    // 5. Stage 1 / 2 / 3 LLM Director Report
    const concept = rep.director_concept || {};
    const rounds = Array.isArray(agentInfo.critic_rounds) ? agentInfo.critic_rounds : [];
    if (dirPanel && dirReport && (concept.title || concept.overall_direction || secBp.length || rounds.length)) {
      dirReport.innerHTML = '';
      if (concept.title || concept.overall_direction) {
        const block = document.createElement('div');
        block.className = 'dir-block';
        const h = document.createElement('strong');
        h.textContent = `Stage 1 立意：${concept.title || ''}`;
        const p = document.createElement('p');
        p.className = 'hint';
        p.textContent = concept.overall_direction || '';
        block.append(h, p);
        if (Array.isArray(concept.creative_highlights) && concept.creative_highlights.length) {
          const ul = document.createElement('ul');
          ul.className = 'dir-list';
          for (const hi of concept.creative_highlights) {
            const li = document.createElement('li');
            li.textContent = hi;
            ul.appendChild(li);
          }
          block.appendChild(ul);
        }
        dirReport.appendChild(block);
      }
      if (rounds.length) {
        const block = document.createElement('div');
        block.className = 'dir-block';
        const h = document.createElement('strong');
        h.textContent = `Stage 3 审谱记录（${rounds.length} 轮）`;
        block.appendChild(h);
        for (const r of rounds) {
          const row = document.createElement('div');
          row.className = 'critic-row';
          row.textContent = `第 ${r.round} 轮 · ${r.approved ? '通过' : '修订'} · ${r.verdict || ''}（${Number(r.stars_before || 0).toFixed(2)}★ → ${Number(r.stars_after || 0).toFixed(2)}★，补丁 ${r.patches_applied || 0}）`;
          block.appendChild(row);
        }
        dirReport.appendChild(block);
      }
      if (secBp.length) {
        const det = document.createElement('details');
        det.className = 'fold-inner';
        const sum = document.createElement('summary');
        sum.textContent = `Stage 2 分段编舞参数表（${secBp.length} 段）`;
        det.appendChild(sum);
        const wrap = document.createElement('div');
        wrap.className = 'table-wrap';
        const tbl = document.createElement('table');
        tbl.className = 'mini-table';
        const thead = document.createElement('thead');
        thead.innerHTML = '<tr><th>段</th><th>小节</th><th>主奏声部</th><th>拓扑</th><th>尾端</th><th>密度</th></tr>';
        tbl.appendChild(thead);
        const tb = document.createElement('tbody');
        for (const s of secBp) {
          const tr = document.createElement('tr');
          const cells = [
            `${s.section_id} (${s.role})`,
            `${s.start_bar}–${s.end_bar}`,
            (s.primary_actors || []).join(', '),
            `${Array.isArray(s.lane_subset) ? s.lane_subset.join('/') : s.lane_subset} · ${s.motion}`,
            `${s.tail_mode} (${Math.round((s.ln_ratio_target || 0) * 100)}%)`,
            String(s.density_scale),
          ];
          for (const c of cells) {
            const td = document.createElement('td');
            td.textContent = c;
            tr.appendChild(td);
          }
          tb.appendChild(tr);
        }
        tbl.appendChild(tb);
        wrap.appendChild(tbl);
        det.appendChild(wrap);
        dirReport.appendChild(det);
      }
      dirPanel.classList.remove('hidden');
    } else if (dirPanel) {
      dirPanel.classList.add('hidden');
    }

    const asciiText = active.ascii_preview || rep.ascii_preview || '';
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
      // Already rendered as rich stat-card grid above.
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
      const generationMode = document.getElementById('singleGenerationMode')?.value || 'v32_agent';
      const stylePreset = document.getElementById('singleStylePreset')?.value || 'ai_auto';
      const drawCount = Number(document.getElementById('singleDrawCount')?.value || 1);
      const directorPrompt = (document.getElementById('singleDirectorPrompt')?.value || '').trim();
      const creator = (document.getElementById('metaCreatorInput')?.value || 'ManiaLab').trim() || 'ManiaLab';
      const payload = {
        keys: keysets[0],
        keysets,
        generation_mode: generationMode,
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
      cancelBtn.disabled = false;
      cancelBtn.textContent = '取消生成';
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
      const songsIn = document.getElementById('settingSongsDir');
      if (songsIn) songsIn.value = data.osu_songs_dir || '';
      const atlasEl = document.getElementById('settingAtlasInfo');
      if (atlasEl) {
        const ra = data.ranked_atlas || {};
        atlasEl.textContent = ra.exists
          ? `已索引 ${ra.maps_indexed || 0} 张 / ${ra.excerpt_count || 0} 段 4 小节范例`
          : '尚未建立参考图谱';
      }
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
    const osuSongsDir = (document.getElementById('settingSongsDir')?.value || '').trim();
    try {
      const updated = await apiJson('/api/settings', {
        method: 'PUT',
        json: { llm, stem_engine: stemEngine, osu_songs_dir: osuSongsDir },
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

  async function buildRankedAtlas() {
    const btn = document.getElementById('buildAtlasBtn');
    const info = document.getElementById('settingAtlasInfo');
    if (btn) btn.disabled = true;
    if (info) info.textContent = '正在只读扫描并建立参考图谱…';
    try {
      const songsDir = (document.getElementById('settingSongsDir')?.value || '').trim();
      const res = await apiJson('/api/settings/ranked-atlas/build', {
        method: 'POST',
        json: songsDir ? { songs_dir: songsDir } : {},
      });
      const ra = res.ranked_atlas || {};
      if (info) info.textContent = `已索引 ${ra.maps_indexed || 0} 张 / ${ra.excerpt_count || 0} 段 4 小节范例`;
      showToast('本地 Ranked 参考图谱已更新', 'ok');
    } catch (err) {
      if (info) info.textContent = `构建失败：${err.message}`;
      showToast(`参考图谱构建失败：${err.message}`, 'error');
    } finally {
      if (btn) btn.disabled = false;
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
    document.getElementById('buildAtlasBtn')?.addEventListener('click', buildRankedAtlas);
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

    document.getElementById('bpmDoubleBtn')?.addEventListener('click', () => {
      const bpmIn = document.getElementById('singleBpmInput');
      const cur = Number(bpmIn?.value);
      if (!bpmIn || !Number.isFinite(cur) || cur <= 0) return;
      bpmIn.value = String(Math.min(1000, Math.round(cur * 2 * 100) / 100));
      showToast(`已倍频至 ${bpmIn.value} BPM，点击「保存拍线」生效`, 'info');
    });
    document.getElementById('bpmHalfBtn')?.addEventListener('click', () => {
      const bpmIn = document.getElementById('singleBpmInput');
      const cur = Number(bpmIn?.value);
      if (!bpmIn || !Number.isFinite(cur) || cur <= 0) return;
      bpmIn.value = String(Math.max(10, Math.round((cur / 2) * 100) / 100));
      showToast(`已折半至 ${bpmIn.value} BPM，点击「保存拍线」生效`, 'info');
    });
    document.getElementById('saveTimingBtn')?.addEventListener('click', saveManualTiming);
    document.getElementById('resetTimingBtn')?.addEventListener('click', resetManualTiming);
    document.getElementById('singleGenerateBtn')?.addEventListener('click', () => runSingleGenerate(false));
    document.getElementById('singleRerollBtn')?.addEventListener('click', () => runSingleGenerate(true));
    document.getElementById('singleDownloadOszBtn')?.addEventListener('click', downloadSingleOsz);
    document.getElementById('singleCancelBtn')?.addEventListener('click', async () => {
      if (!state.activeJobId) return;
      const btn = document.getElementById('singleCancelBtn');
      if (btn) {
        btn.disabled = true;
        btn.textContent = '正在取消…';
      }
      try {
        await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/cancel`, { method: 'POST', json: {} });
        showToast('正在取消当前生成…', 'info');
      } catch (err) {
        if (btn) {
          btn.disabled = false;
          btn.textContent = '取消生成';
        }
        showToast(err.message, 'error');
      }
    });

    document.addEventListener('ml:refresh-status', refreshStatus);
    root.MLApp = {
      openProject: async (pid) => {
        try {
          const proj = await apiJson(`/api/projects/${encodeURIComponent(pid)}`);
          state.lastRunCandidateIds = [];
          renderProject(proj);
          setActiveTab('single');
          window.scrollTo({ top: 0, behavior: 'smooth' });
        } catch (err) {
          showToast(err.message, 'error');
        }
      },
    };
    root.MLBatchUI?.init();
    refreshStatus();

    let savedTab = 'single';
    let savedProjectId = '';
    try {
      savedTab = sessionStorage.getItem(STORAGE_KEY_TAB) || 'single';
      savedProjectId = sessionStorage.getItem(STORAGE_KEY_PROJECT_ID) || '';
    } catch (_err) {
      savedTab = 'single';
      savedProjectId = '';
    }
    if (savedTab === 'batch') {
      setActiveTab('batch');
    }
    if (savedProjectId) {
      apiJson(`/api/projects/${encodeURIComponent(savedProjectId)}`)
        .then((proj) => {
          if (!state.project) renderProject(proj);
        })
        .catch(() => {
          try {
            sessionStorage.removeItem(STORAGE_KEY_PROJECT_ID);
          } catch (_err) {
            // Ignore storage errors.
          }
        });
    }
  }

  document.addEventListener('DOMContentLoaded', init);
})(window);
