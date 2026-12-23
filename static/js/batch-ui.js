'use strict';
/* Persistent 20-song batch analysis, V32 generation, and resume UI. */

async function refreshBatchFastTimingProjects(snapshot){
  const next=new Set();
  const items=(snapshot?.items||[]).filter(item=>item.status==='done'&&batchProjectId(item));
  await Promise.all(items.map(async item=>{
    const projectId=batchProjectId(item),result=item.result||{};
    if(result.fast_timing_only===true||item.fast_timing_only===true){next.add(projectId);return;}
    if(result.fast_timing_only===false||item.fast_timing_only===false)return;
    const project=await api(`/api/projects/${encodeURIComponent(projectId)}`).catch(()=>null);
    if(project?.analysis?.fast_timing_only===true)next.add(projectId);
  }));
  batchFastTimingProjectIds=next;
  updateBatchControls();
}

function updateBatchAvailability(){
  const input=$('batchFiles'),button=$('batchAnalyze'),summary=$('batchFileSummary');
  if(!input||!button||!summary)return;
  const files=[...input.files],count=files.length;
  const totalBytes=files.reduce((sum,file)=>sum+file.size,0),maxBytes=20*512*1024*1024;
  button.disabled=busy||count<2||count>20||totalBytes>maxBytes;
  if(count===0)summary.textContent='尚未选择歌曲。';
  else if(count===1)summary.textContent='已选择 1 首；批量分析至少需要 2 首。';
  else if(count>20)summary.textContent='已选择 '+count+' 首；最多处理 20 首，请减少选择。';
  else if(totalBytes>maxBytes)summary.textContent='总文件大小超过 10 GiB，请减少选择。';
  else summary.textContent='已选择 '+count+' 首 · '+(totalBytes/1024/1024).toFixed(1)+' MB · 最多同时分析 2 首。';
  updateWorkflowGuide();
}

function batchReadyItems(){
  return (batchAnalysisSnapshot?.items||[]).filter(item=>item.status==='done'&&(item.project||item.project_id));
}

function batchCandidateId(item){return item?.result?.candidate_id||item?.result?.candidate_ids?.[0]||item?.candidate_id||item?.candidate_ids?.[0]||'';}

function batchCandidateIds(item){
  if(Array.isArray(item?.candidate_ids))return item.candidate_ids.filter(value=>typeof value==='string');
  if(Array.isArray(item?.result?.candidate_ids))return item.result.candidate_ids.filter(value=>typeof value==='string');
  const id=batchCandidateId(item);return id?[id]:[];
}

function batchProjectId(item){return item?.project||item?.project_id;}

function batchGenerationRows(items){
  const rows=Array.isArray(items)?items:[];
  return batchGenerationAttemptIds.size
    ?rows.filter(item=>batchGenerationAttemptIds.has(batchProjectId(item)))
    :rows;
}

function mergeBatchGenerationStatus(snapshot){
  const generated=new Map((snapshot.items||[]).map(item=>[batchProjectId(item),item]));
  const items=(batchAnalysisSnapshot?.items||[]).map(analysisItem=>{
    const project=batchProjectId(analysisItem);
    return generated.get(project)||analysisItem;
  });
  return {...snapshot,generation_total:snapshot.generation_total||(snapshot.items||[]).length,
    generation_failed:(snapshot.items||[]).filter(item=>item.status==='error').length,items};
}

function updateBatchKeyLayout(){
  const selected=syncKeysetTargets('batchKeyset',10);
  const keys=selected[0];
  const requested=$('batchKeyLayout').value;
  options($('batchKeyLayout'),KEY_LAYOUT_CHOICES[keys]||[]);
  const choices=KEY_LAYOUT_CHOICES[keys]||[];
  $('batchKeyLayout').value=choices.some(([value])=>value===requested)?requested:
    DEFAULT_KEY_LAYOUT[keys]||choices[0]?.[0]||'';
}

function updateBatchControls(){
  const controls=$('batchGenerateControls');if(!controls)return;
  if(!batchDivisionTouched)$('batchDivision').value=isV32Engine($('batchEngine').value)?'12':'4';
  const ready=batchReadyItems();
  const generationItems=batchPhase==='generation'?batchSnapshot?.items||[]:[];
  const generated=generationItems.filter(item=>item.status==='done'&&batchProjectId(item)&&batchCandidateIds(item).length);
  controls.classList.toggle('hidden',!ready.length&&!generated.length);
  const fastOnlyReady=ready.some(item=>batchFastTimingProjectIds.has(batchProjectId(item)));
  const engine=$('batchEngine').value;
  const v32Selected=isV32Engine(engine);
  const sculpturalSelected=engine==='sculptural';
  const needsCompleteAnalysis=!v32Selected&&fastOnlyReady;
  $('batchGenerate').disabled=busy||!ready.length||batchResultsOnly||!!batchLoraIssue()||needsCompleteAnalysis;
  $('batchCompleteAnalysis').classList.toggle('hidden',!needsCompleteAnalysis||batchResultsOnly);
  $('batchCompleteAnalysis').disabled=busy||!needsCompleteAnalysis||batchResultsOnly;
  $('batchSculpturalControls').classList.toggle('hidden',!sculpturalSelected);
  $('batchAdvancedV32').classList.toggle('hidden',!v32Selected);
  $('batchGenerate').textContent=sculpturalSelected?'按构型风格生成全部':'统一预设并生成全部';
  $('batchPresetField').classList.toggle('hidden',sculpturalSelected);
  $('batchPresetSummary').classList.toggle('hidden',sculpturalSelected);
  $('batchHoldRatioField').classList.toggle('hidden',sculpturalSelected);
  setDifficultyRange($('batchDifficulty'),sculpturalSelected);
  const batchComposerHints={
    release_composer:'此模式会向 V32 强调 LN 放手与协同编排。',
    sculptural_legato:'保留 V32 听音与打击时间，丢弃原轨道并按 LN 比例滑块拉长/重塑连绵放手长条。',
    tourney_release:'赛图放手协调（v7）：忠实 V32 采音与句间断条，以 3.5–6b 长轨锁指搭配 0.5–1b 短条齐放门，仅在有空槽节拍补纯长条（不塞假米），双手均衡 6–10K 原生重排（7K 约 2.8–3.6★）。',
    sculptural_peak:'保留 V32 听音与打击时间，丢弃原轨道并按 LN 比例与高难对称构型重排整曲。',
  };
  $('batchComposerHint').textContent=batchComposerHints[$('batchPatternComposerMode').value]||'V32 保留原生排键，并按音乐段落调整难度与编排。';
  $('batchComposerHint').classList.toggle('hidden',!v32Selected);
  const downloadDisabled=!generated.length;
  const items=generated.map(item=>`${item.project||item.project_id}:${batchCandidateIds(item).join('+')}`).join(',');
  for(const [id,endpoint] of [['batchDownloadPack','export-pack'],['batchDownloadAll','export-osz']]){
    const link=$(id);
    link.classList.toggle('hidden',!generated.length);
    link.classList.toggle('disabled',downloadDisabled);
    link.setAttribute('aria-disabled',String(downloadDisabled));
    if(downloadDisabled){link.removeAttribute('href');link.removeAttribute('download');link.tabIndex=-1;}
    else{
      link.href=`/api/batch/${endpoint}?${new URLSearchParams({items})}`;
      link.removeAttribute('download');link.removeAttribute('tabindex');
    }
  }
  const generating=['running','queued'].includes(batchSnapshot?.status)&&batchPhase==='generation';
  $('batchDownloadPack').textContent=generating
    ?`下载已完成合集（${generated.length} 首 .osz）`:'下载合集包（单个 .osz）';
  $('batchDownloadAll').textContent=generating
    ?`下载已完成独立谱包（${generated.length} 首 ZIP）`:'下载独立谱包（ZIP）';
  const usesReferenceTiming=!v32Selected||$('batchTimingSource').value==='local_timing';
  setV32OnlyOptionVisibility('batchTimingConfirmed',usesReferenceTiming);
  $('batchTimingConfirmText').textContent='允许每首歌按当前 BPM / Offset 继续，即使自动 Timing 不稳定';
  const timingHint=$('batchTimingConfirmHint');
  timingHint.classList.remove('hidden');
  timingHint.textContent=usesReferenceTiming
    ?sculpturalSelected?'全曲构型按每首歌自己的本地 BPM / Offset 生成；自动 Timing 不稳定时可勾选上方选项继续。'
      :v32Selected?'V32 使用快速测拍结果；若自动 Timing 不稳定，请校准，或勾选上方确认后生成。'
        :'每首歌使用自己的 BPM / Offset；自动 Timing 不稳定时可勾选上方选项继续。'
    :$('batchTimingSource').value==='v32_super'
      ?'使用 V32 超级测拍；生成后仍可在单曲项目中编辑 BPM / Offset 或粘贴参考 Timing。'
      :'使用 V32 本地 Timing；若稳定性提示出现，请校准 BPM / Offset，或勾选上方确认后生成。';
  $('batchMetadataEnrich').disabled=busy;
  $('batchStrategy').closest('.field').classList.toggle('hidden',!v32Selected);
  $('batchCfgScale').closest('.field').classList.toggle('hidden',!v32Selected);
  updatePresetSummary('batch');
  const batchLora=$('batchLoraPath').value.trim()||$('batchLora').value;
  const batchLoraInfo=localLoras.find(item=>item.path===batchLora);
  const loraIssue=batchLoraIssue();
  const showBatchLoraDescriptorOverride=v32Selected&&!!batchLora&&!loraIssue;
  $('batchForceLoraDescriptors').closest('label')?.classList.toggle('hidden',!showBatchLoraDescriptorOverride);
  $('batchLoraDescriptorHint').classList.toggle('hidden',!showBatchLoraDescriptorOverride);
  $('batchLoraStatus').classList.toggle('error',!!loraIssue);
  $('batchLoraStatus').textContent=loraIssue?.message||(batchLora&&v32Selected
    ?`本次将挂载：${batchLoraInfo?.label||batchLora}`
    :v32Selected?'本次未使用 LoRA（base 模型）':'当前生成方式不使用 V32 LoRA。');
  $('verifyBatchLora').disabled=busy||!$('batchLoraPath').value.trim()||!v32Selected||pendingLoraChecks.has($('batchLoraPath').value.trim());
  const batchMode=batchWorkflowSelected();
  $('batchTraditionalSettings')?.classList.toggle('hidden',true);
  if($('batchDensityOut')&&$('batchDensity'))$('batchDensityOut').textContent=$('batchDensity').value;
  renderMapperStyleCard('batch');
  updateWorkflowGuide();
}

async function batchUnstableTimingTitles(items){
  const projects=await Promise.all(items.map(item=>api('/api/projects/'+encodeURIComponent(item.project||item.project_id))));
  return projects.filter(project=>!project.analysis?.tempo?.stable).map(project=>{
    const tempo=project.analysis?.tempo||{};
    const details=[];
    if(typeof tempo.bpm==='number'&&Number.isFinite(tempo.bpm))details.push(`${tempo.bpm.toFixed(2)} BPM`);
    if(typeof tempo.reliability==='string'&&tempo.reliability.trim())
      details.push(tempo.reliability.trim().slice(0,100));
    else if(Array.isArray(tempo.sparse_windows)&&tempo.sparse_windows.length)
      details.push(`${tempo.sparse_windows.length} 段起音稀疏`);
    else if(tempo.tempo_ambiguity)details.push('半速 / 倍速候选未能消歧');
    else details.push('拍点证据未通过稳定性门槛');
    return `${project.title||project.id}（${details.join('，')}）`;
  });
}

async function refreshBatchHistory(){
  const root=$('batchHistory');if(!root)return;
  try{
    const {items=[]}=await api('/api/batch/jobs?limit=12');
    root.replaceChildren();
    if(!items.length){const empty=document.createElement('p');empty.className='muted compact';empty.textContent='暂无批量任务记录。';root.append(empty);return;}
    const title=document.createElement('p');title.className='batch-subheading';title.textContent='本机批次记录';root.append(title);
    for(const item of items){
      const row=document.createElement('div');row.className='batch-history-item';
      const copy=document.createElement('div');copy.className='batch-item-copy';
      const name=document.createElement('strong');name.textContent=`${item.resume_kind==='analysis'?'批量分析':'批量生成'} · ${(item.items||[]).length} 首`;
      const status=document.createElement('small');status.textContent=`${item.status==='interrupted'?'已中断':item.status==='done'?'已完成':item.status==='error'?'有失败':item.status==='running'?'运行中':'已取消'} · ${new Date((item.created_at||0)*1000).toLocaleString()}`;
      copy.append(name,status);row.append(copy);
      if(item.reconnect_available){
        const watch=document.createElement('button');watch.type='button';watch.dataset.watchBatch=item.id;watch.textContent='恢复进度';row.append(watch);
      }
      if(item.resume_available){
        const resume=document.createElement('button');resume.type='button';resume.dataset.resumeBatch=item.id;resume.textContent='续跑未完成';row.append(resume);
      }
      if(item.view_results_available&&item.resume_kind!=='analysis'){
        const results=document.createElement('button');results.type='button';
        results.dataset.showBatchResults=item.id;results.textContent='恢复下载列表';row.append(results);
      }
      root.append(row);
    }
    const active=items.find(item=>item.reconnect_available);
    if(active&&!busy&&!reconnectingBatch)await reconnectPersistentBatch(active.id);
  }catch(error){
    root.replaceChildren();
    const note=document.createElement('p');note.className='muted compact';note.textContent='批次记录暂不可用。';root.append(note);
  }
}

async function reconnectPersistentBatch(jobIdToWatch){
  if(busy||reconnectingBatch)return;
  batchResultsOnly=false;
  reconnectingBatch=true;
  const initial=await api(`/api/batch/jobs/${encodeURIComponent(jobIdToWatch)}`).catch(()=>null);
  if(!initial){reconnectingBatch=false;return;}
  const analysis=initial.resume_kind==='analysis';
  batchPhase=analysis?'analysis':'generation';
  if(analysis){
    batchFastTimingProjectIds=new Set();
    batchImported=(initial.items||[]).map(item=>({id:item.project,title:item.title}));
    batchAnalysisSnapshot=null;
  }else{
    restoreBatchSettingsFromSnapshot(initial);
    batchAnalysisSnapshot={items:(initial.items||[]).map(item=>({
      ...item,
      status:item.status==='done'?'done':item.status==='error'?'error':'interrupted',
      ...(batchCandidateId(item)?{result:item.result||{candidate_id:batchCandidateId(item)}}:{}),
    }))};
  }
  readyBatchProjectIds=new Set((initial.items||[]).map(item=>item.project||item.project_id));
  batchGenerationAttemptIds=new Set(
    analysis?[]:(initial.items||[]).map(batchProjectId).filter(Boolean),
  );
  batchAttemptJobId=analysis?null:jobIdToWatch;
  setBusy(true);batchJobId=jobIdToWatch;jobId=jobIdToWatch;
  try{
    let current=initial;
    renderBatchStatus(analysis?current:mergeBatchGenerationStatus(current));
    while(!['done','error','cancelled','interrupted'].includes(current.status)){
      await new Promise(resolve=>setTimeout(resolve,650));
      current=await api(`/api/jobs/${encodeURIComponent(jobIdToWatch)}`);
      $('progress').value=current.progress||0;
      $('jobText').textContent=current.message||'正在恢复批量任务…';
      renderBatchStatus(analysis?current:mergeBatchGenerationStatus(current));
    }
    if(analysis){
      batchAnalysisSnapshot=current;batchPhase='analysis';
      await refreshBatchFastTimingProjects(batchAnalysisSnapshot);
    }
    msg(`已恢复${analysis?'分析':'生成'}进度：${(current.items||[]).filter(item=>item.status==='done').length}/${current.items?.length||0} 首完成。`);
  }catch(error){
    msg(`无法恢复批次进度：${error.message}`,true);
  }finally{
    batchJobId=null;jobId=null;setBusy(false);reconnectingBatch=false;
    await refreshBatchHistory();
  }
}

async function resumePersistentBatch(jobIdToResume){
  if(busy)return;
  batchResultsOnly=false;
  const previous=await api(`/api/batch/jobs/${encodeURIComponent(jobIdToResume)}`);
  if(!previous.resume_available)throw Error('此批次没有未完成歌曲可续跑。');
  const analysis=previous.resume_kind==='analysis';
  const completedBefore=(previous.items||[]).filter(item=>item.status==='done');
  batchPhase=analysis?'analysis':'generation';
  if(analysis){
    batchImported=(previous.items||[]).map(item=>({id:item.project||item.project_id,title:item.title}));
    batchFastTimingProjectIds=new Set();
  }
  batchAnalysisSnapshot=analysis?null:{items:(previous.items||[]).map(item=>({
    ...item,
    status:item.status==='done'?'done':item.status==='error'?'error':'interrupted',
    ...(batchCandidateId(item)?{result:item.result||{candidate_id:batchCandidateId(item)}}:{}),
  }))};
  readyBatchProjectIds=new Set((previous.items||[]).map(item=>item.project||item.project_id));
  batchGenerationAttemptIds=new Set(
    analysis?[]:(previous.items||[])
      .filter(item=>item.status!=='done')
      .map(batchProjectId)
      .filter(Boolean),
  );
  batchAttemptJobId=null;
  batchSnapshot=previous;batchCancelRequested=false;batchGenerationSubmitting=true;
  setBusy(true);$('jobText').textContent='正在恢复批量任务…';$('progress').value=0;
  try{
    const queued=await api(`/api/batch/jobs/${encodeURIComponent(jobIdToResume)}/resume`,{});
    batchJobId=queued.id;jobId=queued.id;
    if(!analysis){
      batchGenerationAttemptIds=new Set((queued.items||[]).map(batchProjectId).filter(Boolean));
      batchAttemptJobId=queued.id;
      return await monitorBatchGeneration(queued,queued.items.length);
    }
    let current=queued;
    while(!['done','error','cancelled'].includes(current.status)){
      await new Promise(resolve=>setTimeout(resolve,650));
      current=await api('/api/jobs/'+encodeURIComponent(queued.id));
      $('progress').value=current.progress||0;
      $('jobText').textContent=current.message||'正在续跑批量分析…';
      renderBatchStatus(current);
    }
    const merged=new Map((current.items||[]).map(item=>[item.project||item.project_id,item]));
    for(const item of completedBefore)merged.set(item.project||item.project_id,item);
    batchAnalysisSnapshot={...current,items:[...merged.values()]};batchPhase='analysis';
    renderBatchStatus(batchAnalysisSnapshot);
    await refreshBatchFastTimingProjects(batchAnalysisSnapshot);
    msg(`批量分析续跑结束：${(batchAnalysisSnapshot.items||[]).filter(item=>item.status==='done').length}/${batchAnalysisSnapshot.items?.length||0} 首成功。`,current.status==='error');
    await refreshRecent();
    return current.status;
  }finally{
    batchGenerationSubmitting=false;batchJobId=null;jobId=null;batchCancelRequested=false;setBusy(false);
    await refreshBatchHistory();
  }
}

function renderBatchStatus(snapshot){
  batchSnapshot=snapshot;
  const root=$('batchStatus');if(!root)return;
  const items=Array.isArray(snapshot.items)?snapshot.items:[];
  const done=items.filter(item=>item.status==='done').length;
  const failed=items.filter(item=>['error','cancelled'].includes(item.status)).length;
  const generationRows=batchGenerationRows(items);
  const generationDone=generationRows.filter(item=>item.status==='done').length;
  const generationFailed=generationRows.filter(item=>item.status==='error').length;
  const heading=document.createElement('p');heading.className='batch-heading';
  if(snapshot.status==='importing')heading.textContent=snapshot.message||'正在逐首导入音频…';
  else if(snapshot.status==='queued')heading.textContent=batchPhase==='generation'?'统一预设已提交，等待生成…':'批量分析已排队，等待处理…';
  else if(snapshot.status==='running'){
    heading.textContent=batchPhase==='generation'
      ?`正在统一生成：${generationDone}/${snapshot.generation_total||generationRows.length} 首完成${generationRows.some(item=>item.status==='error')?'，有歌曲失败':''}。`
      :'正在分析：'+done+'/'+items.length+' 首完成'+(failed?'，'+failed+' 首失败':'')+'。';
  }
  else if(snapshot.status==='done')heading.textContent=batchPhase==='generation'
    ?'统一生成结束：'+generationDone+'/'+(snapshot.generation_total||generationRows.length)+' 首成功'+((snapshot.generation_failed??generationFailed)?'，'+(snapshot.generation_failed??generationFailed)+' 首生成失败':'')+
      (failed>snapshot.generation_failed?'；分析失败的歌曲仍保留':'')+'。'
    :'批次完成：'+done+'/'+items.length+' 首成功'+(failed?'，'+failed+' 首失败':'')+'。';
  else if(snapshot.status==='cancelled')heading.textContent='批次已取消：'+done+'/'+items.length+' 首完成。';
  else heading.textContent=snapshot.message||'批次结束：'+done+'/'+items.length+' 首成功。';
  const list=document.createElement('div');list.className='batch-items';
  for(const item of items){
    const row=document.createElement('div');row.className='batch-item';row.dataset.batchItem='';
    const copy=document.createElement('div');copy.className='batch-item-copy';
    const title=document.createElement('strong');title.textContent=item.title||item.name||'未命名歌曲';
    const status=document.createElement('span');status.className='batch-item-state';
    const statusText={queued:'等待中',running:(batchPhase==='generation'?'生成中 ':'分析中 ')+Math.round(item.progress||0)+'%',done:batchPhase==='generation'?'生成完成':'分析完成',error:'失败',cancelled:'已取消',interrupted:'中断 · 可续跑',imported:'已导入，未分析'};
    status.textContent=statusText[item.status]||item.message||'等待中';
    const loraResult=item.result||{},loraSummary=typeof loraResult.lora_loaded==='boolean'
      ?(loraResult.lora_loaded?`本次已挂载 LoRA：${loraResult.lora_path?.split(/[\\/]/).filter(Boolean).at(-1)||'已挂载'}`:'本次未使用 LoRA（base 模型）'):'';
    const detail=document.createElement('small');detail.textContent=item.status==='error'?(item.error||item.message||(batchPhase==='generation'?'生成失败':'分析失败')):[item.message,loraSummary].filter(Boolean).join(' · ');
    copy.append(title,status);if(detail.textContent)copy.append(detail);
    row.append(copy);
    const projectId=item.project||item.project_id;
    if(projectId){
      const actions=document.createElement('div');actions.className='batch-item-actions';
      const open=document.createElement('button');open.type='button';open.className='quiet';open.dataset.openProject=projectId;open.textContent='打开项目';open.disabled=busy;
      actions.append(open);
      const candidateIds=batchPhase==='generation'&&item.status==='done'?batchCandidateIds(item):[];
      if(candidateIds.length){
        const download=document.createElement('a');download.className='batch-download-link';download.dataset.batchDownload='';
        const candidateQuery=new URLSearchParams();
        if(candidateIds.length===1)candidateQuery.set('candidate_id',candidateIds[0]);
        else candidateQuery.set('candidate_ids',candidateIds.join(','));
        download.href='/api/projects/'+encodeURIComponent(projectId)+'/export/osz?'+candidateQuery;
        download.setAttribute('download','');download.setAttribute('aria-disabled','false');
        download.textContent='下载 OSZ';actions.append(download);
      }
      row.append(actions);
    }
    list.append(row);
  }
  root.replaceChildren(heading,list);
  updateBatchControls();
}

async function openBatchProject(projectId){
  if(busy)return;
  const request=++projectLoadRequest;
  const project=await api('/api/projects/'+encodeURIComponent(projectId));
  if(request===projectLoadRequest)loadState(project);
}

function restoreBatchSettingsFromSnapshot(snapshot){
  const saved=snapshot?.identity?.settings;
  if(!saved||typeof saved!=='object')return;
  if(saved.engine&&[...$('batchEngine').options].some(option=>option.value===saved.engine)){
    $('batchEngine').value=saved.engine;
    batchEngineTouched=true;
  }
  if(saved.sculptural_style&&$('batchSculpturalStyle')&&[...$('batchSculpturalStyle').options].some(option=>option.value===saved.sculptural_style)){
    $('batchSculpturalStyle').value=saved.sculptural_style;
  }
  if(saved.pattern_composer_mode&&$('batchPatternComposerMode')&&[...$('batchPatternComposerMode').options].some(option=>option.value===saved.pattern_composer_mode)){
    $('batchPatternComposerMode').value=saved.pattern_composer_mode;
  }
  const difficulty=saved.target_difficulty??saved.difficulty;
  if(difficulty!==undefined&&difficulty!==null&&Number.isFinite(Number(difficulty))&&$('batchDifficulty')){
    $('batchDifficulty').value=String(difficulty);
  }
  updateAnalysisControls();
}

async function restoreBatchDownloads(batchId){
  const snapshot=await api(`/api/batch/jobs/${encodeURIComponent(batchId)}`);
  if(!snapshot.view_results_available)throw Error('此批次当前没有可恢复的已完成谱包。');
  const items=Array.isArray(snapshot.items)?snapshot.items:[];
  batchPhase='generation';
  batchResultsOnly=true;
  batchAnalysisSnapshot={items:[]};
  batchGenerationAttemptIds=new Set(items.map(batchProjectId).filter(Boolean));
  batchAttemptJobId=batchId;
  batchSnapshot=snapshot;
  restoreBatchSettingsFromSnapshot(snapshot);
  setWorkflowMode('batch');
  renderBatchStatus(snapshot);
}

async function monitorBatchGeneration(batch,total){
  if(batchAttemptJobId!==batch.id){
    batchGenerationAttemptIds=new Set((batch.items||[]).map(batchProjectId).filter(Boolean));
    batchAttemptJobId=batch.id;
  }
  batch.generation_total=batch.generation_total||total;
  batchJobId=batch.id;jobId=batch.id;renderBatchStatus(mergeBatchGenerationStatus(batch));
  if(batchCancelRequested){
    try{await api('/api/jobs/'+encodeURIComponent(batchJobId)+'/cancel',{});}
    catch(error){msg('批量生成已提交，但取消请求暂未送达；仍在继续监控任务。',true);}
  }
  let pollFailures=0;
  while(true){
    let current;
    try{current=await api('/api/jobs/'+encodeURIComponent(batchJobId));}
    catch(error){
      pollFailures++;
      const permanent=Number.isInteger(error.status)&&error.status<500&&![408,429].includes(error.status);
      if(permanent||pollFailures>=6){
        const message=permanent
          ?'批量生成状态请求被拒绝（HTTP '+error.status+'），已停止监控。已生成的候选仍保留，可逐首打开。'
          :'连接连续失败，已停止监控批量生成。已生成的候选仍保留，可逐首打开。';
        renderBatchStatus({status:'error',message,items:batchSnapshot?.items||[]});msg(message,true);return 'error';
      }
      $('jobText').textContent='连接暂时中断，正在恢复批量生成状态…';
      msg('批量生成已提交；进度暂时无法读取，正在重试。你仍可点击“取消”。',true);
      await new Promise(resolve=>setTimeout(resolve,1500));
      continue;
    }
    pollFailures=0;$('progress').value=current.progress||0;
    $('jobText').textContent=current.message||'正在统一生成谱面…';
    renderBatchStatus(mergeBatchGenerationStatus(current));
    if(['done','error','cancelled'].includes(current.status)){
      const attempted=batchGenerationRows(current.items||[]);
      const succeeded=attempted.filter(item=>item.status==='done').length;
      const failed=attempted.some(item=>item.status==='error');
      msg(`统一生成结束：${succeeded}/${total} 首成功。`+(failed?'失败的歌曲仍保留，可逐首打开或调整后重试。':''),
        current.status==='error');
      return current.status;
    }
    await new Promise(resolve=>setTimeout(resolve,650));
  }
}

function mergeBatchAnalysisSnapshot(snapshot){
  const merged=new Map((batchAnalysisSnapshot?.items||[]).map(item=>[batchProjectId(item),item]));
  for(const item of snapshot.items||[])merged.set(batchProjectId(item),item);
  return {...snapshot,items:[...merged.values()]};
}

async function monitorBatchAnalysis(batch,total){
  batchJobId=batch.id;jobId=batch.id;batchSnapshot=batch;renderBatchStatus(batch);
  if(batchCancelRequested){
    try{await api('/api/jobs/'+encodeURIComponent(batchJobId)+'/cancel',{});}
    catch(error){msg('批量任务已提交，但取消请求暂未送达；仍在继续监控任务。',true);}
  }
  let pollFailures=0;
  while(true){
    let current;
    try{current=await api('/api/jobs/'+encodeURIComponent(batchJobId));}
    catch(error){
      pollFailures++;
      const permanent=Number.isInteger(error.status)&&error.status<500&&![408,429].includes(error.status);
      if(permanent||pollFailures>=6){
        const message=permanent
          ?'批量任务状态请求被拒绝（HTTP '+error.status+'），已停止监控。已导入的项目仍保留，可在最近项目中单独打开；任务是否仍在后台运行暂时无法确认。'
          :'连接连续失败，已停止监控批量任务。已导入的项目仍保留，可在最近项目中单独打开；任务是否仍在后台运行暂时无法确认。';
        renderBatchStatus({status:'error',message,items:batchSnapshot?.items||[]});msg(message,true);return 'error';
      }
      $('jobText').textContent='连接暂时中断，正在恢复批量任务状态…';
      msg('批量任务已提交；进度暂时无法读取，正在重试。你仍可点击“取消”。',true);
      await new Promise(resolve=>setTimeout(resolve,1500));
      continue;
    }
    pollFailures=0;$('progress').value=current.progress||0;$('jobText').textContent=current.message||'正在批量分析…';
    renderBatchStatus(current);
    if(['done','error','cancelled','interrupted'].includes(current.status)){
      batchAnalysisSnapshot=mergeBatchAnalysisSnapshot(current);batchPhase='analysis';
      renderBatchStatus(batchAnalysisSnapshot);
      await refreshBatchFastTimingProjects(batchAnalysisSnapshot);
      const succeeded=(current.items||[]).filter(item=>item.status==='done').length;
      const hasFailed=(current.items||[]).some(item=>item.status==='error');
      let summary='批量分析结束：'+succeeded+'/'+total+' 首成功。'+(hasFailed?'失败的歌曲仍可在下方单独打开。':'');
      try{await refreshRecent();}catch(error){summary+=' 最近项目列表暂未刷新，可稍后重新打开。';}
      msg(summary,current.status==='error');return current.status;
    }
    await new Promise(resolve=>setTimeout(resolve,650));
  }
}

async function runBatchAnalysis(files){
  if(busy)return;
  batchResultsOnly=false;
  if(files.length<2||files.length>20)throw Error('批量分析请一次选择 2–20 首音频。');
  if(files.some(file=>! /\.(mp3|wav|flac|ogg|m4a|opus|aac)$/i.test(file.name)))throw Error('批量分析仅支持 MP3、WAV、FLAC、OGG、M4A、OPUS、AAC 音频。');
  batchImported=[];batchSnapshot=null;batchAnalysisSnapshot=null;batchFastTimingProjectIds=new Set();batchPhase='analysis';batchImporting=true;batchCancelRequested=false;
  $('batchGeneratedDownloads').replaceChildren();
  $('batchTimingConfirmed').checked=false;
  setBusy(true);$('jobText').textContent='正在逐首导入歌曲…';$('progress').value=0;
  const importedItems=[];
  const cancelImport=()=>{
    renderBatchStatus({status:'cancelled',message:'批量导入已取消；已导入项目保留在本机。',items:importedItems});
    msg('批量导入已取消。已导入的歌曲项目会保留，可稍后单独分析。');
    return 'cancelled';
  };
  try{
    for(let index=0;index<files.length;index++){
      if(batchCancelRequested)return cancelImport();
      const file=files[index];
      $('jobText').textContent='正在导入第 '+(index+1)+'/'+files.length+' 首：'+file.name;
      renderBatchStatus({status:'importing',message:'导入 '+(index+1)+'/'+files.length+'：'+file.name,items:importedItems});
      const data=new FormData();data.append('files',file);
      const project=await api('/api/import',data,true);
      if($('batchMetadataEnrich').checked)await api(`/api/projects/${encodeURIComponent(project.id)}/metadata/lookup`,{}).catch(()=>null);
      batchImported.push(project);
      importedItems.push({project:project.id,title:project.title||file.name,status:'imported',message:'已创建本地项目，等待分析。'});
      renderBatchStatus({status:'importing',message:'已导入 '+(index+1)+'/'+files.length+' 首。',items:importedItems});
      if(batchCancelRequested)return cancelImport();
    }
    if(batchCancelRequested)return cancelImport();
    $('jobText').textContent='开始并行分析 '+batchImported.length+' 首歌曲…';
    const batch=await api('/api/batch/analyze',{projects:batchImported.map(project=>project.id),...analysisRequestOptions({batch:true}),max_parallel:2});
    batchImporting=false;
    return await monitorBatchAnalysis(batch,batchImported.length);
  }catch(error){
    if(importedItems.length)renderBatchStatus({status:'error',message:'批量任务未能完整启动：'+error.message,items:importedItems});
    throw error;
  }finally{
    batchImporting=false;batchCancelRequested=false;batchJobId=null;jobId=null;setBusy(false);$('batchFiles').value='';updateBatchAvailability();
  }
}

async function runBatchCompleteAnalysis(){
  if(busy)return;
  const projects=[...batchFastTimingProjectIds];
  if(!projects.length)throw Error('当前批次没有待补跑完整采音的极速拍线项目。');
  const options=analysisRequestOptions({batch:true,fullAnalysis:true});
  batchPhase='analysis';batchCancelRequested=false;batchResultsOnly=false;
  batchGenerationAttemptIds=new Set();
  setBusy(true);$('jobText').textContent='正在补跑完整传统采音…';$('progress').value=0;
  try{
    if(projects.length===1){
      const projectId=projects[0],job=await api(`/api/projects/${encodeURIComponent(projectId)}/analyze`,options);
      batchJobId=job.id;jobId=job.id;
      while(true){
        const current=await api('/api/jobs/'+encodeURIComponent(job.id));
        $('progress').value=current.progress||0;$('jobText').textContent=current.message||'正在补跑完整传统采音…';
        if(['done','error','cancelled'].includes(current.status)){
          if(current.status==='error')throw Error(current.message||'完整采音失败');
          const projectState=await api(`/api/projects/${encodeURIComponent(projectId)}`);
          const oldItems=batchAnalysisSnapshot?.items||[];
          const old=oldItems.find(item=>batchProjectId(item)===projectId)||{};
          batchAnalysisSnapshot=mergeBatchAnalysisSnapshot({status:current.status,items:[{
            ...old,project:projectId,status:current.status==='done'?'done':current.status,
            result:{...(old.result||{}),fast_timing_only:projectState.analysis?.fast_timing_only===true},
          }]});
          renderBatchStatus(batchAnalysisSnapshot);await refreshBatchFastTimingProjects(batchAnalysisSnapshot);
          msg('已完成这首歌曲的完整传统采音。');return current.status;
        }
        await new Promise(resolve=>setTimeout(resolve,650));
      }
    }
    const batch=await api('/api/batch/analyze',{projects,...options,max_parallel:2});
    return await monitorBatchAnalysis(batch,projects.length);
  }finally{
    batchJobId=null;jobId=null;batchCancelRequested=false;setBusy(false);
  }
}

async function runBatchGeneration(){
  if(busy)return;
  batchResultsOnly=false;
  const ready=batchReadyItems();
  if(!ready.length)throw Error('请先完成至少一首歌曲的批量分析。');
  const keysets=syncKeysetTargets('batchKeyset',10);
  const keys=keysets[0],key_layout=$('batchKeyLayout').value;
  if(!KEY_LAYOUT_CHOICES[keys]?.some(([value])=>value===key_layout))throw Error('请选择与键数匹配的键型预设。');
  const engine=$('batchEngine').value;
  const requestedDivision=Number($('batchDivision').value);
  const division=[3,4,6,8,12,16,48].includes(requestedDivision)
    ?requestedDivision
    :isV32Engine(engine)?12:4;
  $('batchDivision').value=String(division);
  const loraPath=engine==='sculptural'
    ?null
    :$('batchLoraPath').value.trim()||$('batchLora').value||null;
  const payload={projects:ready.map(item=>item.project||item.project_id),preset:$('batchPreset').value,
    engine,model_variant:isV32Engine(engine)?engine:undefined,keys,keysets,key_layout,
    ...(engine==='sculptural'?{}:v32UiOptions('batch')),
    division,
    generation_strategy:$('batchStrategy').value,
    density:$('batchDensity')?Number($('batchDensity').value):(GENERATION_PRESETS[$('batchPreset').value]?.density??7),torosu_density:$('batchTorosuDensity').value,
    torosu_ln_mode:$('batchTorosuLnMode').value,
    difficulty:Number($('batchDifficulty').value),target_difficulty:Number($('batchDifficulty').value),
    sculptural_style:$('batchSculpturalStyle').value,
    cfg_scale:effectiveV32Cfg('batch',$('batchKeyStyle').value,$('batchMapperStyle')?.value||'auto'),hold_note_ratio:Number($('batchHoldRatio').value),
    anti_capsule_mode:$('batchAntiCapsuleMode').value,motif_mode:$('batchMotifMode').value,
    leak_radar:$('batchLeakRadar').checked,
    lora_path:loraPath,
    scribe:$('batchScribe').value.trim(),version_suffix:$('batchVersionSuffix').value.trim(),
    timing_confirmed:$('batchTimingConfirmed').checked};
  readyBatchProjectIds=new Set(payload.projects);
  batchGenerationAttemptIds=new Set(payload.projects);
  batchAttemptJobId=null;
  if(!GENERATION_PRESETS[payload.preset]||payload.preset==='torosu_remap')throw Error('请选择有效的音频风格预设。');
  if(isV32Engine(engine)&&!v32GenerateAvailable)throw Error('V32 环境尚未就绪，请先查看顶部状态并准备运行环境。');
  const loraIssue=batchLoraIssue(engine);if(loraIssue)throw Error(loraIssue.message);
  batchPhase='analysis';batchSnapshot=batchAnalysisSnapshot;
  $('batchGeneratedDownloads').replaceChildren();$('batchDownloadPack').removeAttribute('href');$('batchDownloadAll').removeAttribute('href');
  batchGenerationSubmitting=true;batchCancelRequested=false;
  setBusy(true);$('jobText').textContent='正在准备批量生成…';$('progress').value=0;
  try{
    const localTimingUsed=!isV32Engine(engine)||payload.timing_source==='local_timing';
    const unstable=localTimingUsed&&!payload.timing_confirmed?await batchUnstableTimingTitles(ready):[];
    if(batchCancelRequested){msg('批量生成已取消，分析结果保留。');return 'cancelled';}
    if(unstable.length&&!payload.timing_confirmed)
      throw Error(`以下 ${unstable.length} 首歌曲的自动 Timing 未通过稳定性检查：${unstable.join('；')}。这项判断按每首歌的拍点证据计算，与导入数量无关。检查并试听后，或勾选“允许每首歌按当前 BPM / Offset 继续，即使自动 Timing 不稳定”再统一生成。`);
    batchPhase='generation';batchCancelRequested=false;
    batchSnapshot=mergeBatchGenerationStatus({status:'queued',batch:true,progress:0,generation_total:ready.length,message:'统一预设已提交，等待生成…',
      items:ready.map(item=>({project:item.project||item.project_id,title:item.title,status:'queued',progress:0,message:'等待生成'}))});
    $('jobText').textContent='正在按统一设置生成 '+ready.length+' 首歌曲…';$('progress').value=0;
    renderBatchStatus(batchSnapshot);
    const batch=await api('/api/batch/generate',payload);
    batchGenerationSubmitting=false;
    return await monitorBatchGeneration(batch,ready.length);
  }catch(error){
    batchPhase='analysis';batchSnapshot=batchAnalysisSnapshot;
    if(batchSnapshot)renderBatchStatus(batchSnapshot);
    throw error;
  }finally{batchGenerationSubmitting=false;batchJobId=null;jobId=null;batchCancelRequested=false;setBusy(false);}
}
