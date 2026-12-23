'use strict';
/* Timing clock controls, diagnostics, and audition playback. */

function currentTimingClock(){return {bpm:Number($('bpm').value),offset:Number($('offset').value),division:Number($('division').value),audio_shift_ms:clockShift()};}

function sameTimingClock(clock){const current=currentTimingClock();return !!clock&&Object.keys(current).every(key=>clock[key]===current[key]);}

function autoChartOffset(value){return Math.round(value);}

function preferredPrecisionClock(analysis){
  const tempo=analysis?.tempo;
  const candidates=(tempo?.precise_candidates||[]).filter(candidate=>candidate?.precision_suggestion===true
    &&Number.isFinite(Number(candidate.bpm))&&Number.isFinite(Number(candidate.offset)));
  if(!candidates.length)return null;
  return [...candidates].sort((left,right)=>
    Math.abs(Number(left.bpm)-Number(tempo.bpm))-Math.abs(Number(right.bpm)-Number(tempo.bpm))
    ||Number(right.score||0)-Number(left.score||0))[0];
}

function captureTimingDraft(extraFields=[]){
  const fields=['bpm','offset','division','audioShift','auditionOffset','mode','v32TimingSource',...extraFields];
  return {values:Object.fromEntries(fields.map(id=>[id,$(id).value])),confirmed:$('timingConfirmed').checked,anchor:clockAnchor,clockTouched:timingClockTouched};
}

function restoreTimingDraft(draft){
  for(const [id,value] of Object.entries(draft.values))$(id).value=value;
  lastClockShift=clockShift();clockAnchor=draft.anchor;timingClockTouched=!!draft.clockTouched;$('timingConfirmed').checked=draft.confirmed;
  // loadState may have displayed the saved candidate's diagnosis. Restoring a
  // different draft clock cannot reuse that result or its marked windows.
  if(timingDiagnostics&&!sameTimingClock(timingDiagnostics.clock)){clearTimingDiagnostics();renderTimingLocations();}
  tempoChoices=tempoChoices.map(c=>({...c,offset:autoChartOffset(c.audio_offset-clockShift())}));showTempoChoices();
  $('structurePanel')?.classList.toggle('hidden',$('mode').value==='remap');
  setMode();updateGridStatus();draw();
  // Invalidate the recommendation request made by loadState with its temporary
  // candidate BPM, and derive suggestions from the restored draft instead.
  window.renderRecommendations?.();
}

function chartOffset(value){
  const lower=Math.floor(value);
  return value-lower===.5?lower+(lower%2===0?0:1):Math.round(value);
}

function normalizeTimingOffset(){
  const value=Number($('offset').value);if(!Number.isFinite(value)||Math.abs(value)>600000)throw Error('Offset 必须在 -600000–600000 ms 内');
  const rounded=chartOffset(value);
  if(value!==rounded){$('offset').value=rounded;timingChanged();msg(`Offset 已取整为 ${rounded} ms；本次检查使用此拍线。`);}
}

function renderOriginalTempoNote(){
  const analysis=state?.analysis,tempo=analysis?.tempo;
  if(!tempo){$('tempoNote').textContent='分析后校准 BPM / Offset，再生成谱面。';return;}
  const precise=preferredPrecisionClock(analysis);
  const explanation=analysis.fast_timing_only===true
    ?tempo.stable===false?'本地拍线估计有波动，但仍可直接生成；可编辑 BPM / Offset 或粘贴参考 Timing。':'可直接使用本地拍线生成；需要时可编辑 BPM / Offset 或粘贴参考 Timing。'
    :tempo.evidence_source==='drums'&&!tempo.timing_coverage_revision?'旧版鼓声拍线未检查缺鼓段落，请重新分析后确认前奏和间奏。':tempo.reliability||'可试听核对原始估计。';
  const timingNote=analysis.fast_timing_only===true?'': ' 原始结论不代替当前拍线检查。';
  const preciseNote=precise?`默认采用精确候选 ${Number(precise.bpm).toFixed(3)} BPM / ${Math.round(precise.offset)} ms，减少整曲漂移。`:'';
  $('tempoNote').textContent=`原始估计：${tempo.bpm} BPM · 原音频 Offset ${tempo.offset} ms · ${tempo.division||4} 等分。${preciseNote}${explanation}${timingNote} 起音融合 ${analysis.fused_attacks||0} 处 · 分析耗时 ${analysis.elapsed_seconds??'未知'} 秒 · ${analysis.cached?'复用音高缓存':'本次运行音高模型'}。`;
}

function clearTimingDiagnostics(){timingRequest++;timingDiagnostics=null;timingSections=[];$('timingReport').textContent=state?.analysis?fastTimingOnly()?'本地拍线尚未检查；可选执行整曲诊断。':'当前拍线尚未检查，请检查整曲并试听确认。':'';}

function usePreferredPrecisionClockForGeneration(){
  if(timingClockTouched||!state?.analysis||state.mode!=='audio')return false;
  const precise=preferredPrecisionClock(state.analysis);if(!precise)return false;
  const bpm=Number(precise.bpm).toFixed(3),offset=autoChartOffset(Number(precise.offset)-clockShift());
  if(Number($('bpm').value).toFixed(3)===bpm&&Number($('offset').value)===offset)return false;
  $('bpm').value=bpm;$('offset').value=String(offset);clockAnchor=Number(precise.offset);
  cueClock.reset();$('timingConfirmed').checked=false;clearTimingDiagnostics();renderTimingLocations();updateGridStatus();draw();
  return true;
}

function showTimingDiagnostics(diagnostics,prefix=''){
  if(diagnostics.clock&&!sameTimingClock(diagnostics.clock))return false;
  timingDiagnostics=diagnostics;timingSections=diagnostics.sections||[];
  const insufficient=diagnostics.insufficient_windows||[],suspect=timingSections.filter(s=>s.suspect);
  const unavailable=diagnostics.status==='insufficient'||!timingSections.length;
  const coverage=unavailable?'证据不足，不能判断当前拍线；没有可评估的窗口。':`检查 ${timingSections.length} 段，${suspect.length} 段可能错位。`;
  const missing=insufficient.length?`${insufficient.length} 个窗口证据不足，请单独试听这些区间。`:'';
  const detail=suspect.length?'请定位试听：'+suspect.slice(0,8).map(s=>`${(s.start_ms/1000).toFixed(0)}–${(s.end_ms/1000).toFixed(0)}s（相位偏差 ${s.phase_error_ms}ms）`).join('；'):'请试听确认倍速、半速和弱起。';
  $('timingReport').textContent=prefix+coverage+missing+detail;
  renderTimingLocations();draw();return true;
}

function renderTimingLocations(){
  timingLocations.replaceChildren();if(!state?.analysis)return;
  const length=state.analysis.duration||0,suspect=timingSections.filter(s=>s.suspect);
  const insufficient=timingDiagnostics?.insufficient_windows||[];
  const explanation=document.createElement('p');explanation.className='muted compact';explanation.textContent=suspect.length||insufficient.length?'点击可疑或证据不足区间，在对音实验室试听检查：':'建议分别试听开头、中间和结尾：';timingLocations.append(explanation);
  const locations=[...suspect.map(s=>({time:s.start_ms/1000,label:`${(s.start_ms/1000).toFixed(0)}–${Math.min(length,s.end_ms/1000).toFixed(0)}s`,title:`${s.fallback?'鼓点不足，使用混音核对 · ':''}相位偏差 ${s.phase_error_ms}ms · 起音匹配 ${(s.coverage*100).toFixed(0)}%`})),...insufficient.map(s=>({time:s.start_ms/1000,label:`证据不足 ${(s.start_ms/1000).toFixed(0)}–${Math.min(length,s.end_ms/1000).toFixed(0)}s`,title:`仅 ${s.attacks} 个起音，不能判断本窗口拍线`}))].slice(0,12);
  if(!locations.length)locations.push({time:0,label:'开头'},{time:Math.max(0,length/2-6),label:'中间'},{time:Math.max(0,length-12),label:'结尾'});
  for(const item of locations){
    const button=document.createElement('button');button.className='quiet';button.textContent=item.label;button.title=item.title||'定位到对音实验室';
    button.onclick=()=>{const time=Math.min(Math.max(0,length-1),item.time);audio.pause();seek(time);$('auditionStart').value=time.toFixed(1);const panel=document.querySelector('.audition-panel');panel.open=true;$('auditionNote').textContent=`已定位 ${time.toFixed(1)} 秒；点击「试听当前拍线 A」比较音乐与拍线，或设置 B 的 Offset 做对照。`;panel.scrollIntoView({block:'center',behavior:'smooth'});};timingLocations.append(button);
  }
}

function timingChanged(preserveClockAnchor=false,userClockEdit=true){ if(userClockEdit)timingClockTouched=true; if(!preserveClockAnchor)clockAnchor=Number($('offset').value)+clockShift();cueClock.reset();$('timingConfirmed').checked=false;updateGenerationButtons();clearTimingDiagnostics();renderTimingLocations();lastScheduledBeat=-Infinity;updateGridStatus();draw();window.drawWaveDetail?.(); }

async function audition(mode,compare=false){
  const originalBeats=mode==='beats'&&$('mode').value==='remap';
  const remapMix=originalBeats||(mode==='chart'&&variant()?.mode==='remap');
  if(!state?.analysis&&!(remapMix&&state?.audio))throw Error('请先分析音频');
  if((mode==='chart'||mode==='evidence')&&view!==mode)chooseView(mode);
  cancelAuditionPlayback();const requestNumber=++auditionRequest;
  const pid=state.id,offset=chartOffset(Number($(compare?'auditionOffset':'offset').value));
  const payload={mode,context:view,audio:state.audio||'',source_identity:$('voice').value==='mix'?null:playbackSourceIdentity(),
    start_ms:Number($('auditionStart').value)*1000,duration_ms:Number($('auditionLength').value)*1000,
    bpm:Number($('bpm').value),offset,division:Number($('division').value),audio_shift_ms:clockShift(),releases:true,voice:$('voice').value};
  if(mode==='chart')payload.candidate_id=variant()?.candidate_id??null;
  if(mode==='beats')payload.beat_clock=originalBeats?'original':'fixed';
  $('auditionNote').textContent='正在混合音乐和提示音…';
  const response=await fetch(`/api/projects/${pid}/audition`,{method:'POST',headers:{'X-ManiaLab-Token':token,'Content-Type':'application/json'},body:JSON.stringify(payload)});
  if(!response.ok)throw Error((await response.json()).error||'试听失败');
  const blob=await response.blob();if(state.id!==pid||requestNumber!==auditionRequest)return;
  audio.pause();$('auditionAudio').pause();if(auditionUrl)URL.revokeObjectURL(auditionUrl);
  auditionUrl=URL.createObjectURL(blob);$('auditionAudio').src=auditionUrl;$('auditionAudio').loop=$('auditionLoop').checked;
  $('auditionNote').textContent=payload.beat_clock==='original'?`原谱拍线 · ${payload.start_ms/1000} 秒开始，重音按各段拍号播放。`:
    mode==='beats'?`${compare?'B':'A'}：${payload.bpm} BPM / ${offset} ms，每小节 ${response.headers.get('X-ManiaLab-Audition-Meter')} 拍，${payload.start_ms/1000} 秒开始。`:
    `${mode==='chart'?'候选谱面':'原始采音'}：${payload.start_ms/1000} 秒开始，高音提示起点、低音提示持续音结束。`;
  await $('auditionAudio').play();
}
