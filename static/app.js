'use strict';
const $ = id => document.getElementById(id);
const token = document.querySelector('meta[name="manialab-token"]').content;
const numbers = ['release_gap','pitch_follow','balance','jack_avoid','seed','pattern_prior','ln_coordination','ln_release','ln_inverse'];
let timingSections=[], tempoChoices=[], lastScheduledBeat=-Infinity,separatorAvailable=false;
let mapperInstallAvailable=false,mapperGenerateAvailable=false;
let v32GenerateAvailable=false,v32EngineStatus=null;
let singleEngineTouched=false,batchEngineTouched=false,divisionTouched=false,batchDivisionTouched=false;
let singleCfgTouched=false,batchCfgTouched=false;
let timingDiagnostics=null,timingRequest=0;
let timingClockTouched=false;
let lastClockShift=22.5;
let clockAnchor=22.5;
const clockShift=()=>Number($('audioShift').value);
const timingLocations=document.createElement('div');timingLocations.id='timingLocations';$('timingReport').after(timingLocations);
let state = null, keys = 10, view = 'chart', busy = false, jobId = null, displayed = [], hitboxes = [], selected = null, manualTime = 0, audioContext = null, lastAudioTime = 0, projectLoadRequest = 0, auditionUrl = null, auditionRequest = 0, playbackSourceRequest = 0, playbackMetadataHandler = null;
let batchJobId = null, batchImported = [], batchSnapshot = null;
let batchAnalysisSnapshot = null;
let batchFastTimingProjectIds = new Set();
let batchImporting = false, batchGenerationSubmitting = false, batchCancelRequested = false, batchPhase = 'analysis';
let readyBatchProjectIds = new Set(), previewController=null, localLoras=[];
const customLoraChecks = new Map();
const pendingLoraChecks = new Set();
let batchGenerationAttemptIds=new Set(),batchAttemptJobId=null;
let batchResultsOnly=false;
let singleMultiCandidateIds=[];
const PRESET_V32_HOLD={rice_stream:.12,rice_jack:.12,hybrid_adaptive:.3,ln_focus:.55};
const PRESET_TOROSU_DEFAULTS={rice_stream:'dense',rice_jack:'more-dense',hybrid_adaptive:'dense',ln_focus:'dense',torosu_remap:'none'};
const DEFAULT_MAPPER_STYLES={
  auto:{id:'auto',mapper_id:null,label:'默认平衡 · 采音最准 & 人声长条最连贯（首选）',badge:'首选 · 采音连贯',typical_ln:'完全跟随上方 LN 比例',recommended_cfg:1.0,summary:'不锁定特定谱师，由 V32 旗舰底座直接顺着歌曲本身的人声延音与上方 LN 比例出谱，采音最稳、人声长条逻辑最清晰。',best_for:'绝大多数流行 / 古风 / ACG（强烈建议优先用这个）',caution:''},
  mochineko:{id:'mochineko',mapper_id:3793196,label:'Mochineko · 经典清爽公式 Ranked',badge:'清爽 · 公式感',typical_ln:'偏清爽 ~30%',recommended_cfg:1.3,summary:'V32 收录 409 张的顶级 Ranked 谱师。单双押利落干净、1↔7 轨交替大锚点长条，偏清爽短面公式写法。',best_for:'喜欢 ~30% 清爽公式单双押的 7K 曲',caution:'本命习惯 ~30% 低长条占比；若想拉连贯人声长条，请优先选「默认平衡」。'},
  syrion:{id:'syrion',mapper_id:15380643,label:'Syrion- · 进阶放手协调',badge:'进阶 · 放手面',typical_ln:'高比例 ~75–80%',recommended_cfg:1.3,summary:'V32 收录 144 张的纯正放手协调大神（零反键）。难度与密度明显抬升，对称骨架与同拍齐放丰富。',best_for:'7K / 10K 进阶放手协调谱',caution:'偏重手型花活，人声采音自由度高于默认平衡；建议搭配旗舰版 V32 使用。'},
  irone_osu:{id:'irone_osu',mapper_id:10678230,label:'Irone OSU · 7K/10K 双修平衡',badge:'7K / 10K 双修',typical_ln:'中高 ~50–64%',recommended_cfg:1.3,summary:'V32 收录 286 张的 7K/10K 双修 Ranked 谱师。中高比例长条，原生 10K 下的左右对称放手编排尤为自然。',best_for:'7K/10K 平衡混合 · 尝试原生 10K',caution:'采音诠释相对自由，建议导入后重点复核人声细节。'},
  carpihat:{id:'carpihat',mapper_id:10085090,label:'Carpihat · 极致均衡齐放 LN',badge:'高 LN · 极低纵连',typical_ln:'超高 ~85%',recommended_cfg:1.3,summary:'V32 收录 183 张的放手协调谱师。超高 LN 占比、极低纵连、近 50/50 极致左右手均衡，偏整拍双三押交替接力。',best_for:'高比例齐放面条 / 均衡协调练习',caution:'采音诠释相对自由，适合偏好密集整拍齐放的谱面。'},
};
let mapperStyles={...DEFAULT_MAPPER_STYLES};
const KEY_LAYOUT_CHOICES={
  6:[['6k_3_3','6K · 3+3']],
  7:[['7k_3_1_3','7K · 3+1+3']],
  8:[['8k_3_2_3','8K · 3+2+3'],['8k_4_4','8K · 4+4']],
  9:[['9k_4_1_4','9K · 4+1+4']],
  10:[['10k_5_5','10K · 5+5']],
};
const DEFAULT_KEY_LAYOUT={6:'6k_3_3',7:'7k_3_1_3',8:'8k_3_2_3',9:'9k_4_1_4',10:'10k_5_5'};
const isV32Engine=engine=>engine==='v32'||engine==='v32-mini';
const PRESET_DESCRIPTIONS={
  rice_stream:'切指偏米：短键为主，保留歌曲自然出现的少量长条。',
  rice_jack:'叠键偏米：短键与重音和弦更突出，也保留自然长条。',
  hybrid_adaptive:'综合随歌：按歌曲配器平衡短键与长条。',
  ln_focus:'精致 LN：提高长条比重，优先编排持续音与放手衔接。',
  torosu_remap:'已有谱改造：对导入谱面转键，保持原谱时间。',
  custom:'自定义：当前参数已偏离内置曲风预设。',
};
const GENERATION_PRESETS={
  rice_stream:{density:8,ln_ratio:.12,phrase_ln:.2,min_ln:180,max_held:3,chord_size:3,focus:'transient',layout_engine:'torosu',torosu_keep_jacks:false,torosu_density:'none',torosu_ln_mode:'keep'},
  rice_jack:{density:8,ln_ratio:.12,phrase_ln:.2,min_ln:180,max_held:4,chord_size:5,focus:'balanced',layout_engine:'torosu',torosu_keep_jacks:true,torosu_density:'none',torosu_ln_mode:'keep'},
  hybrid_adaptive:{density:7,ln_ratio:.3,phrase_ln:.45,min_ln:240,max_held:5,chord_size:4,focus:'balanced',layout_engine:'torosu',torosu_keep_jacks:true,torosu_density:'none',torosu_ln_mode:'keep'},
  ln_focus:{density:6,ln_ratio:.55,phrase_ln:.75,min_ln:300,max_held:4,chord_size:3,focus:'pitched',layout_engine:'torosu',torosu_keep_jacks:true,torosu_density:'none',torosu_ln_mode:'keep'},
  torosu_remap:{density:7,ln_ratio:.55,phrase_ln:.65,min_ln:240,max_held:5,chord_size:4,focus:'balanced',layout_engine:'torosu',torosu_keep_jacks:true,torosu_density:'none',torosu_ln_mode:'keep'},
  balanced:{density:7,ln_ratio:.55,phrase_ln:.65,min_ln:240,max_held:5,chord_size:4,focus:'balanced'},
  onset_only:{density:8,ln_ratio:0,phrase_ln:0,min_ln:240,max_held:5,chord_size:4,focus:'balanced'},
  sustain:{density:6,ln_ratio:.85,phrase_ln:.85,min_ln:300,max_held:4,chord_size:3,focus:'pitched'},
  rhythm:{density:8,ln_ratio:.25,phrase_ln:.25,min_ln:240,max_held:3,chord_size:4,focus:'transient'},
};
const PRESET_SETTING_KEYS=['layout_engine','torosu_keep_jacks','torosu_density','torosu_ln_mode'];
const CANDIDATE_SETTING_KEYS=['keys','key_layout','layout_engine','torosu_keep_jacks','torosu_density','torosu_ln_mode',...numbers];
const audio = $('audio');
const msg = (text, error=false) => { $('message').textContent=text; $('message').classList.toggle('error',error); };
async function api(path, data, form=false) {
  const response=await fetch(path,{method:data===undefined?'GET':'POST',headers:data===undefined?{}:{'X-ManiaLab-Token':token,...(form?{}:{'Content-Type':'application/json'})},body:data===undefined?undefined:form?data:JSON.stringify(data)});
  const result=await response.json().catch(()=>({})); if(!response.ok){const error=new Error(result.error||'请求失败');error.status=response.status;throw error;} return result;
}
const guarded=fn=>async(...args)=>{try{await fn(...args)}catch(e){msg(e.message,true)}};
function settings(){const p={keys,key_layout:$('keyLayout').value,focus:$('focus')?.value||'balanced',layout_engine:$('layoutEngine').value,torosu_keep_jacks:$('torosuKeepJacks').checked,torosu_density:$('torosuLegacyDensity').value,torosu_ln_mode:$('torosuLnMode').value};numbers.forEach(k=>{if($(k))p[k]=Number($(k).value);});return p;}
function updateOutputs(){numbers.forEach(k=>{if($(k)&&$(k+'Out'))$(k+'Out').textContent=['ln_ratio','phrase_ln','pattern_prior','ln_coordination','ln_release','ln_inverse'].includes(k)?`${Math.round(Number($(k).value)*100)}%`:$(k).value;});if($('torosuKeepJacks'))$('torosuKeepJacks').checked=settings().torosu_keep_jacks;}
function matchingPreset(p){
  const current=$('preset')?.value;
  if(current&&current!=='custom'&&GENERATION_PRESETS[current]&&PRESET_SETTING_KEYS.every(key=>p[key]===GENERATION_PRESETS[current][key]))return current;
  return Object.entries(GENERATION_PRESETS).filter(([id])=>['rice_stream','rice_jack','hybrid_adaptive','ln_focus','torosu_remap'].includes(id)).find(([,preset])=>
    PRESET_SETTING_KEYS.every(key=>p[key]===preset[key]))?.[0]||'custom';
}
function syncPresetLabel(p=settings()){
  const preset=$('preset');if(preset)preset.value=matchingPreset(p);
  updatePresetSummary('single');
}
function candidateSettingsMismatch(candidate){
  if(!candidate?.settings)return false;
  const draft=settings();
  return CANDIDATE_SETTING_KEYS.some(key=>candidate.settings[key]!==draft[key]);
}
function setSettings(p){keys=p.keys;numbers.forEach(k=>{if($(k))$(k).value=p[k]??$(k).defaultValue;});if($('layoutEngine'))$('layoutEngine').value=p.layout_engine||'beam';if($('focus'))$('focus').value=p.focus||'balanced';if($('torosuKeepJacks'))$('torosuKeepJacks').checked=p.torosu_keep_jacks!==false;if($('torosuLegacyDensity'))$('torosuLegacyDensity').value=p.torosu_density||'none';if($('torosuLnMode'))$('torosuLnMode').value=p.torosu_ln_mode||'keep';updateOutputs();updateKeys(p.key_layout);syncPresetLabel(p);}
function updateKeyLayoutOptions(requested){const choices=KEY_LAYOUT_CHOICES[keys]||[];const previous=requested||$('keyLayout').value;options($('keyLayout'),choices);$('keyLayout').value=choices.some(([value])=>value===previous)?previous:(DEFAULT_KEY_LAYOUT[keys]||choices[0]?.[0]||'');}
function updateKeys(keyLayout){document.querySelectorAll('[data-key]').forEach(b=>b.classList.toggle('active',Number(b.dataset.key)===keys));$('keytag').replaceChildren(document.createTextNode(keys));const s=document.createElement('span');s.textContent='KEYS';$('keytag').append(s);updateKeyLayoutOptions(keyLayout);draw();}
function checkedKeysets(name){return [...document.querySelectorAll(`[name="${name}"]:checked`)].map(input=>Number(input.value)).sort((a,b)=>a-b);}
function selectOnlyKey(name,key){document.querySelectorAll(`[name="${name}"]`).forEach(input=>input.checked=Number(input.value)===key);}
function candidateLora(v){const info=v?.report?.v32;const mapper=info?.mapper_style_label||info?.mapper_style;const mapperPart=mapper&&mapper!=='auto'?`谱师风格：${mapper} · `:'';return mapperPart+(info?.lora_loaded?'LoRA: '+(info.lora_path?.split(/[\\/]/).filter(Boolean).at(-1)||'已挂载'):'未使用 LoRA');}
function mapperStyleInfo(id){return mapperStyles[id]||DEFAULT_MAPPER_STYLES[id]||DEFAULT_MAPPER_STYLES.auto;}
function syncMapperStyleOptions(items){
  if(Array.isArray(items)&&items.length){
    const next={...DEFAULT_MAPPER_STYLES};
    for(const item of items)if(item?.id)next[item.id]={...(next[item.id]||{}),...item};
    mapperStyles=next;
    const ordered=items.filter(item=>item?.id).map(item=>[item.id,item.label||next[item.id]?.label||item.id]);
    for(const id of ['v32MapperStyle','batchMapperStyle']){
      const el=$(id);if(!el)continue;
      const current=el.value||'auto';
      options(el,ordered);
      el.value=ordered.some(([value])=>value===current)?current:'auto';
    }
  }
  renderMapperStyleCard('v32');
  renderMapperStyleCard('batch');
}
function renderMapperStyleCard(prefix){
  const select=$(`${prefix}MapperStyle`),card=$(`${prefix}MapperCard`);
  if(!select||!card)return;
  const info=mapperStyleInfo(select.value||'auto');
  const engine=$(prefix==='v32'?'singleEngine':'batchEngine')?.value||'v32-mini';
  const top=document.createElement('div');top.className='mapper-card-top';
  const badge=document.createElement('span');badge.className='mapper-badge';badge.textContent=info.badge||'谱师风格';
  const ln=document.createElement('span');ln.className='mapper-ln';ln.textContent=info.typical_ln||'按预设自动';
  top.append(badge,ln);
  const summary=document.createElement('p');summary.className='mapper-summary';summary.textContent=info.summary||'';
  const nodes=[top,summary];
  if(info.best_for){
    const best=document.createElement('p');best.className='mapper-best';best.textContent=`适合：${info.best_for}`;
    nodes.push(best);
  }
  if(info.caution){
    const caution=document.createElement('p');caution.className='mapper-caution';caution.textContent=info.caution;
    nodes.push(caution);
  }
  if(info.id!=='auto'&&engine==='v32-mini'){
    const tip=document.createElement('div');tip.className='mapper-tip-row';
    const text=document.createElement('span');text.textContent='搭配 V32 旗舰版 风格还原更佳';
    const btn=document.createElement('button');btn.type='button';btn.className='secondary';btn.textContent='切到旗舰版';
    btn.disabled=busy;
    btn.onclick=()=>{
      if(prefix==='v32'){$('singleEngine').value='v32';singleEngineTouched=true;updateSingleEngineControls();}
      else{$('batchEngine').value='v32';batchEngineTouched=true;updateAnalysisControls();}
    };
    tip.append(text,btn);
    nodes.push(tip);
  }
  card.replaceChildren(...nodes);
}
function updateWorkflowGuide(){
  const batch=batchWorkflowSelected();
  document.body.classList.toggle('workflow-batch',batch);
  const v32Active=!batch&&isV32Engine($('singleEngine')?.value)&&$('mode')?.value!=='remap';
  document.body.classList.toggle('engine-v32',v32Active);
  const s1=$('guideStep1'),s2=$('guideStep2'),s3=$('guideStep3'),s4=$('guideStep4'),hint=$('guideHint');
  if(!s1||!s2||!s3||!s4||!hint)return;
  const setLabels=(labels)=>[s1,s2,s3,s4].forEach((el,idx)=>{const span=el.querySelector('span');if(span)span.textContent=labels[idx];});
  const setActive=(activeIdx)=>{
    [s1,s2,s3,s4].forEach((el,idx)=>{
      el.classList.toggle('done',idx<activeIdx);
      el.classList.toggle('active',idx===activeIdx);
    });
  };
  if(batch){
    const sculpturalBatch=$('batchEngine')?.value==='sculptural';
    setLabels(['选 2–20 首歌','批量采音','统一风格出谱','下载合集 .osz']);
    const picked=$('batchFiles')?.files?.length||0;
    const ready=batchReadyItems().length;
    const generated=(batchPhase==='generation'?batchSnapshot?.items||[]:[]).filter(item=>item.status==='done'&&batchProjectId(item)&&batchCandidateIds(item).length).length;
    if(generated>0){setActive(3);hint.textContent=`已完成 ${generated} 首！可直接点「下载合集包（单个 .osz）」或逐首下载。`;}
    else if(ready>0){setActive(2);hint.textContent=`已完成 ${ready} 首采音！在左侧选择键数与${sculpturalBatch?'全曲构型风格':'V32 编排风格'}，再生成整批。`;}
    else if(picked>=2){setActive(1);hint.textContent=sculpturalBatch
      ?`已选 ${picked} 首歌！点击「导入并开始批量完整采音」，再选择华语放手或高难构型。`
      :`已选 ${picked} 首歌！点击「导入并开始批量极速测拍线」自动识别每首 BPM。`;}
    else{setActive(0);hint.textContent='批量模式：选择 2–20 首歌、生成方式与统一风格，可同时勾选多个键数。';}
    return;
  }
  setLabels(['导入歌曲','一键测拍线','选风格出谱','下载 .osz']);
  const hasProject=!!state;
  const isRemap=$('mode')?.value==='remap';
  const hasAnalysis=!!state?.analysis;
  const hasVariant=!!variant();
  if(!hasProject){
    setActive(0);
    hint.textContent='第一步：在左侧拖入一首歌曲（MP3 / WAV / FLAC），或直接点中央「选择歌曲文件开始」。';
  }else if(!isRemap&&!hasAnalysis){
    setActive(1);
    hint.textContent=$('singleEngine').value==='sculptural'
      ?'第二步：点击左侧「运行完整采音（全曲构型）」，完成后即可选择构型风格生成。'
      :'第二步：点击左侧「V32 极速测拍线」（1–2 秒完成），或直接填好 BPM / Offset。';
  }else if(!hasVariant){
    setActive(2);
    hint.textContent=isRemap
      ?'第三步：在右侧选好目标键数与布局，点「严格重新定轨」即可保持原谱时间转键。'
      :$('singleEngine').value==='sculptural'
        ?'第三步：选择全曲构型风格，点击「生成全曲构型谱面」；该路线需要完整采音。'
        :'第三步：选择曲风与 V32 编排方式，再点「生成 V32 谱面」。';
  }else{
    setActive(3);
    hint.textContent='谱面已生成！可在上方试听预览，满意后点绿色「下载 .osz」直接拖进 osu! 开打。';
  }
  const emptyTitle=$('emptyTitle'),emptyDesc=$('emptyDesc'),emptyBtn=$('emptyPickBtn');
  if(emptyTitle&&emptyDesc&&emptyBtn){
    if(!hasProject){
      emptyTitle.textContent='三步做出可玩的 6–10K 谱面';
      emptyDesc.textContent='导入 MP3 / WAV / FLAC 音频，1 秒测出拍线，选一位大神谱师风格即可一键出谱。';
      emptyBtn.textContent='选择歌曲文件开始';
      emptyBtn.classList.remove('hidden');
    }else if(!isRemap&&!hasAnalysis){
      emptyTitle.textContent=`已导入「${state.title||'当前歌曲'}」`;
      emptyDesc.textContent='下一步：点击左侧「V32 极速测拍线」自动识别 BPM 与 Offset，即可前往右侧出谱。';
      emptyBtn.classList.add('hidden');
    }else{
      emptyTitle.textContent='拍线已就绪，去右侧一键出谱！';
      emptyDesc.textContent='在右侧挑好目标键数与大神谱师风格（推荐 Mochineko / Syrion-），点击生成即可预览与导出 .osz。';
      emptyBtn.classList.add('hidden');
    }
  }
}
function loraCompatibility(path,engine){
  if(!path||engine==='traditional')return null;
  const item=localLoras.find(candidate=>candidate.path===path);
  const checked=customLoraChecks.get(path);
  if(!item&&pendingLoraChecks.has(path))return {unknown:true,message:'正在核验自定义 LoRA 的训练底座。'};
  if(!item&&!checked)return {unknown:true,message:`自定义 LoRA 尚未核验底座：${path}。请先点击「验证 LoRA 底座」。`};
  if(!item&&checked.error)return {unknown:true,message:checked.error};
  const base=typeof (item?.base_model||checked?.base_model)==='string'?(item?.base_model||checked?.base_model).toLowerCase():'';
  if(!base)return {unknown:true,message:`无法读取所选 LoRA 的训练底座（${item?.label||path}）。请刷新 LoRA 列表并选择带有 lora-manifest.json 的适配器。`};
  if(base!==engine)return {mismatch:true,message:`LoRA 底座为 ${base}，当前选择 ${engine}；请更换匹配的模型或 LoRA。`};
  return null;
}
async function verifyCustomLora(inputId,engineId,refresh){
  const path=$(inputId).value.trim(),engine=$(engineId).value;
  if(!path||engine==='traditional')return;
  pendingLoraChecks.add(path);refresh();
  try{
    const result=await api('/api/v32/lora-check',{path,model_variant:engine});
    customLoraChecks.set(path,{base_model:result.base_model});
  }catch(error){customLoraChecks.set(path,{error:error.message});}
  finally{pendingLoraChecks.delete(path);refresh();}
}
function selectedSingleLora(){return $('v32LoraPath').value.trim()||$('v32LoraSelect').value||'';}
function selectedBatchLora(){return $('batchLoraPath').value.trim()||$('batchLora').value||'';}
function singleLoraIssue(engine=$('singleEngine').value){return isV32Engine(engine)?loraCompatibility(selectedSingleLora(),engine):null;}
function batchLoraIssue(engine=$('batchEngine').value){return isV32Engine(engine)?loraCompatibility(selectedBatchLora(),engine):null;}
function updatePresetSummary(prefix='single'){
  const id=prefix==='single'?'preset':'batchPreset';
  const output=$(prefix==='single'?'singlePresetSummary':'batchPresetSummary');
  if(output)output.textContent=PRESET_DESCRIPTIONS[$(id)?.value]||'';
}
function setDifficultyRange(input, sculptural){
  input.min=sculptural?'1.5':'0';
  input.max=sculptural?'12':'15';
  if(!sculptural)return;
  const value=Number(input.value);
  if(Number.isFinite(value))input.value=String(Math.min(12,Math.max(1.5,value)));
}
function syncKeysetTargets(name,active){
  const selected=checkedKeysets(name);
  if(!selected.length){const fallback=document.querySelector(`[name="${name}"][value="${active}"]`);if(fallback)fallback.checked=true;}
  const current=checkedKeysets(name);
  return current.length?current:[active];
}
function options(el,items){el.replaceChildren(...items.map(([value,text])=>{const o=document.createElement('option');o.value=value;o.textContent=text;return o;}));}
function showTempoChoices(){options($('tempoCandidates'),[['','选择其他节拍解释…'],...tempoChoices.map((c,i)=>[i,`${c.precision_suggestion?'精确候选 · ':''}${c.bpm} BPM · 偏移 ${c.offset} ms · 匹配 ${(c.coverage*100).toFixed(0)}%${c.precision_suggestion?` · 取整漂移约 ${c.rounding_drift_ms}ms`:''}`])]);}
function variant(){return state&&state.active>=0?state.variants[state.active]:null;}
function batchWorkflowSelected(){return document.querySelector('[data-work-mode="batch"]')?.getAttribute('aria-selected')==='true';}
function fastTimingOnly(analysis=state?.analysis){return analysis?.fast_timing_only===true;}
function setV32OnlyOptionVisibility(id,visible){
  const control=$(id);if(!control)return;
  const wrapper=control.closest('label')||control.parentElement;
  wrapper?.classList.toggle('hidden',!visible);
  control.disabled=busy||!visible;
}
function positiveDescriptors(prefix){
  const result=[];
  for(const [id,descriptor] of [
    ['PositiveRepetition','expression/repetition'],
    ['PositiveClean','style/clean'],
    ['PositiveProgression','expression/progression'],
  ])if($(`${prefix}${id}`)?.checked)result.push(descriptor);
  if($(`${prefix}Symmetrical`)?.checked)result.push('style/symmetrical');
  return result;
}
function v32UiOptions(prefix){
  const single=prefix==='v32';
  const keyStyle=$(`${prefix}KeyStyle`)?.value||'auto';
  const mapperStyle=$(`${prefix}MapperStyle`)?.value||'auto';
  const patternComposerMode=$(`${prefix}PatternComposerMode`)?.value||'ranked_composer';
  const hasSelectedLora=single
    ?isV32Engine($('singleEngine').value)&&!!selectedSingleLora()&&!singleLoraIssue()
    :isV32Engine($('batchEngine').value)&&!!selectedBatchLora()&&!batchLoraIssue();
  return {
    timing_source:$(`${prefix}TimingSource`)?.value||'local_timing',
    timeshift_bias:Number($(`${prefix}TimeshiftBias`)?.value??0.4),
    vocal_boost_mode:$(`${prefix}VocalBoostMode`)?.value||'demucs',
    vocal_gap_fill:$(`${prefix}VocalGapFill`)?.checked??true,
    pattern_composer_mode:patternComposerMode,
    ranked_polish_mode:{ranked_composer:'balanced',release_composer:'release_focus',sculptural_composer:'release_focus',sculptural_legato:'release_focus',sculptural_peak:'balanced',tourney_release:'release_focus',v32_raw:'off'}[patternComposerMode]||'balanced',
    auto_kiai:$(`${prefix}AutoKiai`)?.checked??true,
    mapper_style:mapperStyle,
    key_style:keyStyle,
    cfg_scale:effectiveV32Cfg(prefix,keyStyle,mapperStyle),
    positive_descriptors:positiveDescriptors(prefix),
    force_lora_descriptors:hasSelectedLora&&!!$(`${prefix}ForceLoraDescriptors`)?.checked,
    symmetrical:!!$(`${prefix}Symmetrical`)?.checked,
    negative_filters_enabled:$(`${prefix}SafetyFilters`)?.checked??false,
    star_lock_enabled:$(single?'starLockEnabled':'batchStarLockEnabled')?.checked??true,
    paragraph_guard_enabled:$(single?'paragraphGuardEnabled':'batchParagraphGuardEnabled')?.checked??true,
  };
}
function renderSingleTimingSource(){
  const source=$('v32TimingSource'),confirmed=$('timingConfirmed');
  const isV32=isV32Engine($('singleEngine').value);
  const unstable=state?.analysis?.tempo?.stable===false;
  $('v32TimingHint').classList.toggle('hidden',!isV32||source.value!=='local_timing'||!unstable);
  const showConfirmation=!isV32||(source.value==='local_timing'&&unstable);
  confirmed.closest('label')?.classList.toggle('hidden',!showConfirmation);
  $('timingConfirmText').textContent=isV32
    ?'允许 V32 按当前 BPM / Offset 继续（自动 Timing 不稳定）'
    :'我已试听并确认当前拍线';
}
function effectiveV32Cfg(prefix,keyStyle,mapperStyle=$(`${prefix}MapperStyle`)?.value||'auto'){
  const id=prefix==='v32'?'v32CfgScale':'batchCfgScale';
  const touched=prefix==='v32'?singleCfgTouched:batchCfgTouched;
  if(touched)return Number($(id).value);
  if(mapperStyle&&mapperStyle!=='auto')return mapperStyleInfo(mapperStyle).recommended_cfg??1.3;
  return keyStyle==='auto'?1.0:1.5;
}
function syncV32CfgDefault(prefix){
  const touched=prefix==='v32'?singleCfgTouched:batchCfgTouched;
  if(touched)return;
  const keyStyle=$(`${prefix}KeyStyle`)?.value||'auto';
  const mapperStyle=$(`${prefix}MapperStyle`)?.value||'auto';
  $(`${prefix}CfgScale`).value=effectiveV32Cfg(prefix,keyStyle,mapperStyle).toFixed(1);
}
function candidateExportUrl(kind,v){
  return `/api/projects/${state.id}/export/${kind}?candidate_id=${encodeURIComponent(v?.candidate_id||'')}`;
}
function duration(){return Math.max(state?.analysis?.duration||0,Number.isFinite(audio.duration)?audio.duration:0,displayed.reduce((m,n)=>Math.max(m,n.end/1000),0),(state?.input_notes||[]).reduce((m,n)=>Math.max(m,n.end/1000),0));}
function currentTime(){return audio.src&&audio.readyState>=audio.HAVE_METADATA&&Number.isFinite(audio.currentTime)?audio.currentTime:manualTime;}
function cancelAuditionPlayback(){
  auditionRequest++;$('auditionAudio').pause();$('auditionAudio').removeAttribute('src');
  if(auditionUrl){URL.revokeObjectURL(auditionUrl);auditionUrl=null;}
}
function playbackSeparation(){
  const candidate=variant();
  if(view==='chart'&&candidate?.mode==='audio')return candidate.source_separation?.separation||null;
  return state?.analysis?.separation||null;
}
function playbackSourceIdentity(){
  const candidate=variant();
  if(view==='chart'&&candidate?.mode==='audio')
    return candidate.source_separation?.identity||'';
  return playbackSeparation()?.playback_identity||'';
}
function playbackVoices(separation,identity){
  if(!separation||!identity)return [];
  const voices=separation.source==='provided'?(separation.voices||[]):
    (separation.profile==='six'?['drums','bass','vocals','other','guitar','piano']:
      separation.profile==='four-piano'?['drums','piano','vocals','other']:['drums','bass','vocals','other']);
  return voices.filter(voice=>separation.source==='provided'
    ?!!separation.decoded_files?.[voice]?.wav_sha256
    :separation.review_audio_identity===identity&&!!separation.review_audio_files?.[voice]);
}
function updateVoiceOptions(reset=false){
  const separation=playbackSeparation();
  const voices=playbackVoices(separation,playbackSourceIdentity());
  const selected=reset?'mix':$('voice').value;
  const names={drums:'鼓 / 打击',bass:'贝斯',vocals:'人声',other:'其余伴奏',guitar:'吉他',piano:'钢琴'};
  options($('voice'),[['mix','全部声部'],...voices.map(voice=>[voice,names[voice]||voice])]);
  $('voice').value=voices.includes(selected)?selected:'mix';$('voice').disabled=!voices.length;
}
function playbackSourceUrl(){
  const voice=$('voice').value||'mix';
  if(voice!=='mix')return `/api/projects/${state.id}/stem/${voice}?context=${view}&source_identity=${encodeURIComponent(playbackSourceIdentity())}`;
  return `/api/projects/${state.id}/audio?audio=${encodeURIComponent(state.audio||'')}&revision=${state.analysis?.revision||0}&elapsed=${state.analysis?.elapsed_seconds||0}`;
}
function updateAudioStatus(){
  if(!state)return;
  const warnings=[];
  if(state.mode==='remap'&&state.original&&!state.audio)
    warnings.push('此难度引用的音频未导入。请重新导入此 .osu 文件和对应音频；不会自动借用其他难度的音轨。');
  if(view==='chart'&&variant()?.mode==='audio'&&!variant()?.source_separation)
    warnings.push('此旧候选未保存声轨来源；声部试听和波形核证已停用。切到「采音证据」可试听当前分析，或重新生成候选。');
  $('audioStatus').textContent=warnings.join(' ');
  $('audioStatus').classList.toggle('hidden',!warnings.length);
}
function setPlaybackSource(resetTime=false){
  const src=state?.audio?playbackSourceUrl():null;
  if(src&&audio.getAttribute('src')===src)return;
  const wasPlaying=!audio.paused;
  manualTime=resetTime?0:currentTime();
  const request=++playbackSourceRequest;
  if(playbackMetadataHandler)audio.removeEventListener('loadedmetadata',playbackMetadataHandler);
  playbackMetadataHandler=null;
  audio.pause();
  if(!src){audio.removeAttribute('src');audio.load();return;}
  playbackMetadataHandler=()=>{
    if(request!==playbackSourceRequest||audio.getAttribute('src')!==src)return;
    playbackMetadataHandler=null;
    audio.currentTime=Math.min(manualTime,audio.duration||manualTime);draw();
  };
  audio.addEventListener('loadedmetadata',playbackMetadataHandler,{once:true});
  audio.src=src;audio.load();
  // Let a later native pause cancel playback while this source is loading.
  if(wasPlaying)audio.play().catch(error=>{
    if(request===playbackSourceRequest&&error.name!=='AbortError')msg('音频播放失败：'+error.message,true);
  });
}
// Keep inferred clocks aligned with the server default; explicit edits use chartOffset.
function generationOrigin(candidate){
  let current=candidate;const visited=new Set();
  while(current&&typeof current==='object'){
    const kind=current.generation_origin?.kind;
    if(kind==='regional_generation')return 'regional';
    if(kind==='full_song_generation')return 'full_song';
    if(current.region!=null||current.selection?.scope==='regional_output')return 'regional';
    if(kind==='unknown')return 'unknown';
    const edits=current.edits;
    if(edits===undefined||edits===null||Array.isArray(edits)&&!edits.length)return 'full_song';
    if(!Array.isArray(edits))return 'unknown';
    const parentCreated=edits.at(-1)?.parent_created;
    if(!isCreatedKey(parentCreated)||visited.has(parentCreated))return 'unknown';
    visited.add(parentCreated);
    const parents=(state?.variants||[]).filter(item=>isCreatedKey(item.created)&&item.created===parentCreated);
    if(parents.length!==1)return 'unknown';
    current=parents[0];
  }
  return 'unknown';
}
function isCreatedKey(value){return typeof value==='string'||typeof value==='number'&&Number.isFinite(value);}
function loadState(s,{newAudioProject=false}={}){
  projectLoadRequest++;const changed=state?.id!==s.id||state?.original!==s.original,previousCandidateId=variant()?.candidate_id;cancelAuditionPlayback();cueClock.reset();state=s;
  if(changed||previousCandidateId!==variant()?.candidate_id)timingClockTouched=false;
  if(changed){singleMultiCandidateIds=[];$('exportMultiOsz').classList.add('hidden');$('exportMultiOsz').disabled=true;}
  setSettings(newAudioProject&&s.mode==='audio'&&(!Array.isArray(s.variants)||s.variants.length===0)
    ?{...s.settings,...GENERATION_PRESETS.hybrid_adaptive}
    :s.settings);
  $('projectTitle').textContent=s.title;$('projectSub').textContent=s.mode==='remap'?`已导入 ${s.input_keys}K 原谱 · ${s.input_notes.length} 个物件`:'本地音频项目 · 核对拍线后，在右侧选谱师风格一键出谱';updateMetadataControls();
  $('mode').value=s.mode;
  if(s.mode==='remap')$('singleEngine').value='traditional';
  updateSingleEngineControls();
  options($('charts'),s.charts.map(c=>[c.path,c.label]));$('charts').classList.toggle('hidden',!s.charts.length);$('charts').value=s.original||'';
  const v=variant();if(v)$('mode').value=v.mode;if(s.analysis&&$('analysisEngine'))$('analysisEngine').value='fast_timing';updateVoiceOptions(true);
  $('candidateLora').classList.toggle('hidden',!v?.report?.v32);
  $('candidateLora').textContent=v?.report?.v32?candidateLora(v):'';
  lastClockShift=v?.audio_shift_ms??s.audio_shift_ms??(s.analysis?0:22.5);$('audioShift').value=lastClockShift;
  const preciseClock=!v?preferredPrecisionClock(s.analysis):null;
  const tempo=v||(preciseClock?{...s.analysis.tempo,...preciseClock}:s.analysis?.tempo);$('bpm').value=tempo?.bpm??120;$('offset').value=autoChartOffset((tempo?.offset??0)-(v||!s.analysis?0:clockShift()));
  clockAnchor=!v&&s.analysis?(preciseClock?.offset??s.analysis.tempo.offset):Number($('offset').value)+clockShift();
  if(changed)$('auditionOffset').value=$('offset').value;
  $('timingConfirmed').checked=!!v?.timing_confirmed;
  if(changed||previousCandidateId!==v?.candidate_id){
    $('v32TimingSource').value=v?.timing_source==='v32_super'?'v32_super':'local_timing';
  }
  $('division').value=divisionTouched?(tempo?.division||$('division').value):$('singleEngine').value==='traditional'?(tempo?.division||4):12;
  tempoChoices=[...(s.analysis?.tempo?.candidates||[]),...(s.analysis?.tempo?.precise_candidates||[])].map(c=>({...c,audio_offset:c.offset,offset:autoChartOffset(c.offset-clockShift())}));showTempoChoices();
  if(preciseClock){const selected=tempoChoices.findIndex(candidate=>candidate.precision_suggestion&&Math.abs(Number(candidate.bpm)-Number(preciseClock.bpm))<.001&&Math.abs(Number(candidate.audio_offset)-Number(preciseClock.offset))<.01);if(selected>=0)$('tempoCandidates').value=String(selected);}
  renderOriginalTempoNote();clearTimingDiagnostics();
  if(v?.timing_diagnostics)showTimingDiagnostics(v.timing_diagnostics);
  else if(v?.mode==='audio')$('timingReport').textContent='当前拍线尚未检查；旧候选未记录完整诊断，请重新检查整曲。';
  renderTimingLocations();
  if($('planText'))$('planText').textContent=s.plan?.explanation||'';
  const ref=s.reference_style;if($('referenceStyleInfo'))$('referenceStyleInfo').textContent=ref?`${ref.title} · ${ref.keys}K · LN ${(ref.ln_ratio*100).toFixed(1)}% · 中位长度 ${ref.ln_duration_ms['50']||0} ms · 峰值 ${ref.peak_nps} 物件/秒。${ref.warnings.join(' ')} ${ref.notice}`:'不复制原谱音符或时间，也不保证相同手感。';
  options($('variants'),s.variants.length?s.variants.map((v,i)=>{const origin=generationOrigin(v),mapper=v.report?.v32?.mapper_style,mapperTag=mapper&&mapper!=='auto'?` · ${mapperStyleInfo(mapper).label?.split('·')[0]?.trim()||mapper}`:'',lora=v.report?.v32?(v.report.v32.lora_loaded?' · LoRA '+(v.report.v32.lora_path?.split(/[\\/]/).filter(Boolean).at(-1)||'已挂载'):' · base（未使用 LoRA）'):'';return [i,`候选 ${i+1} · ${v.settings.keys}K${mapperTag} · seed ${v.settings.seed} · ${v.notes.length} 物件${lora}${v.region?' · 局部':origin==='regional'?' · 编辑自局部候选':origin==='unknown'?' · 来源未知':''}${v.edits?.length?' · 已修正 '+v.edits.length+' 次':''}`];}):[['','尚未生成']]);$('variants').value=s.active;
  setPlaybackSource(changed);updateAudioStatus();
  $('exportOsz').title=s.audio?'':'请导入配套音频后导出谱包';
  $('metadataEditor').classList.toggle('hidden',!s);
  if(s)loadMetadata(s.id);
  const report=v?.report;const vals=report?[report.notes,`${(report.ln_ratio*100).toFixed(1)}%`,report.max_held,`${(report.longest_ln_ms/1000).toFixed(2)}s`]:['—','—','—','—'];document.querySelectorAll('.metrics strong').forEach((e,i)=>e.textContent=vals[i]);
  selected=null;$('inspector').textContent='点击音符查看起止时间与来源。';window.resetWaveDetail?.();setMode();updateGridStatus();window.renderReview?.();window.renderLNDesign?.();window.renderNoteEditor?.();window.renderRecommendations?.();window.renderStructure?.();window.renderProvidedStems?.();window.renderPianoDetector?.();window.renderInstrumentDetector?.();window.renderGuitarDetector?.();draw();updateChartPreview();updateWorkflowGuide();refreshRecent();
}
function updateGridStatus(){
  const v=variant(),audioMode=v?.mode==='audio';
  const candidateLayout=v?.settings.key_layout||DEFAULT_KEY_LAYOUT[v?.settings.keys];
  const keyMismatch=!!v&&(keys!==v.settings.keys||$('keyLayout').value!==candidateLayout);
  const settingsMismatch=!!v&&candidateSettingsMismatch(v);
  const mismatch=audioMode&&(['bpm','offset','division'].some(k=>Number($(k).value)!==v[k])||clockShift()!==(v.audio_shift_ms||0));
  const stale=audioMode&&(v.timing_revision||0)<3;
  const g=v?.report?.grid;
  const diagnosis=$('exportJson'),hasDiagnosis=!!(v||state?.analysis);
  diagnosis.classList.toggle('disabled',!hasDiagnosis);if(hasDiagnosis)diagnosis.href=candidateExportUrl('json',v);else diagnosis.removeAttribute('href');
  const draftStatus=$('candidateDraftStatus'),actualLn=v?.report?.ln,actualRatio=v?.report?.ln_ratio;
  const presetLabel=$('preset').selectedOptions[0]?.textContent||'自定义';
  draftStatus.classList.toggle('hidden',!settingsMismatch);
  draftStatus.textContent=settingsMismatch
    ?`当前候选实际含 ${actualLn??'未知'} 个 LN${Number.isFinite(actualRatio)?`（${(actualRatio*100).toFixed(1)}%）`:''}。当前「${presetLabel}」只用于下一次生成；请重新生成后导出。`
    :'';
  $('gridReport').textContent=keyMismatch?(keys!==v.settings.keys?`目标为 ${keys}K，当前预览仍是 ${v.settings.keys}K 候选`:`目标键型 ${$('keyLayout').value} 与当前预览键型 ${candidateLayout} 不同`)+'；请重新生成后导出。':settingsMismatch?'生成预设或参数与当前候选不同；当前候选未自动修改。请重新生成后导出。':stale?'旧版候选：请重新分析并生成整谱，才能导出。':mismatch?'当前 BPM / Offset / 细分与预览候选不同，请重新生成后导出。':g?`落线检查：${g.endpoints-g.off_grid} / ${g.endpoints} 个短键起点与 LN 起止在网格上；最大舍入误差 ${g.max_error_ms} ms。落线检查不判断采音是否正确。`:'';
  ['exportOsu','exportOsz'].forEach(id=>{const a=$(id),blocked=!v||v.report?.valid===false||stale||mismatch||keyMismatch||settingsMismatch||(id==='exportOsz'&&!state?.audio);a.classList.toggle('disabled',blocked);if(blocked)a.removeAttribute('href');else a.href=candidateExportUrl(id==='exportOsz'?'osz':'osu',v);});
}
function updateChartPreview(){
  const root=$('chartPreviewHost');if(!root||!previewController)return;
  const v=variant(),notes=v?.notes||state?.input_notes||[];
  const stats={
    objects:v?.report?.notes??notes.length,
    ln_ratio:v?.report?.ln_ratio,
    peak_held:v?.report?.max_held,
    hold_notes:v?.report?.ln,
    torosu:v?.report?.v32?.torosu||v?.report?.torosu||v?.selection?.torosu||{},
  };
  previewController.setChart({
    notes:notes.map(note=>({start_ms:note.start,end_ms:note.end,lane:note.lane,is_hold:note.hold||note.end>note.start})),
    keys:v?.settings?.keys||state?.input_keys||keys,
    bpm:v?.bpm||120,offset:v?.offset||0,division:v?.division||4,meter:v?.meter||4,stats,
  });
}
function v32StatusText(engine){
  if(!engine)return 'V32 引擎状态尚未报告。';
  if(typeof engine==='string')return engine;
  const device=engine.device||{},deviceType=typeof device==='string'?device:device.type||'未知';
  const deviceParts=[deviceType.toUpperCase()];
  if(device.name)deviceParts.push(device.name);
  if(device.memory_gib!==undefined&&device.memory_gib!==null&&Number.isFinite(Number(device.memory_gib)))deviceParts.push(`${Number(device.memory_gib)} GiB`);
  if(device.precision)deviceParts.push(device.precision);
  if(device.fast_decoder_loop)deviceParts.push('fast decoder');
  const modelText=key=>{
    const model=engine.models?.[key];
    if(!model)return '未报告';
    const ready=typeof model==='object'?model.ready:model;
    const revision=typeof model==='object'&&model.revision?` · ${String(model.revision).slice(0,12)}`:'';
    return `${ready?'已就绪':'待下载'}${revision}`;
  };
  const lora=engine.lora||{};
  const loraText=lora.loaded?`已加载${lora.path?` · ${lora.path}`:''}`:'未加载';
  return [
    `设备：${deviceParts.filter(Boolean).join(' · ')}`,
    `引擎：${engine.available?'可用':'不可用'} · 源码 ${engine.source_available?'就绪':'缺失'} · 运行时 ${engine.runtime_available?'就绪':'缺失'}${engine.device_override_error?` · ${engine.device_override_error}`:''}`,
    `权重：V32 ${modelText('v32')} · V32-mini ${modelText('v32-mini')}`,
    `LN RMS：${engine.separation_available===false?'使用原混音 RMS fallback（轻量工作台）':'使用六声部分轨 RMS'}`,
    `LoRA：${loraText}`,
  ].join('\n');
}
function updateV32Outputs(){
  $('v32HoldRatioOut').textContent=`${Math.round(Number($('v32HoldRatio').value)*100)}%`;
  $('v32TemperatureOut').textContent=Number($('v32Temperature').value).toFixed(1);
  updateTimeshiftBiasOutput('v32');
}
function updateTimeshiftBiasOutput(prefix){
  const input=$(`${prefix}TimeshiftBias`),output=$(`${prefix}TimeshiftBiasOut`);
  if(!input||!output)return;
  const value=Number(input.value);
  output.textContent=`${value>0?'+':''}${value.toFixed(1)}`;
}
async function refreshRecent(){
  const status=await api('/api/status'),profiles=status.separator?.profiles||{};
  try{
    const registry=await api('/api/presets');
    for(const item of registry.items||[])if(item?.id&&item.settings){
      GENERATION_PRESETS[item.id]=item.settings;
      if(item.v32?.hold_note_ratio!==undefined)PRESET_V32_HOLD[item.id]=item.v32.hold_note_ratio;
      if(item.torosu?.density)PRESET_TOROSU_DEFAULTS[item.id]=item.torosu.density;
    }
  }catch(_error){}
  separatorAvailable=!!status.separator?.available;
  const pianoFourAvailable=!!profiles['four-piano']?.available;
  if($('analysisEngine'))$('analysisEngine').value='fast_timing';
  if($('separationStatus'))$('separationStatus').textContent='当前为纯 V32 工作台：极速拍线分析 BPM / Offset，分轨由 V32 人声凸显按需完成。';
  window.updatePianoStatus?.(status.piano);window.updateInstrumentStatus?.(status.instruments);window.updateGuitarStatus?.(status.guitar);
  options($('recent'),[['','打开已保存项目…'],...(status.projects||[]).map(p=>[p.id,p.title])]);
  if(state)$('recent').value=state.id;
  mapperInstallAvailable=false;mapperGenerateAvailable=false;
  v32EngineStatus=status.engine?.v32_engine??status.v32_engine??null;
  v32GenerateAvailable=!!v32EngineStatus?.available;
  syncMapperStyleOptions(v32EngineStatus?.mapper_styles);
  if(!singleEngineTouched){
    $('singleEngine').value='v32-mini';
    updateSingleEngineControls();
  }
  if(!batchEngineTouched)$('batchEngine').value='v32-mini';
  updateAnalysisControls();
  updateBatchControls();
  $('v32Status').textContent=v32StatusText(v32EngineStatus);
  const device=v32EngineStatus?.device||{},deviceType=typeof device==='string'?device:device.type;
  $('hardwareStatus').textContent=deviceType==='cuda'?`CUDA GPU 加速 · ${device.name||'NVIDIA'}`:'纯 CPU 模式';
  $('v32ReadyStatus').textContent=v32EngineStatus?.available
    ?`V32 就绪 · ${v32EngineStatus.models?.['v32-mini']?.ready?'mini 权重已缓存':'首次生成下载权重'}${v32EngineStatus.separation_available===false?' · 混音 RMS fallback':''}`
    :`V32 ${v32EngineStatus?.runtime_available?'环境待配置':'未就绪'}`;
  $('torosuReadyStatus').textContent=status.torosu?.ready?'Torosu 已就绪':'Torosu 未就绪';
  const v32CanInstall=!!v32EngineStatus?.install_available&&(!v32EngineStatus?.runtime_available||v32EngineStatus?.runtime_needs_cuda);
  $('v32Install').classList.toggle('hidden',!v32CanInstall);
  $('v32Install').textContent=v32EngineStatus?.runtime_needs_cuda?'配置 NVIDIA CUDA 环境':'准备 V32 运行环境';
  $('v32Install').disabled=busy||!v32CanInstall;
  $('v32MirrorOption').classList.toggle('hidden',!v32CanInstall);
  $('v32UseMirrors').disabled=busy||!v32CanInstall;
  $('headerV32Install').classList.toggle('hidden',!v32CanInstall);
  $('headerV32Install').disabled=busy||!v32CanInstall;
  $('priorStatus').textContent=status.pattern_prior?.available?`通过验证的键数：${status.pattern_prior.keys.map(k=>k+'K').join(' / ')}。仅提供定轨软偏好；未通过的键数自动忽略。`:'当前未加载经过验证的键型先验。';
  const loraResponse=await api('/api/loras').catch(()=>({items:[]}));
  setLocalLoraOptions(loraResponse.items||[]);
  await refreshBatchHistory();
}
function setMode(){const remap=$('mode').value==='remap';$('musical').classList.toggle('hidden',remap);$('strictHint').classList.toggle('hidden',!remap);$('singleKeysetPicker').classList.toggle('hidden',remap);if(remap){$('exportMultiOsz').classList.add('hidden');$('exportMultiOsz').disabled=true;}$('bpm').disabled=remap||busy;$('offset').disabled=remap||busy;['tempoCandidates','halfBpm','doubleBpm','division','timingConfirmed','checkTiming','refitTiming','referenceTiming','applyTiming','audioShift','waveAlign','auditionOffset','auditionB','auditionApply'].forEach(id=>$(id).disabled=remap||busy);$('auditionA').textContent=remap?'试听原谱拍线':'试听当前拍线 A';$('generate').firstChild.textContent=remap?'严格重新定轨 ':'生成候选谱面 ';updateGenerationButtons();}
function updateGenerationButtons(){
  const blocked=busy||!state,remap=$('mode').value==='remap';
  const engine=$('singleEngine').value,issue=singleLoraIssue(engine),customPath=$('v32LoraPath').value.trim();
  const v32Selected=isV32Engine(engine),sculpturalSelected=engine==='sculptural';
  const showV32Setup=v32Selected||(!remap&&engine==='traditional'&&!v32GenerateAvailable&&!!v32EngineStatus?.install_available);
  const needsFullAnalysis=!remap&&!v32Selected&&(!state?.analysis||fastTimingOnly());
  const needsV32TimingConfirmation=!remap&&v32Selected&&$('v32TimingSource').value==='local_timing'
    &&state?.analysis?.tempo?.stable===false&&!$('timingConfirmed').checked;
  $('generate').firstChild.textContent=remap?'严格重新定轨 ':sculpturalSelected?'生成全曲构型谱面 ':v32Selected?'生成 V32 谱面 ':'生成候选谱面 ';
  $('v32Panel').classList.toggle('hidden',!showV32Setup);
  $('sculpturalControls').classList.toggle('hidden',!sculpturalSelected||remap);
  $('another').classList.toggle('hidden',sculpturalSelected||remap);
  $('singlePresetField').classList.toggle('hidden',sculpturalSelected);
  $('singlePresetSummary').classList.toggle('hidden',sculpturalSelected);
  $('singleDifficultyField').classList.toggle('hidden',!v32Selected&&!sculpturalSelected||remap);
  updatePresetSummary('single');
  const composerHints={
    release_composer:'该模式向 V32 强调 LN 放手与协同编排。',
    sculptural_legato:'保留 V32 听音与打击时间，丢弃原轨道并按 LN 比例滑块拉长/重塑连绵放手长条。',
    tourney_release:'赛图放手协调（v7）：忠实 V32 采音与句间断条，以 3.5–6b 长轨锁指搭配 0.5–1b 短条齐放门，仅在有空槽节拍补纯长条（不塞假米），双手均衡 6–10K 原生重排（7K 约 2.8–3.6★）。',
    sculptural_peak:'保留 V32 听音与打击时间，丢弃原轨道并按 LN 比例与高难对称构型重排整曲。',
  };
  $('v32ComposerHint').textContent=composerHints[$('v32PatternComposerMode').value]||'V32 保留原生排键，并按音乐段落调整难度与编排。';
  renderSingleTimingSource();
  $('loraEffectiveStatus').classList.toggle('error',!!issue);
  $('loraEffectiveStatus').textContent=issue?.message||(!v32Selected&&selectedSingleLora()
    ?'当前生成方式不使用 V32 LoRA。'
    :selectedSingleLora()?`本次将挂载：${localLoras.find(item=>item.path===selectedSingleLora())?.label||selectedSingleLora()}`:'本次未使用 LoRA（base 模型）');
  const showSingleLoraDescriptorOverride=v32Selected&&!!selectedSingleLora()&&!issue;
  $('v32ForceLoraDescriptors').closest('label')?.classList.toggle('hidden',!showSingleLoraDescriptorOverride);
  $('v32LoraDescriptorHint').classList.toggle('hidden',!showSingleLoraDescriptorOverride);
  $('verifySingleLora').disabled=busy||!customPath||!v32Selected||pendingLoraChecks.has(customPath);
  $('generate').disabled=blocked||(!remap&&!!issue)||needsFullAnalysis||needsV32TimingConfirmation
    ||(!remap&&v32Selected&&!v32GenerateAvailable);
  $('another').disabled=$('generate').disabled;
  $('regenerate').disabled=blocked||!!issue||needsFullAnalysis;
  $('sculpturalStyle').disabled=busy;
  renderMapperStyleCard('v32');
  updateWorkflowGuide();
}
function setLocalLoraOptions(items){
  localLoras=items;
  const selectedV32=$('v32LoraSelect').value,selectedBatch=$('batchLora').value;
  const loraOptions=[['','不挂载 LoRA'],...localLoras.map(item=>[item.path,`${item.label}${item.base_model?` · ${item.base_model}`:''}`])];
  options($('v32LoraSelect'),loraOptions);options($('batchLora'),loraOptions);
  if(loraOptions.some(([value])=>value===selectedV32))$('v32LoraSelect').value=selectedV32;
  if(loraOptions.some(([value])=>value===selectedBatch))$('batchLora').value=selectedBatch;
  updateLoraEffectiveStatus();
  updateBatchControls();
}
async function refreshLocalLoras(){
  const response=await api('/api/loras').catch(()=>({items:[]}));
  setLocalLoraOptions(response.items||[]);
  msg(`已刷新本机 LoRA：${localLoras.length} 个可用候选。`);
}
function updateLoraEffectiveStatus(){
  updateGenerationButtons();
}
function updateMetadataControls(){
  const disabled=busy||!state;
  $('metadataFields').disabled=disabled;
  $('metadataSave').disabled=disabled;
  $('metadataEnrich').disabled=disabled;
}
// A pending recent-project GET must not replace the project being acted on.
function setBusy(value){
  if(value)projectLoadRequest++;
  busy=value;
  ['analyze','generate','another','regenerate','plan','charts','variants','recent','files','batchFiles','batchAnalyze','batchCompleteAnalysis','batchDivision','batchKeyLayout','batchPreset','batchSculpturalStyle','batchSelectAllKeysets','batchSelectDefaultKeyset','batchTorosuDensity','batchTorosuLnMode','batchStrategy','batchTimingSource','batchTimeshiftBias','batchVocalBoostMode','batchVocalGapFill','batchPatternComposerMode','batchAutoKiai','batchDensity','batchEngine','batchDifficulty','batchCfgScale','batchHoldRatio','batchAntiCapsuleMode','batchMotifMode','batchLeakRadar','batchTimingConfirmed','batchGenerate','batchDownloadAll','refreshBatchLoras','verifyBatchLora','clearPlan','engineInstall','engineGenerate','v32Install','v32UseMirrors','v32Model','v32Strategy','v32TimingSource','v32TimeshiftBias','v32VocalBoostMode','v32VocalGapFill','v32PatternComposerMode','v32AutoKiai','v32Density','v32Difficulty','v32CfgScale','v32HoldRatio','v32Temperature','v32LnMode','antiCapsuleMode','motifMode','leakRadar','v32LoraSelect','v32LoraPath','v32ForceLoraDescriptors','batchForceLoraDescriptors','sculpturalStyle','refreshLoras','verifySingleLora','headerV32Install','singleEngine','singleScribe','singleVersionSuffix','referenceStyleFile','mode','preset','lnPreset','focus','layoutEngine','analysisEngine','starLockEnabled','batchStarLockEnabled','paragraphGuardEnabled','batchParagraphGuardEnabled','v32MapperStyle','batchMapperStyle','v32KeyStyle','v32PositiveRepetition','v32PositiveClean','v32PositiveProgression','v32Symmetrical','v32SafetyFilters','batchKeyStyle','batchPositiveRepetition','batchPositiveClean','batchPositiveProgression','batchSymmetrical','batchSafetyFilters',...numbers].forEach(id=>{const control=$(id);if(control)control.disabled=value;});
  if($('engineInstall'))$('engineInstall').disabled=true;if($('engineGenerate'))$('engineGenerate').disabled=true;
  $('v32Install').disabled=value||!v32EngineStatus?.install_available||(
    !!v32EngineStatus?.runtime_available&&!v32EngineStatus?.runtime_needs_cuda
  );
  $('headerV32Install').disabled=value||!v32EngineStatus?.install_available||(
    !!v32EngineStatus?.runtime_available&&!v32EngineStatus?.runtime_needs_cuda
  );
  $('exportMultiOsz').disabled=value||singleMultiCandidateIds.length<2;
  updateGenerationButtons();
  updateMetadataControls();
  document.querySelectorAll('[data-key]').forEach(button=>button.disabled=value);
  document.querySelectorAll('[name="singleKeyset"],[name="batchKeyset"]').forEach(input=>input.disabled=value);
  $('job').classList.toggle('hidden',!value);setMode();window.updateEditorLocks?.();window.lockStructure?.();window.lockProvidedStems?.();window.lockPianoDetector?.();window.lockInstrumentDetector?.();window.lockGuitarDetector?.();
  document.querySelectorAll('[data-recommendation],#recommendationRefresh').forEach(button=>button.disabled=value||!state?.analysis);
  updateBatchAvailability();if(batchSnapshot)renderBatchStatus(batchSnapshot);else updateBatchControls();
}
async function runJob(action,payload,form=false){
  if(!state)throw Error('请先导入素材');if(busy)return;const projectId=state.id;setBusy(true);
  try{const job=await api(`/api/projects/${projectId}/${action}`,payload,form);jobId=job.id;
    while(true){const j=await api('/api/jobs/'+jobId);$('progress').value=j.progress;$('jobText').textContent=j.message;
      if(['done','error','cancelled'].includes(j.status)){if(j.status==='error')throw Error(j.message);if(j.status==='done'){loadState(await api('/api/projects/'+projectId));const v=variant();msg(action==='provided-stems'?'独立声轨已保存。点击分析音频，逐乐器检查采音与音乐分段。':action==='analyze'?fastTimingOnly()?`极速拍线已完成：${state.analysis.tempo?.bpm??'未知'} BPM · ${state.analysis.tempo?.offset??'未知'} ms Offset，耗时 ${state.analysis.elapsed_seconds??'未知'} 秒；未运行 Basic Pitch。`:`已提取 ${state.analysis.candidates.length} 个采音候选。切换「采音证据」试听检查。`:action==='structure'?`已划分 ${state.analysis.structure.segments.length} 个音乐段落，请检查声部表达方案。`:action==='plan'?'编排建议已应用，点击生成即可试谱。':action==='engine-install'?'原模型运行环境已安装。首次生成将自动下载 mania 权重。':action==='v32-install'?'V32 独立运行环境已准备完成；已自动选择 CUDA 或 CPU。':action==='v32-generate'?v?`V32 候选已保存到项目历史（${v.settings?.keys??10}K · ${v.report?.notes??v.notes?.length??0} 个物件）。请检查当前候选并使用 .osu/.osz 导出。`:'V32 任务完成，项目已刷新。':`${v.report.notes} 个物件，${v.report.ln} 个 LN；${v.report.valid?'结构检查通过':`发现 ${v.report.issue_count} 项结构冲突，请先检查`}。${v.selection.message||''}\n编排耗时 ${j.elapsed_seconds??v.elapsed_seconds??'未知'} 秒。${v.selection.feasible_ln_ratio!==undefined?` 可达 LN 比例${v.selection.maximum_proven?'上限':'（已求得）'} ${(v.selection.feasible_ln_ratio*100).toFixed(1)}%。`:''}`);if(j.cleanup_failed)msg($('message').textContent+' '+j.message,true);}else msg(j.message);return j.status;}
      await new Promise(r=>setTimeout(r,550));
    }
  }finally{jobId=null;setBusy(false);}
}
async function runGlobalV32Install(){
  if(busy)return;
  if(!v32EngineStatus?.install_available)throw Error('V32 运行环境当前无需安装。');
  setBusy(true);$('jobText').textContent='正在准备 V32 全局运行环境…';$('progress').value=0;
  try{
    const job=await api('/api/v32/install',{use_mirrors:$('v32UseMirrors').checked});
    jobId=job.id;
    while(true){
      const current=await api('/api/jobs/'+encodeURIComponent(jobId));
      $('progress').value=current.progress;$('jobText').textContent=current.message;
      if(['done','error','cancelled'].includes(current.status)){
        if(current.status==='error')throw Error(current.message);
        await refreshRecent();
        msg(current.status==='done'?'V32 全局运行环境已准备完成；新项目可直接选择 V32。':current.message);
        return current.status;
      }
      await new Promise(resolve=>setTimeout(resolve,550));
    }
  }finally{jobId=null;setBusy(false);}
}
function analysisRequestOptions({batch=false,fullAnalysis=false}={}){
  const selectedGenerator=batch?$('batchEngine').value:$('singleEngine').value;
  const engine='fast_timing';
  const request={settings:settings(),engine,audio_shift_ms:clockShift()};
  if(engine==='fast_timing')return request;
  // Batch analysis always runs fast_timing on the pure V32 workbench.
  return {...request,piano_engine:window.pianoSelection?.()||'general',...(window.instrumentSelection?.()||{instrument_engine:'general',allow_predicted_releases:false}),...(window.guitarSelection?.()||{guitar_engine:'general',allow_guitar_predicted_releases:false})};
}
function updateAnalysisControls(){
  const batch=batchWorkflowSelected();
  const selectedGenerator=batch?$('batchEngine').value:$('singleEngine').value;
  const fast=isV32Engine(selectedGenerator);
  const fastAnalysis=fastTimingOnly();
  document.querySelectorAll('.v32-native-controls').forEach(element=>element.classList.toggle('hidden',!fast));
  for(const id of ['v32MapperStyle','v32KeyStyle','v32PositiveRepetition','v32PositiveClean','v32PositiveProgression','v32Symmetrical','v32SafetyFilters','starLockEnabled','paragraphGuardEnabled'])
    setV32OnlyOptionVisibility(id,fast);
  for(const id of ['batchMapperStyle','batchKeyStyle','batchPositiveRepetition','batchPositiveClean','batchPositiveProgression','batchSymmetrical','batchSafetyFilters','batchStarLockEnabled','batchParagraphGuardEnabled'])
    setV32OnlyOptionVisibility(id,fast);
  $('analysisEngine')?.closest('.field')?.classList.toggle('hidden',true);
  $('separationStatus').classList.toggle('hidden',fast);
  const sculptural=selectedGenerator==='sculptural';
  $('fastTimingNote').textContent=fast
    ?state?.analysis?.tempo?.stable===false
      ?'本地拍线估计有波动；仍可直接生成，也可调整 BPM / Offset 或粘贴参考 Timing。'
      :'仅估计 BPM / Offset 与波形，不运行 Basic Pitch；可按需调整 BPM / Offset 或粘贴参考 Timing。'
    :fastAnalysis
      ?sculptural
        ?state?.analysis?'全曲构型需要完整采音；点「补跑完整采音」后即可生成。':'全曲构型需要完整采音；点「运行完整采音（全曲构型）」后即可生成。'
        :state?.analysis?'当前项目只有极速拍线；传统 CPU 生谱已停用，请补跑完整传统采音后再生成。':'需要先运行完整传统采音，才能使用传统 CPU 生谱。'
      :sculptural?'全曲构型路线将使用完整采音与本机 CPU 编排。':'传统 CPU 将运行完整采音分析（Basic Pitch，可选分轨）。';
  $('analyze').textContent=fast?'V32 极速测拍线':fastAnalysis
    ?sculptural?'补跑完整采音':'补跑完整传统采音'
    :sculptural?'运行完整采音（全曲构型）':'运行完整传统采音';
  $('batchFastTimingNote').textContent=fast
    ?'V32 第一步只估计每首歌的 BPM / Offset 与波形，不运行 Basic Pitch；若拍线不稳定会要求校准或明确确认后才生成。'
    :sculptural?'全曲构型会逐首运行完整采音，再按所选风格生成。':'本地 CPU 会为每首歌运行完整采音。';
  $('batchAnalyze').textContent=fast?'导入并开始批量极速测拍线':'导入并开始批量完整采音';
  $('batchCompleteAnalysis').textContent=sculptural?'为这些歌曲补跑完整采音':'为这些歌曲补跑完整传统采音';
  updateBatchControls();
}
let reconnectingBatch=false;
function setWorkflowMode(mode){
  const batch=mode==='batch';
  document.querySelectorAll('[data-work-mode]').forEach(button=>{
    const active=button.dataset.workMode===mode;
    button.classList.toggle('active',active);button.setAttribute('aria-selected',String(active));
  });
  document.querySelectorAll('[data-single-workflow]').forEach(element=>element.classList.toggle('hidden',batch));
  const panel=document.querySelector('.batch-panel');
  panel.hidden=!batch;
  if(batch)panel.open=true;
  if(!batch)panel.open=false;
  $('batchFiles').disabled=busy;updateAnalysisControls();updateGenerationButtons();updateBatchControls();updateWorkflowGuide();
}
function moveLegacyToolPanels(){return;
  const target=$('legacyDynamicTools'),anchor=$('analysisEngine')?.closest('label');
  if(!target||!anchor)return;
  for(let node=anchor.nextElementSibling;node&&node!==$('analyze');){
    const next=node.nextElementSibling;
    if(node.id==='instrumentDetector'||node.id==='guitarDetector'||node.id==='providedStemsPanel'||
      node.id==='pianoSpecialist'||node.querySelector?.('#pianoSpecialist'))target.append(node);
    node=next;
  }
  const batchDensity=$('batchTraditionalSettings');
  if(batchDensity&&batchDensity.parentElement!==target)target.append(batchDensity);
}
async function loadMetadata(projectId){
  const metadata=await api(`/api/projects/${encodeURIComponent(projectId)}/metadata`);
  if(state?.id!==projectId)return;
  const names={Title:'title',TitleUnicode:'title_unicode',Artist:'artist',ArtistUnicode:'artist_unicode',
    Creator:'creator',Version:'version',Source:'source',Background:'background',Tags:'tags',
    OverallDifficulty:'od',HPDrainRate:'hp'};
  for(const [key,name] of Object.entries(names)){const field=$('metadataForm').elements.namedItem(name);if(field)field.value=metadata[key]??'';}
}
function metadataPayload(){
  const fields=[...$('metadataForm').elements].filter(field=>field.name);
  const keys={title:'Title',title_unicode:'TitleUnicode',artist:'Artist',artist_unicode:'ArtistUnicode',
    creator:'Creator',version:'Version',source:'Source',background:'Background',tags:'Tags',
    od:'OverallDifficulty',hp:'HPDrainRate'};
  return Object.fromEntries(fields.filter(field=>!['od','hp'].includes(field.name)||field.value.trim()!=='')
    .map(field=>[keys[field.name],['od','hp'].includes(field.name)?Number(field.value):field.value]));
}
function selectedLora(){
  const selected=$('v32LoraSelect')?.value||$('batchLora')?.value||'';
  return selected||$('v32LoraPath')?.value?.trim()||$('batchLoraPath')?.value?.trim()||'';
}
function applyGenerationPreset(id){
  const preset=GENERATION_PRESETS[id];if(!preset)return;
  if($('preset'))$('preset').value=id;
  setSettings({...settings(),...preset});
  if($('preset'))$('preset').value=id;
  if(id==='torosu_remap'){$('mode').value='remap';}
  else {if($('mode').value==='remap')$('mode').value='audio';if(PRESET_V32_HOLD[id]!==undefined)$('v32HoldRatio').value=PRESET_V32_HOLD[id];}
  $('batchTorosuDensity').value=PRESET_TOROSU_DEFAULTS[id]||'dense';
  $('batchTorosuLnMode').value=preset.torosu_ln_mode||'keep';
  $('batchHoldRatio').value=PRESET_V32_HOLD[id]??.3;
  $('batchHoldRatioOut').textContent=`${Math.round(Number($('batchHoldRatio').value)*100)}%`;
  updateV32Outputs();
  updateSingleEngineControls();
  updatePresetSummary('single');
  setMode();updateGridStatus();
}
function updateSingleEngineControls(){
  const engine=$('singleEngine').value;
  const v32Selected=isV32Engine(engine);
  setDifficultyRange($('v32Difficulty'),engine==='sculptural');
  $('v32Model').value=engine==='v32'?'v32':'v32-mini';
  $('v32PanelControls').classList.toggle('hidden',!v32Selected);
  $('singleTraditionalSettings')?.classList.toggle('hidden',true);
  if(!divisionTouched)$('division').value=v32Selected?'12':'4';
  updateAnalysisControls();
  updateLoraEffectiveStatus();
  updateGenerationButtons();
  const fullAnalysisEngine=engine==='traditional'||engine==='sculptural',remap=$('mode').value==='remap';
  $('structurePanel')?.classList.toggle('hidden',remap||(!state&&!fullAnalysisEngine));
  $('recommendationPanel')?.classList.toggle('hidden',remap||(!state&&!fullAnalysisEngine));
}
async function importFiles(files){if(!files.length||busy)return;setBusy(true);$('jobText').textContent='导入素材…';try{const data=new FormData();for(const f of files)data.append('files',f);loadState(await api('/api/import',data,true),{newAudioProject:true});msg(state.mode==='remap'?'原谱已导入，可直接严格重新定轨。':'音频已导入，点击分析音频开始。');}finally{setBusy(false);$('files').value='';}}
async function generate(region){
  if($('singleEngine').value==='sculptural'&&$('mode').value!=='remap'){
    if(region)throw Error('全曲构型不支持局部重写；请重新生成整谱。');
    return generateSculptural();
  }
  if(usePreferredPrecisionClockForGeneration())msg('本次自动采用音频分析给出的精确 BPM / Offset，避免整曲取整漂移。');
  $('offset').value=chartOffset(Number($('offset').value));
  const preset=$('preset').value,engine=$('singleEngine').value;
  const loraIssue=singleLoraIssue(engine);if(loraIssue)throw Error(loraIssue.message);
  const remap=$('mode').value==='remap';
  const keysets=remap?[keys]:syncKeysetTargets('singleKeyset',keys);
  const primaryKeys=keysets[0],primaryLayout=remap||keysets.length===1?$('keyLayout').value:DEFAULT_KEY_LAYOUT[primaryKeys];
  singleMultiCandidateIds=[];$('exportMultiOsz').classList.add('hidden');$('exportMultiOsz').disabled=true;
  const beforeIds=new Set((state?.variants||[]).map(item=>item.candidate_id).filter(Boolean));
  const currentSettings=settings();
  if(region&&isV32Engine(engine))
    throw Error('V32 当前只支持整谱生成；局部重写请切换为传统 CPU 引擎，以保留区域外已有物件。');
  if(region&&currentSettings.layout_engine==='torosu')
    throw Error('Torosu 不支持局部重写；请在高级设置中将定轨引擎切换为 beam 或 classic 后重试。');
  if(!remap&&isV32Engine(engine)&&!region){
    const v32Preset=GENERATION_PRESETS[preset]&&preset!=='torosu_remap'?preset:'hybrid_adaptive';
    const result=await runJob('v32-generate',{
      preset:v32Preset,keys:primaryKeys,keysets,key_layout:primaryLayout,bpm:Number($('bpm').value),
      offset:Number($('offset').value),division:Number($('division').value),
      audio_shift_ms:clockShift(),difficulty:Number($('v32Difficulty').value),cfg_scale:effectiveV32Cfg('v32',$('v32KeyStyle').value,$('v32MapperStyle')?.value||'auto'),
      model_variant:engine,generation_strategy:$('v32Strategy').value,
      hold_note_ratio:Number($('v32HoldRatio').value),
      mania_column_temperature:Number($('v32Temperature').value),
      torosu_density:$('v32Density').value,
      torosu_keep_jacks:currentSettings.torosu_keep_jacks,torosu_ln_mode:$('v32LnMode').value,
      anti_capsule_mode:$('antiCapsuleMode').value,motif_mode:$('motifMode').value,
      leak_radar:$('leakRadar').checked,
      ...v32UiOptions('v32'),
      lora_path:$('v32LoraPath').value.trim()||$('v32LoraSelect').value||null,
      metadata:{creator:$('singleScribe').value.trim()||'zhyzx35607',version_suffix:$('singleVersionSuffix').value.trim()},
      timing_confirmed:$('timingConfirmed').checked,
    });
    trackMultiExportCandidates(beforeIds,keysets);
    return result;
  }
  const payload={...(preset==='custom'?{}:{preset}),...(!remap?{keysets}:{}),settings:{...settings(),keys:primaryKeys,key_layout:primaryLayout},mode:$('mode').value,bpm:Number($('bpm').value),
    offset:Number($('offset').value),division:Number($('division').value),audio_shift_ms:clockShift(),
    ...v32UiOptions('v32'),
    snap:true,timing_confirmed:$('timingConfirmed').checked,
    metadata:{creator:$('singleScribe').value.trim()||'zhyzx35607',version_suffix:$('singleVersionSuffix').value.trim()},
    ...(region?{region}:{})};
  const result=await runJob('generate',payload);
  trackMultiExportCandidates(beforeIds,keysets);
  return result;
}
function trackMultiExportCandidates(beforeIds,keysets){
  if(keysets.length<2||!state)return;
  singleMultiCandidateIds=(state.variants||[]).filter(item=>item.candidate_id&&!beforeIds.has(item.candidate_id))
    .map(item=>item.candidate_id);
  const button=$('exportMultiOsz');
  button.classList.toggle('hidden',singleMultiCandidateIds.length<2);
  button.disabled=singleMultiCandidateIds.length<2||busy;
}
numbers.forEach(k=>{if($(k))$(k).addEventListener('input',updateOutputs);});
$('batchDownloadAll').setAttribute('aria-disabled','true');$('batchDownloadPack').setAttribute('aria-disabled','true');
numbers.forEach(k=>{if($(k))$(k).addEventListener('input',()=>{syncPresetLabel();updateGridStatus();});});
document.querySelectorAll('[data-key]').forEach(b=>b.onclick=()=>{const current=checkedKeysets('singleKeyset');keys=Number(b.dataset.key);if(current.length<=1){document.querySelectorAll('[name="singleKeyset"]').forEach(input=>input.checked=Number(input.value)===keys);}updateKeys();syncPresetLabel();updateGridStatus();window.updateEditorLocks?.();});
$('keyLayout').addEventListener('change',()=>{syncPresetLabel();updateGridStatus();});
$('focus')?.addEventListener('change',()=>{syncPresetLabel();updateGridStatus();});
$('layoutEngine').addEventListener('change',()=>{syncPresetLabel();updateGridStatus();});
if($('referenceStyleFile'))$('referenceStyleFile').onchange=guarded(async e=>{
  const file=e.target.files[0];if(!file)return;if(!state)throw Error('请先导入要制谱的音频或项目');if(busy)return;
  const draft=captureTimingDraft(['analysisEngine']);
  setBusy(true);
  try{
    const data=new FormData();data.append('file',file);data.append('settings',JSON.stringify(settings()));
    loadState(await api(`/api/projects/${state.id}/reference-style`,data,true));
    restoreTimingDraft(draft);
    msg('已套用参考谱的全局偏好，请重新生成候选。已有 API 分段建议仍会应用，可按需清除。');
  }finally{setBusy(false);$('referenceStyleFile').value='';}
});
$('files').onchange=guarded(e=>importFiles(e.target.files));
$('batchFiles').onchange=updateBatchAvailability;
$('batchFiles').disabled=false;
$('batchAnalyze').onclick=guarded(()=>runBatchAnalysis([...$('batchFiles').files]));
$('batchCompleteAnalysis').onclick=guarded(()=>runBatchCompleteAnalysis());
$('batchGenerate').onclick=guarded(()=>runBatchGeneration());
for(const id of ['batchDownloadPack','batchDownloadAll'])$(id).onclick=()=>msg('正在准备批量谱包；服务端逐首打包，不会在浏览器中缓存全部音频。');
document.querySelectorAll('[name="batchKeyset"]').forEach(input=>input.onchange=()=>{updateBatchKeyLayout();updateBatchControls();});
document.querySelectorAll('[name="singleKeyset"]').forEach(input=>input.onchange=()=>{
  const selected=syncKeysetTargets('singleKeyset',keys);
  if(!selected.includes(keys)){keys=selected[0];updateKeys();syncPresetLabel();updateGridStatus();}
});
$('batchPreset').onchange=()=>{const presetId=$('batchPreset').value,preset=GENERATION_PRESETS[presetId];if(preset){if($('batchDensity'))$('batchDensity').value=preset.density;$('batchTorosuDensity').value=PRESET_TOROSU_DEFAULTS[presetId]||'dense';$('batchTorosuLnMode').value=preset.torosu_ln_mode||'keep';$('batchHoldRatio').value=PRESET_V32_HOLD[presetId]??.3;$('batchHoldRatioOut').textContent=`${Math.round(Number($('batchHoldRatio').value)*100)}%`;}updateBatchControls();};
if($('batchDensity'))$('batchDensity').oninput=updateBatchControls;
$('batchLora').onchange=()=>{if($('batchLora').value)$('batchLoraPath').value='';updateBatchControls();};
$('batchLoraPath').oninput=updateBatchControls;
$('refreshBatchLoras').onclick=guarded(()=>refreshLocalLoras());
$('batchTorosuDensity').onchange=updateBatchControls;
$('batchTorosuLnMode').onchange=updateBatchControls;
$('batchHoldRatio').oninput=()=>{$('batchHoldRatioOut').textContent=`${Math.round(Number($('batchHoldRatio').value)*100)}%`;};
$('batchEngine').onchange=()=>{batchEngineTouched=true;updateAnalysisControls();if(isV32Engine($('batchEngine').value)&&!v32GenerateAvailable)msg('顶部 V32 状态未就绪；准备环境后即可运行 V32 批量。',true);};
$('batchSculpturalStyle').onchange=updateBatchControls;
$('batchSelectAllKeysets').onclick=()=>{[...document.getElementsByName('batchKeyset')].forEach(input=>{input.checked=true;});updateBatchKeyLayout();updateBatchControls();};
$('batchSelectDefaultKeyset').onclick=()=>{selectOnlyKey('batchKeyset',10);updateBatchKeyLayout();updateBatchControls();};
$('batchTimingSource').onchange=()=>{$('batchTimingConfirmed').checked=false;updateBatchControls();};
$('batchTimingConfirmed').onchange=updateBatchControls;
$('batchDivision').onchange=()=>{batchDivisionTouched=true;updateBatchControls();};
$('batchStrategy').onchange=updateBatchControls;
$('batchKeyLayout').onchange=updateBatchControls;
updateBatchKeyLayout();updateBatchControls();
$('batchHistory').addEventListener('click',guarded(async event=>{
  const watch=event.target.closest('button[data-watch-batch]');
  if(watch)await reconnectPersistentBatch(watch.dataset.watchBatch);
  const button=event.target.closest('button[data-resume-batch]');
  if(button)await resumePersistentBatch(button.dataset.resumeBatch);
  const results=event.target.closest('button[data-show-batch-results]');
  if(results)await restoreBatchDownloads(results.dataset.showBatchResults);
}));
$('batchStatus').addEventListener('click',guarded(async event=>{
  const button=event.target.closest('button[data-open-project]');
  if(button)await openBatchProject(button.dataset.openProject);
}));
$('batchStatus').addEventListener('click',guarded(async event=>{
  const button=event.target.closest('button[data-resume-batch]');
  if(button)await resumePersistentBatch(button.dataset.resumeBatch);
}));
document.querySelectorAll('[data-work-mode]').forEach(button=>button.onclick=()=>setWorkflowMode(button.dataset.workMode));
setWorkflowMode('single');
$('drop').ondragover=e=>{e.preventDefault();$('drop').classList.add('drag');};$('drop').ondragleave=()=>$('drop').classList.remove('drag');$('drop').ondrop=guarded(e=>{e.preventDefault();$('drop').classList.remove('drag');return importFiles(e.dataTransfer.files);});
$('recent').onchange=guarded(async e=>{const id=e.target.value;if(!id)return;const request=++projectLoadRequest;const project=await api('/api/projects/'+id);if(request===projectLoadRequest)loadState(project);});
$('metadataForm').onsubmit=guarded(async event=>{
  event.preventDefault();if(!state)return;
  const projectId=state.id;const saved=await fetch(`/api/projects/${encodeURIComponent(projectId)}/metadata`,{
    method:'PUT',headers:{'Content-Type':'application/json','X-ManiaLab-Token':token},body:JSON.stringify(metadataPayload())});
  const result=await saved.json().catch(()=>({}));if(!saved.ok)throw Error(result.error||'保存 Metadata 失败');
  if(state?.id===projectId){await loadMetadata(projectId);updateGridStatus();}
  msg('Metadata 已保存，导出时立即生效。');
});
$('metadataEnrich').onclick=guarded(async()=>{
  if(!state)return;const projectId=state.id;const found=await api(`/api/projects/${encodeURIComponent(projectId)}/metadata/lookup`,{});
  if(state?.id!==projectId)return;
  await loadMetadata(projectId);
  msg('曲目信息补全完成；已保留手动填写字段。');
});
async function switchSavedSelection(kind,payload){
  if(busy)return;
  projectLoadRequest++;setBusy(true);$('jobText').textContent='正在切换…';
  try{loadState(await api(`/api/projects/${state.id}/${kind}`,payload));}
  finally{$('charts').value=state.original||'';$('variants').value=state.active;setBusy(false);}
}
$('charts').onchange=guarded(e=>switchSavedSelection('chart',{path:e.target.value}));
$('variants').onchange=guarded(e=>{const index=Number(e.target.value);return switchSavedSelection('variant',{index,candidate_id:state?.variants[index]?.candidate_id});});
$('analyze').onclick=guarded(()=>runJob('analyze',analysisRequestOptions()));$('generate').onclick=guarded(()=>generate());
$('another').onclick=guarded(()=>{$('seed').value=Math.floor(Math.random()*2147483647);return generate();});
$('regenerate').onclick=guarded(()=>generate([Number($('regionStart').value)*1000,Number($('regionEnd').value)*1000]));
$('cancel').onclick=guarded(()=>{if(batchImporting||batchGenerationSubmitting){batchCancelRequested=true;$('jobText').textContent=batchImporting?'正在取消批量导入…':'正在取消批量生成…';return jobId?api('/api/jobs/'+encodeURIComponent(jobId)+'/cancel',{}):null;}return jobId?api('/api/jobs/'+encodeURIComponent(jobId)+'/cancel',{}):null;});
$('mode').onchange=()=>{setMode();cueClock.reset();cancelAuditionPlayback();clearTimingDiagnostics();renderTimingLocations();draw();};
if($('plan'))$('plan').onclick=guarded(async()=>{
  if(busy)return;const draft=captureTimingDraft(['analysisEngine']);
  const status=await runJob('plan',{endpoint:$('endpoint').value,model:$('model').value,key:$('apiKey').value,instruction:$('instruction').value,settings:settings()});
  if(status==='done')restoreTimingDraft(draft);
});
if($('clearPlan'))$('clearPlan').onclick=guarded(async()=>{
  if(!state||busy)return;const draft=captureTimingDraft(['analysisEngine']);setBusy(true);
  try{loadState(await api(`/api/projects/${state.id}/clear-plan`,{}));restoreTimingDraft(draft);}
  finally{setBusy(false);}
});
if($('engineInstall'))$('engineInstall').onclick=guarded(()=>runJob('engine-install',{}));
if($('engineGenerate'))$('engineGenerate').onclick=guarded(()=>runJob('engine-generate',{settings:settings()}));
$('v32Install').onclick=guarded(()=>runGlobalV32Install());
$('headerV32Install').onclick=guarded(()=>runGlobalV32Install());
$('v32HoldRatio').oninput=updateV32Outputs;$('v32Temperature').oninput=updateV32Outputs;
$('v32TimeshiftBias').oninput=()=>updateTimeshiftBiasOutput('v32');
$('batchTimeshiftBias').oninput=()=>updateTimeshiftBiasOutput('batch');
$('v32VocalBoostMode').onchange=updateGenerationButtons;
$('v32VocalGapFill').onchange=updateGenerationButtons;
$('v32PatternComposerMode').onchange=updateGenerationButtons;
$('v32AutoKiai').onchange=updateGenerationButtons;
$('batchVocalBoostMode').onchange=updateBatchControls;
$('batchVocalGapFill').onchange=updateBatchControls;
$('batchPatternComposerMode').onchange=updateBatchControls;
$('batchAutoKiai').onchange=updateBatchControls;
async function generateSculptural(){
  if(usePreferredPrecisionClockForGeneration())msg('本次自动采用音频分析给出的精确 BPM / Offset，避免整曲取整漂移。');
  $('offset').value=chartOffset(Number($('offset').value));
  const keysets=syncKeysetTargets('singleKeyset',keys);
  const primaryKeys=keysets[0],primaryLayout=keysets.length===1?$('keyLayout').value:DEFAULT_KEY_LAYOUT[primaryKeys];
  singleMultiCandidateIds=[];$('exportMultiOsz').classList.add('hidden');$('exportMultiOsz').disabled=true;
  const beforeIds=new Set((state?.variants||[]).map(item=>item.candidate_id).filter(Boolean));
  const result=await runJob('generate',{
    keysets,
    settings:{...settings(),keys:primaryKeys,key_layout:primaryLayout},
    mode:'sculptural',
    sculptural_style:$('sculpturalStyle')?.value||'auto',
    target_difficulty:Number($('v32Difficulty')?.value)||null,
    bpm:Number($('bpm').value),
    offset:Number($('offset').value),
    division:Number($('division').value),
    audio_shift_ms:clockShift(),
    snap:true,
    timing_confirmed:true,
    metadata:{creator:$('singleScribe').value.trim()||'zhyzx35607',version_suffix:$('singleVersionSuffix').value.trim()},
  });
  trackMultiExportCandidates(beforeIds,keysets);
  return result;
}
$('preset').onchange=()=>{applyGenerationPreset($('preset').value);updatePresetSummary('single');};
$('singleEngine').onchange=()=>{singleEngineTouched=true;updateSingleEngineControls();};
$('v32TimingSource').onchange=()=>{$('timingConfirmed').checked=false;updateGenerationButtons();};
$('timingConfirmed').onchange=updateGenerationButtons;
$('v32CfgScale')?.addEventListener('input',()=>{singleCfgTouched=true;});
$('batchCfgScale')?.addEventListener('input',()=>{batchCfgTouched=true;});
$('starLockEnabled')?.addEventListener('change',updateGenerationButtons);
$('batchStarLockEnabled')?.addEventListener('change',updateBatchControls);
$('paragraphGuardEnabled')?.addEventListener('change',updateGenerationButtons);
$('batchParagraphGuardEnabled')?.addEventListener('change',updateBatchControls);
for(const id of ['v32KeyStyle','v32PositiveRepetition','v32PositiveClean','v32PositiveProgression','v32Symmetrical','v32SafetyFilters'])
  $(id)?.addEventListener('change',updateGenerationButtons);
for(const id of ['batchKeyStyle','batchPositiveRepetition','batchPositiveClean','batchPositiveProgression','batchSymmetrical','batchSafetyFilters'])
  $(id)?.addEventListener('change',updateBatchControls);
$('v32KeyStyle')?.addEventListener('change',()=>syncV32CfgDefault('v32'));
$('batchKeyStyle')?.addEventListener('change',()=>syncV32CfgDefault('batch'));
$('v32MapperStyle')?.addEventListener('change',()=>{syncV32CfgDefault('v32');renderMapperStyleCard('v32');updateGenerationButtons();});
$('batchMapperStyle')?.addEventListener('change',()=>{syncV32CfgDefault('batch');renderMapperStyleCard('batch');updateBatchControls();});
$('emptyPickBtn')?.addEventListener('click',()=>$('files').click());
$('v32Model').onchange=()=>{$('singleEngine').value=$('v32Model').value;singleEngineTouched=true;updateSingleEngineControls();};
$('v32LoraSelect').onchange=()=>{if($('v32LoraSelect').value)$('v32LoraPath').value='';updateLoraEffectiveStatus();};
$('v32LoraPath').oninput=updateLoraEffectiveStatus;
$('verifySingleLora').onclick=guarded(()=>verifyCustomLora('v32LoraPath','singleEngine',updateLoraEffectiveStatus));
$('refreshLoras').onclick=guarded(()=>refreshLocalLoras());
$('exportMultiOsz').onclick=()=>{
  if(!state||singleMultiCandidateIds.length<2)return;
  const query=new URLSearchParams({candidate_ids:singleMultiCandidateIds.join(',')});
  window.location.href='/api/projects/'+encodeURIComponent(state.id)+'/export/osz?'+query;
};
$('batchLora').onchange=()=>{if($('batchLora').value)$('batchLoraPath').value='';updateBatchControls();};
$('verifyBatchLora').onclick=guarded(()=>verifyCustomLora('batchLoraPath','batchEngine',updateBatchControls));
$('batchLoraPath').oninput=updateBatchControls;
$('batchAntiCapsuleMode').onchange=updateBatchControls;$('batchMotifMode').onchange=updateBatchControls;$('batchLeakRadar').onchange=updateBatchControls;
$('antiCapsuleMode').onchange=updateGenerationButtons;$('motifMode').onchange=updateGenerationButtons;$('leakRadar').onchange=updateGenerationButtons;
$('division').addEventListener('change',()=>{divisionTouched=true;});
$('torosuKeepJacks').onchange=()=>{syncPresetLabel();updateGridStatus();};
$('torosuLegacyDensity').onchange=()=>{syncPresetLabel();updateGridStatus();};
$('torosuLnMode').onchange=()=>{syncPresetLabel();updateGridStatus();};
$('singleEngine').value='v32-mini';updateSingleEngineControls();
document.addEventListener('DOMContentLoaded',moveLegacyToolPanels,{once:true});
if(window.ManiaLabChartPreview?.mount)previewController=window.ManiaLabChartPreview.mount($('chartPreviewHost'),audio);
$('chartView').onclick=()=>chooseView('chart');$('evidenceView').onclick=()=>chooseView('evidence');$('window').onchange=draw;
$('helpBtn').onclick=()=>$('help').showModal();$('closeHelp').onclick=()=>$('help').close();
$('seek').oninput=()=>seek(Number($('seek').value));$('waveform').onclick=e=>{const r=$('waveform').getBoundingClientRect();seek((e.clientX-r.left)/r.width*duration());};
$('roll').onclick=e=>{const rect=$('roll').getBoundingClientRect(),x=e.clientX-rect.left,y=e.clientY-rect.top;const hit=[...hitboxes].reverse().find(b=>x>=b.x&&x<=b.x+b.w&&y>=b.y&&y<=b.y+b.h);if(hit)inspectNote(hit.n);};
const cueClock=new ManiaAudioClock(audio,(from,to)=>{
  const events=[];
  if($('metronome').checked)events.push(...beatsBetween(from,to).map(b=>({time:b.time,kind:b.accent?'accent':'beat'})));
  const notes=(view==='evidence'?(state?.analysis?.candidates||[]):(variant()?.notes||state?.input_notes||[])).filter(n=>$('voice').value==='mix'||n.voice===$('voice').value);
  if($('clicks').checked)for(const n of notes)if(n.start/1000>=from&&n.start/1000<to)events.push({time:n.start/1000,kind:'head'});
  if($('releases').checked)for(const n of notes)if(n.end>n.start&&n.end/1000>=from&&n.end/1000<to)events.push({time:n.end/1000,kind:'tail'});
  return events;
});
new ResizeObserver(draw).observe($('roll'));audio.addEventListener('loadedmetadata',draw);audio.addEventListener('seeked',()=>{lastAudioTime=audio.currentTime;draw();});
const importedTimingCache=new WeakMap();
['bpm','offset','division'].forEach(id=>$(id).addEventListener('input',()=>timingChanged(id!=='offset')));
$('audioShift').addEventListener('change',()=>{const value=clockShift();if(!Number.isFinite(value)||Math.abs(value)>100)return;$('offset').value=autoChartOffset(clockAnchor-value);lastClockShift=value;tempoChoices=tempoChoices.map(c=>({...c,offset:autoChartOffset(c.audio_offset-value)}));showTempoChoices();timingChanged(true,false);msg(`制谱提前量 ${value} ms；Offset 已同步调整。原始采音保留，需重新生成整谱。`);});
$('tempoCandidates').onchange=()=>{const i=$('tempoCandidates').value;if(i==='')return;const c=tempoChoices[Number(i)];$('bpm').value=c.bpm;$('offset').value=c.offset;$('division').value=c.division;clockAnchor=c.audio_offset;timingChanged(true);if(c.precision_suggestion)msg(`已采用 ${c.bpm} BPM 精确候选；可试听歌曲开头和结尾，观察是否逐渐漂移。`);};
$('halfBpm').onclick=()=>{$('bpm').value=Math.max(10,Number($('bpm').value)/2);timingChanged(true);};
$('doubleBpm').onclick=()=>{$('bpm').value=Math.min(1000,Number($('bpm').value)*2);timingChanged(true);};
$('applyTiming').onclick=guarded(()=>{
  const text=$('referenceTiming').value;
  const bpm=text.match(/BPM\s*[:：=]\s*([\d.]+)/i),offset=text.match(/Offset\s*[:：=]\s*([+-]?[\d.]+)/i);
  const pair=text.trim().split(/[\s,，;；]+/).map(Number);
  const b=bpm?Number(bpm[1]):pair.length===2?pair[0]:NaN,o=offset?Number(offset[1]):pair.length===2?pair[1]:NaN;
  if(!Number.isFinite(b)||b<10||b>1000||!Number.isFinite(o)||Math.abs(o)>600000)throw Error('请粘贴 BPM: 210 与 Offset: 91，或两个用空格分隔的数字');
  const roundedOffset=chartOffset(o);
  $('bpm').value=b;$('offset').value=roundedOffset;timingChanged();msg(`已应用参考：${b} BPM，Offset ${roundedOffset} ms。可试听核对后重新生成整谱。`);
});
$('refitTiming').onclick=guarded(async()=>{
  if(!state)throw Error('请先分析音频');
  normalizeTimingOffset();
  const requestNumber=++timingRequest,pid=state.id,bpm=Number($('bpm').value),offset=Number($('offset').value),division=Number($('division').value),shift=clockShift();
  const r=await api(`/api/projects/${pid}/timing-refit`,{bpm,offset,division,audio_shift_ms:shift});
  if(state.id!==pid||timingRequest!==requestNumber||Number($('bpm').value)!==bpm||Number($('offset').value)!==offset||Number($('division').value)!==division||clockShift()!==shift)return;
  $('offset').value=r.offset;timingChanged();showTimingDiagnostics(r,`按 ${r.bpm} BPM 重新估计 Offset：${r.offset} ms。`);
});
$('checkTiming').onclick=guarded(async()=>{
  if(!state)throw Error('请先分析音频');
  normalizeTimingOffset();
  const requestNumber=++timingRequest,pid=state.id,bpm=Number($('bpm').value),offset=Number($('offset').value),division=Number($('division').value),shift=clockShift();
  const r=await api(`/api/projects/${pid}/timing-check`,{bpm,offset,division,audio_shift_ms:shift});
  if(state.id!==pid||timingRequest!==requestNumber||Number($('bpm').value)!==bpm||Number($('offset').value)!==offset||Number($('division').value)!==division||clockShift()!==shift)return;
  showTimingDiagnostics(r);
});
['metronome','clicks','releases'].forEach(id=>$(id).onchange=guarded(async()=>{cueClock.reset();if($(id).checked)await cueClock.enable();}));
$('voice').onchange=()=>{if(!state)return;cueClock.reset();cancelAuditionPlayback();setPlaybackSource();updateAudioStatus();draw();};
$('auditionHere').onclick=()=>{$('auditionStart').value=currentTime().toFixed(1);};
$('auditionLoop').onchange=()=>{$('auditionAudio').loop=$('auditionLoop').checked;};
$('auditionApply').onclick=()=>{$('offset').value=chartOffset(Number($('auditionOffset').value));timingChanged();msg('已采用对照 B 的 Offset；请检查整曲后重新生成。');};
$('auditionA').onclick=guarded(()=>audition('beats'));$('auditionB').onclick=guarded(()=>audition('beats',true));
$('auditionChart').onclick=guarded(()=>audition('chart'));$('auditionEvidence').onclick=guarded(()=>audition('evidence'));
audio.addEventListener('play',()=>{$('auditionAudio').pause();});
updateOutputs();updateV32Outputs();syncMapperStyleOptions();updateWorkflowGuide();window.addEventListener('DOMContentLoaded',guarded(refreshRecent),{once:true});draw();requestAnimationFrame(tick);
