'use strict';
/* Shared DOM helpers, API client, and musical clock utilities. */
window.ManiaLab = window.ManiaLab || {};

function fmt(t){return `${String(Math.floor(t/60)).padStart(2,'0')}:${(t%60).toFixed(3).padStart(6,'0')}`;}

function audioMeter(bpm,offset){
  const saved=variant(),shift=clockShift();
  if(saved?.mode==='audio'&&bpm===saved.bpm&&offset===saved.offset&&shift===(saved.audio_shift_ms??0)){
    return saved.meter??4;
  }
  const detected=state?.analysis?.tempo;
  if(detected&&bpm===detected.bpm&&offset===autoChartOffset(detected.offset-shift))return state.detected_meter??4;
  return 4;
}

function timingPoints(){
  if($('mode').value==='remap'){
    const lines=state?.input_timing;
    if(!Array.isArray(lines))return [];
    if(!importedTimingCache.has(lines)){
      const redLines=new Map();
      for(const line of lines){
        if(typeof line!=='string')continue;
        const fields=line.split(',').map(field=>field.trim());
        if(!fields[0]||!fields[1]||(fields.length>=7&&fields[6]!=='1'))continue;
        const offset=Number(fields[0]),beat=Number(fields[1]);
        if(!Number.isFinite(offset)||!Number.isFinite(beat)||beat<=0)continue;
        const meter=/^[+]?\d+$/.test(fields[2]||'')?Number(fields[2]):4;
        redLines.set(offset,{offset,beat,meter:Number.isSafeInteger(meter)&&meter>0?meter:4});
      }
      importedTimingCache.set(lines,[...redLines.values()].sort((a,b)=>a.offset-b.offset));
    }
    return importedTimingCache.get(lines);
  }
  const bpm=Number($('bpm').value),offset=chartOffset(Number($('offset').value));
  return Number.isFinite(bpm)&&bpm>=10&&bpm<=1000&&Number.isFinite(offset)?[{offset,beat:60000/bpm,meter:audioMeter(bpm,offset)}]:[];
}

function beatsBetween(start,end){
  const points=timingPoints(),out=[];
  for(const [i,p] of points.entries()){
    const begin=i===0?start*1000:Math.max(start*1000,p.offset);
    const finish=Math.min(end*1000,points[i+1]?.offset??Infinity);
    if(begin>=finish)continue;
    const first=Math.ceil((begin-p.offset)/p.beat),stop=Math.ceil((finish-p.offset)/p.beat);
    if(!Number.isSafeInteger(first)||!Number.isSafeInteger(stop)||stop-first>10000-out.length)return [];
    for(let j=first;j<stop;j++){
      const time=p.offset+j*p.beat;
      if(time>=begin&&time<finish)out.push({time:time/1000,accent:j%p.meter===0});
    }
  }
  return out;
}
