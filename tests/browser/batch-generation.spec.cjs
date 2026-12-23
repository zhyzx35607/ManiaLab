const { test, expect } = require('@playwright/test');

function project(id, title, stable = true) {
  return {
    id, title, artist: 'Batch fixture', mode: 'audio', settings: { keys:10 },
    variants: [], active: -1, charts: [], audio: `${id}.wav`, original: null,
    input_notes: [], audio_shift_ms: 22.5,
    analysis: { revision:3, tempo:{ bpm:120, offset:93, division:4, stable } },
  };
}

const audioFile = name => ({
  name, mimeType:'audio/wav', buffer:Buffer.from('synthetic batch fixture'),
});

const crc32Table=Array.from({length:256},(_,index)=>{
  let value=index;
  for(let bit=0;bit<8;bit++)value=(value&1)?(0xedb88320^(value>>>1)):(value>>>1);
  return value>>>0;
});
function crc32(buffer){
  let value=0xffffffff;
  for(const byte of buffer)value=crc32Table[(value^byte)&0xff]^(value>>>8);
  return (value^0xffffffff)>>>0;
}
function zipBuffer(files){
  const local=[],central=[];let offset=0;
  for(const [name,value] of Object.entries(files)){
    const filename=Buffer.from(name,'utf8'),data=Buffer.isBuffer(value)?value:Buffer.from(value),checksum=crc32(data);
    const header=Buffer.alloc(30);
    header.writeUInt32LE(0x04034b50,0);header.writeUInt16LE(20,4);header.writeUInt16LE(0x800,6);
    header.writeUInt16LE(0,8);header.writeUInt32LE(checksum,14);header.writeUInt32LE(data.length,18);
    header.writeUInt32LE(data.length,22);header.writeUInt16LE(filename.length,26);
    local.push(header,filename,data);
    const directory=Buffer.alloc(46);
    directory.writeUInt32LE(0x02014b50,0);directory.writeUInt16LE(20,4);directory.writeUInt16LE(20,6);
    directory.writeUInt16LE(0x800,8);directory.writeUInt16LE(0,10);directory.writeUInt32LE(checksum,16);
    directory.writeUInt32LE(data.length,20);directory.writeUInt32LE(data.length,24);
    directory.writeUInt16LE(filename.length,28);directory.writeUInt32LE(offset,42);
    central.push(directory,filename);offset+=header.length+filename.length+data.length;
  }
  const centralBytes=Buffer.concat(central),end=Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50,0);end.writeUInt16LE(Object.keys(files).length,8);
  end.writeUInt16LE(Object.keys(files).length,10);end.writeUInt32LE(centralBytes.length,12);end.writeUInt32LE(offset,16);
  return Buffer.concat([...local,centralBytes,end]);
}
function zipMembers(buffer){
  const end=buffer.length-22;
  expect(buffer.readUInt32LE(end)).toBe(0x06054b50);
  const count=buffer.readUInt16LE(end+10);let offset=buffer.readUInt32LE(end+16);
  const names=[];
  for(let i=0;i<count;i++){
    expect(buffer.readUInt32LE(offset)).toBe(0x02014b50);
    const crc=buffer.readUInt32LE(offset+16),size=buffer.readUInt32LE(offset+24);
    const nameLength=buffer.readUInt16LE(offset+28),extraLength=buffer.readUInt16LE(offset+30),commentLength=buffer.readUInt16LE(offset+32);
    const localOffset=buffer.readUInt32LE(offset+42),name=buffer.subarray(offset+46,offset+46+nameLength).toString('utf8');
    expect(buffer.readUInt32LE(localOffset)).toBe(0x04034b50);
    const localNameLength=buffer.readUInt16LE(localOffset+26),localExtraLength=buffer.readUInt16LE(localOffset+28);
    const dataStart=localOffset+30+localNameLength+localExtraLength,data=buffer.subarray(dataStart,dataStart+size);
    expect(crc32(data)).toBe(crc);
    names.push(name);offset+=46+nameLength+extraLength+commentLength;
  }
  return names;
}
function oszBuffer(){
  return zipBuffer({'Track.osu':'osu file format v14\n[HitObjects]\n','track.wav':'audio'});
}

test('batch full-song style selects the CPU analysis route and forwards legato style', async ({ page }) => {
  const ids = ['sculptural-batch-one', 'sculptural-batch-two'];
  const titles = ['Sculptural Song One', 'Sculptural Song Two'];
  const projects = new Map(ids.map((id, index) => [
    id, project(id, titles[index], true),
  ]));
  let analysisRequest;
  let generationRequest;

  await page.route('**/api/import', async route => {
    const body = route.request().postDataBuffer()?.toString('latin1') || '';
    const index = body.includes('sculptural-song-2.wav') ? 1 : 0;
    await route.fulfill({ json: projects.get(ids[index]) });
  });
  await page.route('**/api/batch/analyze', async route => {
    analysisRequest = route.request().postDataJSON();
    await route.fulfill({ json: {
      id: 'sculptural-batch-analysis', status: 'queued', batch: true, progress: 0,
      items: ids.map((id, index) => ({
        project: id, title: titles[index], status: 'queued', progress: 0,
      })),
    } });
  });
  await page.route('**/api/jobs/sculptural-batch-analysis', route => route.fulfill({ json: {
    id: 'sculptural-batch-analysis', status: 'done', batch: true, progress: 100,
    items: ids.map((id, index) => ({
      project: id, title: titles[index], status: 'done', progress: 100,
      result: { fast_timing_only: false },
    })),
  } }));
  await page.route('**/api/projects/sculptural-batch-*', async route => {
    const id = new URL(route.request().url()).pathname.split('/').at(-1);
    await route.fulfill({ json: projects.get(id) });
  });
  await page.route('**/api/batch/generate', async route => {
    generationRequest = route.request().postDataJSON();
    await route.fulfill({ json: {
      id: 'sculptural-batch-generation', status: 'queued', batch: true, progress: 0,
      items: ids.map((id, index) => ({
        project: id, title: titles[index], status: 'queued', progress: 0,
      })),
    } });
  });
  await page.route('**/api/jobs/sculptural-batch-generation', route => route.fulfill({ json: {
    id: 'sculptural-batch-generation', status: 'done', batch: true, progress: 100,
    generation_total: ids.length,
    items: ids.map((id, index) => ({
      project: id, title: titles[index], status: 'done', progress: 100,
      result: { candidate_id: (index + 1).toString(16).padStart(32, '0') },
    })),
  } }));

  await page.goto('/');
  await page.locator('[data-work-mode="batch"]').click();
  await page.locator('#batchEngine').selectOption('sculptural');
  await expect(page.locator('#batchSculpturalControls')).toBeVisible();
  await expect(page.locator('#batchPresetField')).toBeHidden();
  await page.locator('#batchSculpturalStyle').selectOption('legato_release');
  await page.locator('#batchFiles').setInputFiles(ids.map((_, index) => ({
    name: `sculptural-song-${index + 1}.wav`,
    mimeType: 'audio/wav',
    buffer: Buffer.from(`fixture ${index}`),
  })));
  await page.locator('#batchAnalyze').click();
  await expect(page.locator('#batchStatus')).toContainText('批次完成：2/2 首成功');
  expect(analysisRequest.engine).toBe('fast_timing');

  await page.locator('#batchSelectAllKeysets').click();
  await expect(page.locator('[name="batchKeyset"]:checked')).toHaveCount(5);
  await page.locator('#batchSelectDefaultKeyset').click();
  await expect(page.locator('[name="batchKeyset"]:checked')).toHaveCount(1);
  await expect(page.locator('[name="batchKeyset"][value="10"]')).toBeChecked();
  await page.locator('[name="batchKeyset"][value="7"]').check();
  await page.locator('#batchGenerate').click();
  await expect(page.locator('#batchStatus')).toContainText('统一生成结束：2/2 首成功');
  expect(generationRequest).toMatchObject({
    engine: 'sculptural',
    sculptural_style: 'legato_release',
    target_difficulty: 5.5,
    projects: ids,
    keysets: [7, 10],
  });
});

test('completed batch items and partial bundles download while remaining songs are running', async ({ page }) => {
  const status = await (await page.request.get('/api/status')).json();
  status.v32_engine = {
    ...(status.v32_engine || {}),
    available: true,
    source_available: true,
    runtime_available: true,
    device: { type: 'cuda', name: 'RTX 4050', memory_gib: 6, precision: 'bf16' },
    models: {
      v32: { ready: true, revision: 'test' },
      'v32-mini': { ready: true, revision: 'test' },
    },
    lora: { loaded: false, path: null },
  };
  await page.route('**/api/status', route => route.fulfill({ json: status }));
  const ids=['batch-download-one','batch-download-two','batch-download-three'];
  const titles=['Download Song One','一个非常长的中文歌曲名称用于验证批量卡片下载按钮布局','Download Song Three'];
  const projectState=new Map(ids.map((id,index)=>[id,project(id,titles[index])]));
  let analysisSnapshot=null;
  let generationPoll=0;
  let releaseGeneration;
  const finishGeneration=new Promise(resolve=>{releaseGeneration=resolve;});
  let releaseSecondPoll;
  let enteredSecondPoll;
  const secondPollEntered=new Promise(resolve=>{enteredSecondPoll=resolve;});
  const secondPollGate=new Promise(resolve=>{releaseSecondPoll=resolve;});
  const exportRequests=[];

  await page.route('**/api/import',async route=>{
    const body=route.request().postData()||'';
    const index=ids.findIndex((_,i)=>body.includes(`download-${i+1}.wav`));
    await route.fulfill({json:project(ids[index],titles[index])});
  });
  await page.route('**/api/batch/analyze',async route=>route.fulfill({json:{
    id:'batch-download-analysis',status:'queued',batch:true,progress:0,
    items:ids.map((id,index)=>({project:id,title:titles[index],status:'queued',progress:0})),
  }}));
  await page.route('**/api/jobs/batch-download-analysis',async route=>{
    analysisSnapshot={id:'batch-download-analysis',status:'done',batch:true,progress:100,
      items:ids.map((id,index)=>({project:id,title:titles[index],status:'done',progress:100,
        result:{candidates:8}}))};
    await route.fulfill({json:analysisSnapshot});
  });
  await page.route(/\/api\/projects\/batch-download-(one|two|three)$/,async route=>{
    const id=new URL(route.request().url()).pathname.split('/').at(-1);
    await route.fulfill({json:projectState.get(id)});
  });
  await page.route('**/api/batch/generate',async route=>{
    await route.fulfill({json:{id:'batch-download-generation',status:'queued',batch:true,progress:0,
      items:ids.map((id,index)=>({project:id,title:titles[index],status:'queued',progress:0}))}});
  });
  await page.route('**/api/jobs/batch-download-generation',async route=>{
    generationPoll++;
    if(generationPoll===1){
      await route.fulfill({json:{id:'batch-download-generation',status:'running',batch:true,progress:33,
        items:[
          {project:ids[0],title:titles[0],status:'done',progress:100,result:{candidate_id:'c'.repeat(32)}},
          {project:ids[1],title:titles[1],status:'running',progress:25},
          {project:ids[2],title:titles[2],status:'queued',progress:0},
        ]}});
      return;
    }
    if(generationPoll===2){
      enteredSecondPoll();await secondPollGate;
      await route.fulfill({json:{id:'batch-download-generation',status:'running',batch:true,progress:66,
        items:[
          {project:ids[0],title:titles[0],status:'done',progress:100,result:{candidate_id:'c'.repeat(32)}},
          {project:ids[1],title:titles[1],status:'done',progress:100,result:{candidate_ids:['d'.repeat(32),'e'.repeat(32)]}},
          {project:ids[2],title:titles[2],status:'running',progress:25},
        ]}});
      return;
    }
    await finishGeneration;
    await route.fulfill({json:{id:'batch-download-generation',status:'done',batch:true,progress:100,
      items:ids.map((id,index)=>({project:id,title:titles[index],status:'done',progress:100,
        result:index===0?{candidate_id:'c'.repeat(32)}:index===1
          ?{candidate_ids:['d'.repeat(32),'e'.repeat(32)]}:{candidate_id:'f'.repeat(32)}}))}});
  });
  await page.context().route(/\/api\/projects\/batch-download-(one|two|three)\/export\/osz/,async route=>{
    const url=new URL(route.request().url()),id=url.pathname.split('/')[3];
    const body=oszBuffer();
    exportRequests.push({kind:'single',id,query:Object.fromEntries(url.searchParams),status:200,body});
    await route.fulfill({status:200,headers:{'content-type':'application/zip','content-disposition':'attachment; filename="Track.osz"'},body});
  });
  await page.context().route(/\/api\/batch\/(export-pack|export-osz)/,async route=>{
    const url=new URL(route.request().url()),kind=url.pathname.split('/').at(-1);
    const body=kind==='export-pack'?oszBuffer():zipBuffer({'Track.osz':oszBuffer()});
    exportRequests.push({kind,items:url.searchParams.get('items'),status:200,body});
    await route.fulfill({status:200,headers:{'content-type':'application/zip','content-disposition':'attachment; filename="Batch.zip"'},body});
  });

  async function clickDownload(locator,expectedMember){
    const href=await locator.getAttribute('href');
    const hasDownload=await locator.evaluate(link=>link.hasAttribute('download'));
    if(hasDownload){
      const response=await page.evaluate(async url=>{
        const result=await fetch(url),body=new Uint8Array(await result.arrayBuffer());
        return {status:result.status,body:Array.from(body)};
      },href);
      expect(response.status).toBe(200);
      expect(zipMembers(Buffer.from(response.body))).toContain(expectedMember);
      const downloadPromise=page.waitForEvent('download');
      await locator.click();
      const download=await downloadPromise;
      expect(download.url()).toBe(new URL(href,page.url()).href);
      return;
    }
    const before=exportRequests.length,downloadPromise=page.waitForEvent('download');
    await locator.click();
    await downloadPromise;
    await expect.poll(()=>exportRequests.length).toBe(before+1);
    const response=exportRequests.at(-1);
    expect(response.status).toBe(200);
    expect(zipMembers(response.body)).toContain(expectedMember);
  }

  await page.goto('/');
  await page.locator('[data-work-mode="batch"]').click();
  await page.locator('#batchFiles').setInputFiles(ids.map((_,i)=>audioFile(`download-${i+1}.wav`)));
  await page.locator('#batchAnalyze').click();
  await expect(page.locator('#batchStatus')).toContainText('批次完成：3/3 首成功');
  await page.locator('#batchGenerate').click();

  const firstRow=page.locator('#batchStatus .batch-item').nth(0);
  const individual=firstRow.locator('[data-batch-download]');
  await expect(individual).toBeVisible();
  await expect(individual).toHaveAttribute('href',new RegExp(`${ids[0]}.*candidate_id=${'c'.repeat(32)}$`));
  await expect(individual).not.toHaveAttribute('href',/candidate_ids=/);
  await expect(individual).toHaveAttribute('download','');
  await expect(individual).toHaveAttribute('aria-disabled','false');
  await expect(individual).not.toHaveClass(/disabled/);
  await expect(firstRow.locator('[data-open-project]')).toBeDisabled();
  await expect(page.locator('#batchStatus .batch-item').nth(1).locator('[data-batch-download]')).toHaveCount(0);
  await expect(page.locator('#batchDownloadPack')).toHaveText('下载已完成合集（1 首 .osz）');
  await expect(page.locator('#batchDownloadAll')).toHaveText('下载已完成独立谱包（1 首 ZIP）');
  await expect(page.locator('#batchGenerate')).toBeDisabled();
  await clickDownload(individual,'Track.osu');
  await clickDownload(page.locator('#batchDownloadPack'),'Track.osu');
  await clickDownload(page.locator('#batchDownloadAll'),'Track.osz');
  await expect(page.locator('#batchStatus')).toContainText('正在统一生成：1/3 首完成');
  expect(exportRequests.slice(0,3).map(request=>request.kind)).toEqual(['single','export-pack','export-osz']);
  expect(exportRequests[0].query).toEqual({candidate_id:'c'.repeat(32)});
  expect(exportRequests[1].items).toBe(`${ids[0]}:${'c'.repeat(32)}`);

  await secondPollEntered;
  releaseSecondPoll();
  const secondRow=page.locator('#batchStatus .batch-item').nth(1);
  const multipleCandidates=secondRow.locator('[data-batch-download]');
  await expect(multipleCandidates).toBeVisible();
  await expect(multipleCandidates).toHaveAttribute('href',new RegExp(`${ids[1]}.*candidate_ids=`));
  await expect(multipleCandidates).toHaveAttribute('download','');
  await expect(multipleCandidates).toHaveAttribute('aria-disabled','false');
  await expect(page.locator('#batchStatus .batch-item').nth(2).locator('[data-batch-download]')).toHaveCount(0);
  await expect(page.locator('#batchDownloadPack')).toHaveText('下载已完成合集（2 首 .osz）');
  await clickDownload(multipleCandidates,'Track.osu');
  await clickDownload(page.locator('#batchDownloadPack'),'Track.osu');
  await clickDownload(page.locator('#batchDownloadAll'),'Track.osz');
  expect(exportRequests[3].query).toEqual({candidate_ids:`${'d'.repeat(32)},${'e'.repeat(32)}`});
  expect(exportRequests[4].items).toContain(`${ids[0]}:${'c'.repeat(32)}`);
  expect(exportRequests[4].items).toContain(`${ids[1]}:${'d'.repeat(32)}+${'e'.repeat(32)}`);
  expect(exportRequests[5].items).toBe(exportRequests[4].items);

  releaseGeneration();
  await expect(page.locator('#batchStatus')).toContainText('统一生成结束：3/3 首成功');
  await expect(page.locator('#batchStatus')).toContainText('3/3 首成功');
  expect(generationPoll).toBeGreaterThan(2);
  expect(analysisSnapshot.items).toHaveLength(3);
});
