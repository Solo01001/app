// usage: node render.js <vid> [voice=mykyta] [--stills]
const {chromium}=require('playwright');
const fs=require('fs'),path=require('path');
const {spawn,execFileSync}=require('child_process');
const D=__dirname;
const vid=process.argv[2],voice=process.argv[3]&&!process.argv[3].startsWith('--')?process.argv[3]:'mykyta';
const stills=process.argv.includes('--stills');
const FPS=30;
const all=JSON.parse(fs.readFileSync(path.join(D,'script.json'),'utf8'));
const order=Object.keys(all);const spec=all[vid];
const dur=f=>parseFloat(execFileSync('ffprobe',['-v','error','-show_entries','format=duration','-of','csv=p=0',f]).toString());
const capOf=s=>s.say.replace(/\+/g,'').replace(/Зірокс/g,'Xerox').replace(/ван тач/g,'1-Touch').replace(/,? ?пі ді еф,?/g,' PDF').replace(/\s+([,.])/g,'$1').replace(/формат файлу PDF і/,'формат файлу PDF і');
// tap positions on the 1024x600 panel screen, refined after the real recording
const TAPS={d2:{x:190,y:200},d3:{x:520,y:330},d4:{x:900,y:540}};
let t=0;const segs=spec.segs.map(s=>{const audio=path.join(D,vid,'audio_'+voice,s.id+'.wav');const a=dur(audio);
 const PAD=voice==='fast'?{i:.9,mi:3.8,d:1.1,o:.6}:{i:1.2,mi:4.4,d:1.5,o:1.0};
 let d=s.scene==='intro'?Math.max(a+PAD.i,PAD.mi):s.scene==='device'?a+PAD.d:a+PAD.o;
 if(s.minDur)d=Math.max(d,s.minDur);
 const seg={...s,start:t,dur:d,adur:a,audio,astart:t+(voice==='fast'?0.3:0.4),cap:s.scene==='intro'?'':capOf(s)};
 if(s.scene==='device'&&TAPS[s.id])seg.tap={t:t+0.4+a+0.25,...TAPS[s.id]};
 t+=d;return seg});
const outroStart=t,total=t+4.5;
const i=order.indexOf(vid);const next=all[order[i+1]]?.title||null;
const screens={};const sd=path.join(D,vid,'rcp');
if(fs.existsSync(path.join(sd,'screens.json')))Object.assign(screens,JSON.parse(fs.readFileSync(path.join(sd,'screens.json'),'utf8')));
const plan={vid,title:spec.title,subtitle:spec.subtitle,color:spec.color,segs,outroStart,total,next,screens};
fs.writeFileSync(path.join(D,vid,'plan.json'),JSON.stringify(plan,null,1));
(async()=>{
 const b=await chromium.launch();const p=await b.newPage({viewport:{width:1920,height:1080}});
 p.on('pageerror',e=>console.error('PAGEERR',e.message));
 await p.goto(require('url').pathToFileURL(path.join(D,'anim.html')).href);await p.evaluate(()=>document.fonts.ready);
 await p.evaluate(pl=>window.init(pl),plan);await p.evaluate(()=>document.fonts.ready);
 if(stills){const ts=process.argv.filter(a=>/^\d+(\.\d+)?$/.test(a)).map(Number);const list=ts.length?ts:segs.map(s=>s.start+s.dur*0.8).concat([outroStart+3]);
  for(const x of list){await p.evaluate(x=>window.renderAt(x),x);await p.screenshot({path:path.join(D,vid,`still_${x.toFixed(1)}.jpg`),type:'jpeg',quality:80})}
  await b.close();console.log('stills',list.map(x=>x.toFixed(1)).join(' '));return}
 const silent=path.join(D,vid,'video_silent.mp4');
 const ff=spawn('ffmpeg',['-v','error','-y','-f','image2pipe','-framerate',String(FPS),'-c:v','mjpeg','-i','-','-c:v','libx264','-preset','medium','-crf','20','-pix_fmt','yuv420p',silent],{stdio:['pipe','inherit','inherit']});
 const N=Math.ceil(total*FPS);const cdp=await p.context().newCDPSession(p);
 for(let f=0;f<N;f++){await p.evaluate(x=>window.renderAt(x),f/FPS);const {data}=await cdp.send('Page.captureScreenshot',{format:'jpeg',quality:92});
  if(!ff.stdin.write(Buffer.from(data,'base64')))await new Promise(r=>ff.stdin.once('drain',r));if(f%300===0)console.log(vid,'frame',f,'/',N)}
 ff.stdin.end();await new Promise(r=>ff.on('close',r));await b.close();
 // audio: narration + sfx
 const ins=[],fl=[];let k=0;
 const add=(file,at,vol=1)=>{ins.push('-i',file);fl.push(`[${k+1}]adelay=${Math.round(at*1000)}|${Math.round(at*1000)},volume=${vol}[a${k}]`);k++};
 segs.forEach(s=>add(s.audio,s.astart,1));
 segs.forEach((s,j)=>{if(j>0&&segs[j-1].scene!==s.scene&&!(s.scene==='device'&&segs[j-1].scene==='device'))add(path.join(D,'sfx/whoosh.wav'),s.start,0.6)});
 add(path.join(D,'sfx/whoosh.wav'),outroStart,0.6);
 segs.forEach(s=>{if(s.tap)add(path.join(D,'sfx/click.wav'),s.tap.t,0.7)});
 const mix=fl.join(';')+';'+[...Array(k).keys()].map(j=>`[a${j}]`).join('')+`amix=inputs=${k}:normalize=0,apad,atrim=0:${total.toFixed(3)},loudnorm=I=-16:TP=-1.5[out]`;
 const final=path.join(D,'out',`${vid}.mp4`);fs.mkdirSync(path.join(D,'out'),{recursive:true});
 execFileSync('ffmpeg',['-v','error','-y','-i',silent,...ins,'-filter_complex',mix,'-map','0:v','-map','[out]','-c:v','copy','-c:a','aac','-b:a','160k','-ar','48000','-shortest',final]);
 console.log('done',final,total.toFixed(1)+'s');
})();
