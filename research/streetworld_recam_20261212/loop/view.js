'use strict';
const $=id=>document.getElementById(id), fix=(x,n=2)=>Number(x).toFixed(n), runs=window.RUNS;
const names={recam:'正常跟车',brake:'自车制动',yield:'请求让行',native:'原生外观',blind:'屏蔽视觉',oracle:'状态伪专家'};
const labels={r3:'深度重投影',r2:'S1 在线渲染'};
const notes={recam:'检测与三维框关联，前车 A9 和右侧 A3 各自跟随前方车辆。',brake:'1.5–3.0 秒给自车施加 −3 m/s² 制动，周车仍按当前状态决策。',yield:'右侧 A3 在 1.5–5.5 秒发出脚本化并线请求，自车减速留出车距。前方间隙不足，A3 未并入。',native:'保留相同控制器与交通初态，切换为原生 S1 外观。',blind:'检测照常运行，控制器接收的视觉匹配清零。车辆继续参加测距、占用与碰撞查询。',oracle:'自车读取世界中的车辆框，作为拥有完整状态的对照。'};
let ver='r2',key='recam',index=46,playing=false,rev=0,timer;
const store=new Map(),g='#72e7bf',a='#ffbd6a',b='#8abbff';
function buttons(id,opts,active,fn){
  $(id).replaceChildren();
  for(let k of opts){const n=document.createElement('button');n.textContent=(id==='cases'?names:labels)[k];n.setAttribute('aria-pressed',String(active===k));n.onclick=()=>{stop();fn(k);setup()};$(id).append(n)}
}
function setup(){
 const d=runs[ver],s=d.summary.recam,br=d.pairs.brake,blind=d.summary.blind;
 buttons('versions',Object.keys(runs),ver,k=>ver=k);
 buttons('cases',Object.keys(names),key,k=>key=k);
 $('seek').max=d.scenes[key].length-1;index=Math.min(index,+$('seek').max);
 $('video').href='media/'+ver+'/paired.mp4';
 $('peak').textContent='后车最大位置差 '+fix(br.rear_peak_m)+' 米';
 $('timing').textContent='自车在 1.5 秒制动。前 16 个状态和三目画面完全一致，'+br.first_rgb_s+' 秒首次看到画面变化，'+br.first_rear_s+' 秒后车位置差首次超过 0.000001 米。视频上方为正常组，下方为制动组。';
 $('physical').textContent='屏蔽视觉匹配后，A9 仍是物理实体。自车在 '+fix(blind.impact_s,3)+' 秒与它接触，碰撞前后各时刻的在场名单均与正常组一致。';
 $('summary').textContent=d.states+' 个状态 · '+d.decisions+' 次决策 · '+d.evaluations.toLocaleString()+' 张策略输入 · '+d.boxes.toLocaleString()+' 个周车及行人等三维框。正常组末端车速 '+fix(s.final_speed,3)+' m/s。';
 for(const [id,fn] of [['rows',v=>[v.actions,v.impact_s?fix(v.impact_s,3)+' s':'无',fix(v.final_gap)+' m',fix(v.ttc,3)+' s',fix(v.mean_xy)+' m',fix(v.acm,4),v.comfort+' / 6']],['six',v=>['NC','DAC','TTC','COM','RC','RE'].map(z=>fix(100*v.sw[z])+'%')]]){
  $(id).replaceChildren();for(const [c,name] of Object.entries(names)){
    let t=$(id).insertRow();if(c===key)t.className='sel';t.onclick=()=>{key=c;stop();setup();$('cases').scrollIntoView({block:'start'})};
    [name,...fn(d.summary[c])].forEach((v,j)=>{let td=t.insertCell();td.textContent=v;if(c==='blind'&&j===2)td.className='bad'})
  }
 }
 let n=d.summary.native;
 $('interpretation').textContent='从原生外观切换至 ReCam，三目相邻帧相似度从 '+fix(n.acm,4)+' 变为 '+fix(s.acm,4)+'，抖动得分从 '+fix(n.tji,4)+' 变为 '+fix(s.tji,4)+'。最小跟车 TTC 从 '+fix(n.ttc,3)+' 秒变为 '+fix(s.ttc,3)+' 秒。该场景未提供跨场景训练收益证据。';
 $('render').textContent=ver==='r3'?'正前视使用 S1 深度与可见车辆分层，侧视用稀疏 LiDAR 补深和车框表面近似。右前视单帧空洞占比最高 '+fix(100*s.hole_fraction[2].max,1)+'%，邻近像素填补会拉长车尾、路面和杆件。':'每个状态都重新渲染 S1。将目标表面投回原机位，只有深度和可见对象一致时才采用 ReCam。新显露区域保留原生颜色。右前视平均原生贡献 '+fix(s.hole_fraction[2].mean*100,1)+'%，共核验 '+d.gpu.source_checks+' 张原机位图。';
 $('links').innerHTML=[['原生复现','checks/official_summary.json'],['时序检查','checks/eval_worldlens_camera.json'],['评测明细','checks/eval_'+ver+'_eligibility.json'],['世界状态核验','media/'+ver+'/labels.json'],['配对数据','media/'+ver+'/diagnostic.json'],['三目原报告','../S1_front3_recam199_20261211/interim_20261212/index.html']].map(([n,u])=>'<a href="'+u+'">'+n+'</a>').join('　');
 draw()
}
function world(s){
 const c=$('bev').getContext('2d'); c.clearRect(0,0,1248,246);
 c.strokeStyle='#1c2a39';c.lineWidth=1;
 for(let j=-12;j<=7;j++){c.beginPath();c.moveTo(800+j*65,0);c.lineTo(800+j*65,246);c.stroke()}
 for(let j=-2;j<=2;j++){c.beginPath();c.moveTo(0,105+j*65);c.lineTo(1248,105+j*65);c.stroke()}
 c.fillStyle='#70879b';c.font='15px Consolas,monospace';c.fillText('−50 m',150,228);c.fillText('0',797,228);c.fillText('+25 m',1120,228);
 for(const [name,p] of Object.entries(s.p)){
   const x=800+p[0]*13,y=105-p[1]*13,col=({A9:b,ego:g,rear:a,ref:'#c0cdde',A3:'#b0a4f3'})[name]||'#586b7e';
   c.save();c.translate(x,y);c.rotate(-p[2]);c.strokeStyle=col;c.fillStyle=col;
   c.beginPath();c.roundRect(-p[3]*6.5,-p[4]*6.5,p[3]*13,p[4]*13,3);
   if(name==='ref'){c.setLineDash([6,3]);c.lineWidth=2;c.stroke()}else{c.fill();c.fillStyle='#12202b';c.fillRect(p[3]*3,-p[4]*4,4,p[4]*8)}
   c.restore();
   if(['ego','rear','A9','A3'].includes(name)){c.fillStyle=col;c.textAlign='center';c.font='bold 18px system-ui';c.fillText(({ego:'自车',rear:'后车'})[name]||name,x,y+(name==='A3'?35:-25));c.textAlign='left'}
 }
}
function chart(){
 const p=runs[ver].pairs.brake,c=$('curve').getContext('2d');
 const top=Math.max(1,Math.ceil(Math.max(p.ego_peak_m,p.rear_peak_m)));c.clearRect(0,0,780,268);
 const X=i=>57+i*8.65,Y=v=>228-v*190/top;
 c.fillStyle='#293a48';c.fillRect(X(15),20,X(30)-X(15),208);
 c.font='16px system-ui';c.fillStyle='#99afc1';c.strokeStyle='#354453';c.lineWidth=1;
 for(let i=0;i<=top;i++){c.beginPath();c.moveTo(X(0),Y(i));c.lineTo(X(80),Y(i));c.stroke();c.fillText(i+' m',10,Y(i)+4)}
 for(let i=0;i<=80;i+=20)c.fillText(i/10+' s',X(i)-9,254);
 for(const [ar,color] of [[p.ego_distance_m,g],[p.rear_distance_m,a]]){
  c.strokeStyle=color;c.lineWidth=3;c.beginPath();ar.forEach((v,i)=>c.lineTo(X(i),Y(v)));c.stroke();
  c.fillStyle=color;c.beginPath();c.arc(X(index),Y(ar[index]),5,0,Math.PI*2);c.fill();
 }
 c.strokeStyle='#f0f4f9';c.lineWidth=1;c.beginPath();c.moveTo(X(index),20);c.lineTo(X(index),228);c.stroke()
}
async function draw(){
 const ticket=++rev,frame=index,rows=runs[ver].scenes[key],s=rows[index];
 const src='media/'+ver+'/'+key+'-'+Math.floor(frame/9)+'.webp';
 if(!store.has(src)){const img=new Image();img.src=src;store.set(src,img);if(store.size>15)store.delete(store.keys().next().value)}
 const img=store.get(src);if(!img.complete)await img.decode(); if(ticket!==rev)return;
 const ctx=$('rgb').getContext('2d');ctx.drawImage(img,0,frame%9*240,1248,240,0,0,1248,240);
 if($('boxes').checked)for(const [i,x,y,r,t,score,tid] of s.det){
   ctx.strokeStyle=tid?g:a;ctx.lineWidth=2;ctx.strokeRect(416*i+x,y,r-x,t-y);ctx.fillStyle=ctx.strokeStyle;ctx.font='bold 13px monospace';ctx.fillText((tid||'')+' '+fix(score),416*i+x,Math.max(y-4,14))
 }
 $('seek').value=frame;$('clock').textContent='raw'+String(s.r).padStart(3,'0')+' · '+fix(frame/10,1)+' s';
 $('tele').innerHTML=[['自车速度',fix(s.p.ego[5])+' m/s'],['前车净距',fix(s.g)+' m'],['后车速度',fix(s.p.rear[5])+' m/s'],['A9 测距射线',s.lidar+' 条'],['世界状态',s.hit?'碰撞':(s.valid?'可行':'待核查')]].map(([n,v])=>'<div>'+n+'<span>'+v+'</span></div>').join('');
 $('description').textContent=notes[key]+' 当前有 '+s.obs+' 个其他参与者。'+(ver==='r3'?'补洞比例':'原生颜色占比')+'（左 / 中 / 右）为 '+s.m.map(x=>fix(x,1)+'%').join(' / ')+'。';
 world(s);chart();$('rgb').dataset.frame=[ver,key,index].join('-')
}
function stop(){playing=false;clearInterval(timer);$('play').textContent='播放'}
function move(i){index=Math.max(0,Math.min(+$('seek').max,i));draw()}
$('play').onclick=()=>{if(playing)return stop();if(index===+$('seek').max)move(0);playing=true;$('play').textContent='暂停';timer=setInterval(()=>index===+$('seek').max?stop():move(index+1),100)};
$('prev').onclick=()=>{stop();move(index-1)};$('next').onclick=()=>{stop();move(index+1)};
$('seek').oninput=e=>{stop();move(+e.target.value)};$('boxes').onchange=draw;
window.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT')return;if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();stop();move(index+(e.key==='ArrowLeft'?-1:1))}});
if(runs.r2.matched){
 const m=runs.r2.matched,x=m.matches.A3;
 $('matched').hidden=false;
 $('matchText').textContent='固定正常组的 81 个世界状态，冷启动重渲染的 243 张原生底图与运行时摘要逐张一致。正前车 A9 两种外观均匹配 81 帧。右侧 A3 从 '+x.native+' 帧降到 '+x.recam+' 帧。检测与关联受外观影响，A3 的占用和运动仍由世界状态管理。';
 for(const k of Object.keys(m.examples)){
   const n=document.createElement('button');const label=String(k).padStart(3,'0');n.textContent='raw'+label;
   n.onclick=()=>{for(let t of $('examples').children)t.setAttribute('aria-pressed',String(t===n));$('witness').src='media/matched/compare_'+label+'.webp'};
   $('examples').append(n);
 }
 $('examples').firstElementChild?.click();
}
setup();
