/* Frozen-plan inspector. Axis 0 forward/up, axis 1 right. */
(()=>{'use strict';
const data=window.ALIGNMENT_DATA,$=id=>document.getElementById(id);
const options=Object.entries(data.labels).map(([key,label])=>`<option value="${key}">${label}</option>`).join('');
$('case').innerHTML=data.cases.map(c=>`<option value="${c.id}">${c.title} · ${c.formal?'完整回合':'工程接线'}</option>`).join('');
for(const id of ['variantA','variantB'])$(id).innerHTML=options;
$('variantA').value='official_reference';$('variantB').value='heading_time_plant';
$('case').value=data.cases.find(c=>c.renderer==='s1'&&c.title.endsWith('/ native'))?.id||data.cases[0].id;
const currentCase=()=>data.cases.find(c=>c.id===$('case').value);
function draw(canvas,sample,result){
 const bounds=canvas.getBoundingClientRect(),width=bounds.width||600,height=bounds.height||490,dpr=window.devicePixelRatio||1;
 canvas.width=width*dpr;canvas.height=height*dpr;const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,width,height);
 const range=$('near').checked?12:Math.max(18,...sample.raw_plan.map(p=>p[1]+3));
 const scale=(height-55)/(range+4),cx=width/2,cy=height-90;
 const pt=(forward,right)=>[cx+right*scale,cy-forward*scale];
 ctx.strokeStyle='#22334c';ctx.lineWidth=1;
 for(let f=0;f<=range;f+=2){const p=pt(f,0);ctx.beginPath();ctx.moveTo(0,p[1]);ctx.lineTo(width,p[1]);ctx.stroke();ctx.fillStyle='#7e93b0';ctx.fillText(`${f} m`,6,p[1]-5)}
 for(let r=-8;r<=8;r+=2){const p=pt(0,r);ctx.beginPath();ctx.moveTo(p[0],0);ctx.lineTo(p[0],height);ctx.stroke()}
 function path(points,color,dashed=false){ctx.strokeStyle=color;ctx.lineWidth=2.5;ctx.setLineDash(dashed?[6,4]:[]);ctx.beginPath();points.forEach((p,i)=>{const [x,y]=pt(p[0],p[1]);if(i)ctx.lineTo(x,y);else ctx.moveTo(x,y)});ctx.stroke();ctx.setLineDash([])}
 function box(state,color,label,dashed=false){const [x,y]=pt(state[0],state[1]);ctx.save();ctx.translate(x,y);ctx.rotate(state[2]);ctx.strokeStyle=color;ctx.fillStyle=color+'16';ctx.lineWidth=2;ctx.setLineDash(dashed?[5,4]:[]);ctx.fillRect(-.8*scale,-1.5*scale,1.6*scale,3*scale);ctx.strokeRect(-.8*scale,-1.5*scale,1.6*scale,3*scale);ctx.beginPath();ctx.moveTo(0,.8*scale);ctx.lineTo(0,-1.2*scale);ctx.stroke();ctx.restore();ctx.fillStyle=color;ctx.fillText(label,x+.9*scale,y+3)}
 path(result.reference,'#60a5fa');
 result.reference.filter((_,i)=>i%(result.reference.length===7?1:2)===0).forEach((p,i)=>{if(!i)return;const [x,y]=pt(p[0],p[1]);ctx.fillStyle='#60a5fa';ctx.beginPath();ctx.arc(x,y,3,0,Math.PI*2);ctx.fill();if(p[0]<range)ctx.fillText(`${(i*.5).toFixed(1)}s`,x+6,y-5)});
 path([sample.initial,result.execution_0p25,result.execution_0p5],'#4ade80');
 box(sample.initial,'#94a3b8','0s');box(result.predicted_0p5,'#fb7185','预测 .5s',true);
 box(result.execution_0p25,'#4ade80','.25s');box(result.execution_0p5,'#4ade80','.5s');
 const saved=pt(sample.recorded_0p25[0],sample.recorded_0p25[1]);ctx.strokeStyle='#fbbf24';ctx.beginPath();ctx.arc(...saved,6,0,Math.PI*2);ctx.stroke();
 ctx.fillStyle='#9db1cf';ctx.fillText('前 ↑    右 →',width-95,18);
}
function render(){const c=currentCase(),index=Math.min(Math.max(0,Number($('step').value)),c.samples.length-1),s=c.samples[index];
 $('stateLabel').textContent=`第 ${s.step} 步 · t=${s.time.toFixed(2)}s · v=${s.initial[3].toFixed(2)} m/s`;
 for(const side of ['A','B']){const r=s.variants[$('variant'+side).value];draw($('canvas'+side),s,r);$('metrics'+side).textContent=`首动作 a=${r.first_action[0].toFixed(3)} m/s²，转角速率=${r.first_action[1].toFixed(3)} rad/s\n半秒跟踪 ${r.fixed_plan_tracking_error_0p5_m.toFixed(3)} m；预测与执行 ${r.plant_prediction_error_0p5_m.toFixed(3)} m\n半秒速度 ${r.execution_0p5[3].toFixed(2)} m/s；求解 ${r.solver_iterations} 次`;$('metrics'+side).style.whiteSpace='pre-line'}
 const a=s.audit;$('reachability').textContent=a.near_straight?`直行诊断：首目标前向 ${a.first_plan_forward_m.toFixed(2)} m；当前速度和 ±3 m/s² 边界给出的半秒范围 [${a.native_straight_reachable_0p5_m.map(x=>x.toFixed(2)).join(', ')}] m。`:'当前状态未进入近直行可达区间诊断。';
}
function select(){const c=currentCase();$('step').max=String(c.samples.length-1);$('step').value='0';render()}
$('case').onchange=select;$('step').oninput=render;$('near').onchange=render;$('variantA').onchange=render;$('variantB').onchange=render;
$('previous').onclick=()=>{$('step').value=String(Math.max(0,Number($('step').value)-1));render()};$('next').onclick=()=>{$('step').value=String(Math.min(Number($('step').max),Number($('step').value)+1));render()};
window.addEventListener('resize',render);window.ALIGNMENT_DEBUG={render,select,currentCase};select();
})();
