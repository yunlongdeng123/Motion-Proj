/* Execute the delivered viewer against an offline DOM/canvas harness. */
const fs=require('fs'),path=require('path'),vm=require('vm'),assert=require('assert');
const root=path.resolve(__dirname,'../../deliverables/research/hugsim_control_alignment_20261207');
const html=fs.readFileSync(path.join(root,'index.html'),'utf8');let width=600,height=490,draws=0,views=0;
const numeric=new Set(['moveTo','lineTo','arc','fillRect','strokeRect','clearRect','translate','rotate','setTransform']);
const context=new Proxy({}, {get(target,k){if(k in target)return target[k];return (...args)=>{if(numeric.has(k))for(const a of args)if(typeof a==='number')assert(Number.isFinite(a),`${k}: nonfinite`);draws++}},set(target,k,v){target[k]=v;return true}});
class Element{constructor(id,tag){this.id=id;this.tagName=tag;this.style={};this.checked=false;this._value='';this.max='0'}
 set value(v){this._value=String(v)}get value(){return this._value}
 set innerHTML(v){this._html=v;if(this.tagName==='select'){const m=v.match(/<option value="([^"]*)"/);this.value=m?m[1]:''}}get innerHTML(){return this._html}
 getBoundingClientRect(){return {width,height}}getContext(){return context}}
const elements={};for(const m of html.matchAll(/<(\w+)[^>]*\bid="([^"]+)"[^>]*>/g)){elements[m[2]]=new Element(m[2],m[1]);elements[m[2]].checked=m[0].includes(' checked')}
const window={devicePixelRatio:1,addEventListener(){}};
const ctx=vm.createContext({window,document:{getElementById(id){assert(elements[id],id);return elements[id]}},console,Math,Number,Object,JSON,Array});
for(const name of ['data.js','viewer.js'])vm.runInContext(fs.readFileSync(path.join(root,name),'utf8'),ctx,{filename:name});
const data=window.ALIGNMENT_DATA,debug=window.ALIGNMENT_DEBUG;assert(data.cases.length===17);
for(const dimensions of [[600,490],[340,430]]){[width,height]=dimensions;
 for(const c of data.cases){elements.case.value=c.id;debug.select();assert(Number(elements.step.max)===c.samples.length-1);
  for(let step=0;step<c.samples.length;step++){elements.step.value=String(step);
   for(const variant of Object.keys(data.labels)){elements.variantB.value=variant;elements.near.checked=step%2===0;debug.render();assert(elements.stateLabel.textContent.includes('m/s'));assert(elements.metricsB.textContent.includes('预测与执行'));views++}
  }
  elements.previous.onclick();elements.next.onclick();
 }
}
let links=0;for(const m of html.matchAll(/(?:href|src)="([^"]+)"/g)){if(m[1].startsWith('http')||m[1].startsWith('#'))continue;assert(fs.existsSync(path.resolve(root,m[1])),m[1]);links++}
const result={status:'PASS_OFFLINE_DOM_CANVAS',cases:data.cases.length,states:data.cases.reduce((a,c)=>a+c.samples.length,0),variants:Object.keys(data.labels).length,views,canvas_calls:draws,widths:[600,340],all_controls_exercised:true,local_links:links,actual_browser_layout:'NOT_PERFORMED'};
fs.writeFileSync(path.join(root,'viewer_acceptance.json'),JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify(result));
