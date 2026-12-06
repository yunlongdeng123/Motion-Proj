/* Execute actual viewer.js against a small DOM/canvas API harness, without a browser. */
const fs=require('fs'),path=require('path'),vm=require('vm'),assert=require('assert');
const root="C:\\Users\\dengyunlong\\Desktop\\worldsim_cursor\\deliverables\\research\\hugsim_control_alignment_gpu_20261207";
const html=fs.readFileSync(path.join(root,'index.html'),'utf8');
let draws=0,downloads=0,currentWidth=660;
const numericMethods=new Set(['moveTo','lineTo','fillRect','clearRect','arc','translate','rotate','setTransform']);
const context=new Proxy({}, {get(t,k){if(k in t)return t[k];return (...args)=>{if(numericMethods.has(k))for(const a of args)if(typeof a==='number')assert(Number.isFinite(a),`${k} nonfinite ${args}`);draws++}},set(t,k,v){t[k]=v;return true}});
class Element {
 constructor(id,tag='DIV'){this.id=id;this.tagName=tag;this._value='';this._html='';this.checked=false;this.style={};this.events={};this.max='6';this.open=false;}
 set value(v){this._value=String(v)}get value(){return this._value}
 set innerHTML(s){this._html=s;if(this.tagName==='SELECT'){const opts=[...s.matchAll(/<option(?: value="([^"]*)")?[^>]*>([^<]*)<\/option>/g)];this._value=opts.length?(opts[0][1]??opts[0][2]):''}}get innerHTML(){return this._html}
 addEventListener(n,fn){this.events[n]=fn}getContext(){return context}
 getBoundingClientRect(){return {left:0,top:0,width:currentWidth,height:this.id==='speed'?165:430}}
 setPointerCapture(){}click(){downloads++}
}
const elements={};for(const m of html.matchAll(/<(\w+)[^>]*\bid="([^"]+)"[^>]*>/g)){const el=new Element(m[2],m[1].toUpperCase());el.checked=m[0].includes(' checked');elements[m[2]]=el;}
elements.scope.value='all';elements.model.value='uniad';elements.rate.value='1';elements.camera.value='CAM_FRONT';elements.confidence.value='0.3';
const window={devicePixelRatio:1,addEventListener(){}};
const sandbox={window,document:{getElementById:id=>{assert(elements[id],id);return elements[id]},createElement:tag=>new Element('',tag.toUpperCase()),head:{appendChild(script){const target=path.resolve(root,script.src);assert(target.startsWith(root+path.sep));vm.runInContext(fs.readFileSync(target,'utf8'),ctx,{filename:target});script.onload()}}},console,setInterval,clearInterval,Blob,URL,Math,Promise,JSON,Set,Map};
const ctx=vm.createContext(sandbox);for(const file of ['catalog.js','maps.js','viewer.js'])vm.runInContext(fs.readFileSync(path.join(root,file),'utf8'),ctx,{filename:file});
async function main(){await new Promise(r=>setImmediate(r));const debug=window.DRIVING_DEBUG;assert(debug);const catalog=window.DRIVING_CATALOG;let views=0,frames=0,cameraPaths=0;
 for(const width of [660,340]){currentWidth=width;for(const entry of catalog){elements.caseA.value=entry.id;const other=catalog.find(c=>c.comparison_group===entry.comparison_group&&c.id!==entry.id);elements.caseB.value=other?.id||'';await debug.select();const state=debug.state,base=state.a;assert(base);for(const relative of [0,Math.min(.25,Number(elements.timeline.max)),Number(elements.timeline.max)/2,Number(elements.timeline.max)]){state.time=relative;debug.render();assert(elements.clock.textContent.includes('s'));frames++;}if(base.contacts?.length){elements.event.value=String(base.contacts[0].time_s-base.frames[0].t);elements.event.onchange();assert(elements.contact.innerHTML.includes('原始判定'));}if(base.actors.length){elements.actor.value=base.actors[0].id;elements.actor.onchange();}elements.cameraPanel.open=true;elements.cameraPanel.ontoggle();const decision=base.decisions[0];for(const file of Object.values(decision.camera||{})){assert(fs.existsSync(path.resolve(root,file)),file);cameraPaths++;}elements.cameraPanel.open=false;views++;}}
 const capture=catalog.find(c=>c.kind==='archived_loop_gpu_capture');if(capture){elements.caseA.value=capture.id;await debug.select();elements.perceptionLayer.value='detections';debug.render();assert(debug.state.a.decisions.some(d=>d.perception.detection_boxes?.length));elements.perceptionLayer.value='primary';debug.render();}
 for(const c of catalog){elements.caseA.value=c.id;elements.caseB.value='';await debug.select();for(const layer of ['primary','detections']){elements.perceptionLayer.value=layer;elements.scoredPlan.checked=true;elements.calibratedPlan.checked=true;debug.render();}}
 elements.export.onclick();assert(downloads>0);const receipt={status:'PASSED_OFFLINE_DOM_CANVAS',cases:catalog.length,widths:[660,340],case_views:views,rendered_time_states:frames,canvas_api_calls:draws,camera_paths_checked:cameraPaths,download_action:true,actual_browser_layout:'NOT_PERFORMED',detection_head_layer_checked:!!capture};fs.writeFileSync(path.join(root,'viewer_acceptance.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));}
main().catch(e=>{console.error(e);process.exitCode=1});
