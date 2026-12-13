import * as T from 'three'
import {build} from './model.js'
import {metal} from './metal.js'
import posters from './posters.js'
import occlusion from './occlusion.js'
import './globe.js'
let shared
const hosts=new Map()
const reduced=matchMedia('(prefers-reduced-motion: reduce)')
const clamp=(v,min,max)=>Math.max(min,Math.min(v,max))
const envelope=[[.315,1.127,0],[.152,1.156,0],[-.35,1.174,0],[-.42,1.1,0],[-.62,.54,0],[-.63,.56,1],[-1.28,.685,1],[-1.42,.51,1],[-1.46,.53,2],[-1.93,.55,2],[-1.95,.49,3],[-2.63,.576,3],[-3.03,.51,3],[-3.342,.04,3]]
const partIndex=[0,0,1,2,3],offsets=[.893,.268,-.265,-.925]
function fit(camera,mesh,amount,zoom){
 let l=Infinity,r=-Infinity,b=Infinity,t=-Infinity
 const p=new T.Vector3(),e=camera.projectionMatrix.elements
 mesh.updateMatrix()
 for(let [z,rad,i] of envelope){
  z+=amount*offsets[i]
  for(let k=0;k<32;k++){
   const a=k*Math.PI/16
   p.set(rad*Math.cos(a),rad*Math.sin(a),z).applyMatrix4(mesh.matrix)
   const x=e[0]*p.x/(camera.position.z-p.z),y=e[5]*p.y/(camera.position.z-p.z)
   l=Math.min(l,x);r=Math.max(r,x);b=Math.min(b,y);t=Math.max(t,y)
  }
 }
 const factor=2*zoom/Math.max(r-l,t-b)
 e[0]*=factor;e[5]*=factor;e[8]=(l+r)*factor/2;e[9]=(b+t)*factor/2
 camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert()
}
function run(host){
 const stage=host.closest('[data-engine-stage]')||host
 const inspect=host.dataset.engine3d==='inspect',mini=host.dataset.engine3d==='mini'
 const canvas=document.createElement('canvas')
 const options={antialias:true,alpha:true,powerPreference:'low-power'}
 const poster=new Image()
 poster.style.cssText='display:block;width:100%;height:100%;object-fit:contain;pointer-events:none;user-select:none;'
 poster.alt=host.getAttribute('aria-label')||''
 const normal=inspect?'inspect':'hero'
 poster.src=posters[normal]
 poster.loading='eager'
 poster.decoding='sync'
 host.replaceChildren(poster)
 const initialPart=+(stage.querySelector('[data-switch="parts"][aria-pressed=true]')?.dataset.choice||2)-1
 function fallback(){
  let open=false,index=initialPart,scale=1
  const spin=stage.querySelector('[data-engine-action="spin"]')
  if(spin){spin.disabled=true;spin.style.display='none';spin.setAttribute('aria-pressed','false')}
  const reset=stage.querySelector('[data-engine-action="reset"]')
  if(!inspect&&reset)reset.style.display='none'
  const note=stage.querySelector('.flowNote>span')
  if(note)note.textContent='Aperçu du moteur'
  const explode=stage.querySelector('[data-engine-action="explode"]')
  explode?.setAttribute('aria-pressed','false')
  host.dataset.engineReady='poster'
  return {act(cmd){
   if(cmd==='reset')scale=1
   if(cmd==='in')scale=clamp(scale*1.17,.63,2.38)
   if(cmd==='out')scale=clamp(scale/1.17,.63,2.38)
   if(cmd==='explode')open=!open
   if(/^0[1-4]$/.test(cmd)){index=+cmd-1;open=true}
   explode?.setAttribute('aria-pressed',String(open))
   poster.src=posters[inspect&&open?index+1:normal]
   poster.style.transform=scale===1?'none':'scale('+scale+')'
  },destroy(){poster.remove()}}
 }
 let renderer
 try{
  const gl=canvas.getContext('webgl2',options)
  if(!gl)return fallback()
  renderer=new T.WebGLRenderer({...options,context:gl,canvas})
 }catch{return fallback()}
 renderer.setClearColor(0,0)
 const camera=new T.PerspectiveCamera(26,1,.1,36)
 camera.position.z=inspect?8.2:6.25
 const scene=new T.Scene(),group=new T.Group()
 scene.add(group)
 if(!shared){
  shared=build()
  const oc=atob(occlusion)
  let k=0
  for(const g of shared){
   const a=new Uint8Array(g.attributes.position.count)
   for(let j=0;j<a.length;j++)a[j]=oc.charCodeAt(k++)
   g.setAttribute('cavity',new T.Uint8BufferAttribute(a,1,true))
  }
 }
 // Illustrative model families, with repeatable serial-specific orientation and finish.
 const model=host.dataset.model||'', serial=host.dataset.serial||''
 const hash=text=>[...text].reduce((h,c)=>(h*31+c.charCodeAt(0))>>>0,7)
 const unit=hash(serial)%97/97
 const [diameter,sweep,accent,yaw]=/^GEnx/i.test(model)?[1.13,.14,0,.81]:
   /^LEAP-1A/i.test(model)?[.98,-.19,1,.57]:/^LEAP/i.test(model)?[.90,.07,2,.73]:
   /^CFM56-5/i.test(model)?[.86,.24,3,.94]:[.92,-.27,hash(model)%4,.68]
 const geometries=model?shared.map((g,j)=>{
  if(j>1)return g
  const mesh=g.clone(),{position,normal,tint}=mesh.attributes
  for(let i=0;i<position.count;i++){
   const x=position.getX(i),y=position.getY(i),z=position.getZ(i)
   const r=Math.hypot(x,y)
   if(j===1&&r>.231){
    const twist=sweep*(r-.231)**2,c=Math.cos(twist),s=Math.sin(twist)
    position.setXY(i,x*c-y*s,x*s+y*c)
    const a=normal.getX(i),b=normal.getY(i)
    normal.setXY(i,a*c-b*s,a*s+b*c)
   }
   if(j===0&&r>1.10&&z<.14){
    const [red,green,blue]=[[.32,.42,.55],[.13,.29,.49],[.48,.5,.53],[.26,.28,.31]][accent]
    const strip=Math.abs(z+.10+unit*.035)<.038
    tint.setXYZ(i,strip?.71:red,strip?.81:green,strip?.89:blue)
   }
  }
  return mesh
 }):shared
 const pieces=geometries.map(g=>new T.Mesh(g,metal(inspect)))
 group.add(...pieces)
 if(model){
  for(const piece of pieces.slice(0,2))piece.scale.set(diameter,diameter,1)
  pieces[1].rotation.z=unit*Math.PI*2
 }
 let stationary=false,width,height,raf=0,visible=false,last=0,first=true,dead=false,lost=false
 const initial=()=>({yaw:model?yaw+unit*.10:inspect?1.13:.655,pitch:model?.14+unit*.13:inspect?.206:.194,zoom:model?.94:1})
 const target={...initial(),explode:0}
 const now={...target,entry:reduced.matches?0:1}
 let spin=!reduced.matches,selected=initialPart
 const sync=()=>stage.querySelectorAll('[data-engine-action]').forEach(el=>{
  const cmd=el.dataset.engineAction
  if(cmd==='explode'||cmd==='spin')el.setAttribute('aria-pressed',String(cmd==='spin'?spin:!!target.explode))
 })
 function next(){
  if(!raf&&visible&&!document.hidden&&!dead&&!lost&&width&&height)raf=requestAnimationFrame(draw)
 }
 function draw(time){
  raf=0
  if(!visible||document.hidden||dead||lost||!width||!height)return
  if(!first&&!pointer&&spin&&stationary&&time-last<28){next();return}
  const delta=last?Math.min(.075,(time-last)/1000):1/60
  last=time
  let moving=false
  const tween=(cur,to,k)=>{
   if(reduced.matches||Math.abs(cur-to)<.00025)return to
   moving=true
   return cur+(to-cur)*(1-Math.exp(-k*delta))
  }
  for(const key of Object.keys(target))now[key]=tween(now[key],target[key],key==='explode'?5.8:15)
  now.entry=tween(now.entry,0,4)
  group.rotation.set(now.pitch+.017*now.entry,-now.yaw-.06*now.entry-(inspect?.062:0)*now.explode,(inspect?.046:.118)*(1-now.explode*.65),'ZXY')
  group.position.set(0,0,1.23).applyQuaternion(group.quaternion)
  if(spin)pieces[1].rotation.z-=delta*(inspect?.24:.175)
  for(const [j,obj] of pieces.entries()){
   const i=partIndex[j],uniform=obj.material.uniforms
   obj.position.z=offsets[i]*now.explode
   uniform.selectedPart.value=tween(uniform.selectedPart.value,selected===i?target.explode:0,7.7)
   uniform.focus.value=now.explode
  }
  if(inspect)camera.position.z=8.2+13*now.explode
  camera.aspect=width/height
  camera.updateProjectionMatrix()
  fit(camera,group,now.explode,(inspect?.932:.964)*now.zoom*(1-.025*now.entry))
  renderer.render(scene,camera)
  stationary=!moving
  if(first){
   first=false
   host.dataset.engineReady='true'
   canvas.style.visibility='visible'
   poster.remove()
  }
  if(spin||moving)next()
 }
 function act(cmd){
  switch(String(cmd)){
   case 'reset':Object.assign(target,initial());break
   case 'explode':target.explode=1-target.explode;break
   case 'spin':spin=!spin;break
   case 'in':target.zoom=clamp(target.zoom*1.17,.63,2.38);break
   case 'out':target.zoom=clamp(target.zoom/1.17,.63,2.38);break
   case '01':case '02':case '03':case '04':selected=+cmd-1;target.explode=1;break
   default:return
  }
  stationary=false;sync();next()
 }
 const controller=new AbortController()
 const on=(el,type,fn,opts={})=>el.addEventListener(type,fn,{...opts,signal:controller.signal})
 let pointer=null
 canvas.style.cssText='width:100%;height:100%;display:block;cursor:grab;touch-action:pan-y;user-select:none;'
 canvas.tabIndex=0
 canvas.setAttribute('aria-label','Moteur 3D. Flèches pour pivoter, plus et moins pour zoomer, espace pour animer et origine pour recadrer.')
 on(canvas,'pointerdown',e=>{
  if(!e.isPrimary||e.button!==0)return
  pointer={id:e.pointerId,x:e.clientX,y:e.clientY,yaw:target.yaw,pitch:target.pitch}
  canvas.setPointerCapture(e.pointerId)
  canvas.style.cursor='grabbing'
 })
 on(canvas,'pointermove',e=>{
  if(pointer?.id!==e.pointerId)return
  stationary=false
  target.yaw=pointer.yaw-(e.clientX-pointer.x)*5/width
  target.pitch=clamp(pointer.pitch+(e.clientY-pointer.y)*3/height,-1.34,1.34)
  next()
 })
 on(canvas,'lostpointercapture',()=>{pointer=null;canvas.style.cursor='grab'})
 on(canvas,'wheel',e=>{
  if(!e.ctrlKey&&!e.metaKey&&!e.altKey)return
  e.preventDefault()
  stationary=false
  target.zoom=clamp(target.zoom*Math.exp(-.004*e.deltaY),.63,2.38)
  next()
 },{passive:false})
 on(canvas,'keydown',e=>{
  const cmd={Home:'reset','+':'in','=':'in','-':'out',' ':'spin'}[e.key]
  if(cmd)act(cmd)
  else if(e.key==='ArrowLeft')target.yaw+=.15
  else if(e.key==='ArrowRight')target.yaw-=.15
  else if(e.key==='ArrowUp')target.pitch=clamp(target.pitch-.13,-1.34,1.34)
  else if(e.key==='ArrowDown')target.pitch=clamp(target.pitch+.13,-1.34,1.34)
  else return
  stationary=false;e.preventDefault();e.stopPropagation();next()
 })
 on(document,'visibilitychange',()=>{last=0;next()})
 on(reduced,'change',()=>{if(reduced.matches)spin=false;sync();next()})
 on(canvas,'webglcontextlost',e=>{
  e.preventDefault();lost=true;first=true
  host.dataset.engineReady='poster'
  poster.src=posters[inspect&&target.explode?selected+1:normal]
  host.prepend(poster);canvas.style.visibility='hidden'
 })
 on(canvas,'webglcontextrestored',()=>{lost=false;next()})
 function resize(){
  const w=host.clientWidth,h=host.clientHeight
  if(w===width&&h===height)return
  width=w;height=h
  if(width&&height){
   const ratio=Math.min(Math.max(1.35,devicePixelRatio),2,Math.sqrt((mini?350000:1950000)/(width*height)))
   renderer.setSize(Math.round(width*ratio),Math.round(height*ratio),false)
   next()
  }
 }
 const ro=new ResizeObserver(resize),io=new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;last=0;next()})
 canvas.style.position='absolute'
 canvas.style.inset='0'
 canvas.style.visibility='hidden'
 if(getComputedStyle(host).position==='static')host.style.position='relative'
 host.append(canvas)
 ro.observe(host);io.observe(host);resize();sync()
 return {act,destroy(){
  dead=true;cancelAnimationFrame(raf);ro.disconnect();io.disconnect();controller.abort()
  pieces.forEach((p,i)=>{p.material.dispose();if(p.geometry!==shared[i])p.geometry.dispose()})
  renderer.dispose();renderer.forceContextLoss();canvas.remove();poster.remove()
 }}
}
function refresh(){
 for(const [host,state] of hosts)if(!host.isConnected){state.destroy();hosts.delete(host)}
 document.querySelectorAll('[data-engine3d]').forEach(host=>{if(!hosts.has(host))hosts.set(host,run(host))})
}
function action(host,cmd){
 if(typeof host==='string')host=document.querySelector('[data-engine3d="'+host+'"]')
 hosts.get(host)?.act(cmd)
}
document.addEventListener('click',e=>{
 const button=e.target.closest('[data-engine-action],[data-switch="parts"][data-choice]')
 if(!button)return
 if(button.dataset.engineAction)action(button.closest('[data-engine-stage]')?.querySelector('[data-engine3d]'),button.dataset.engineAction)
 else for(const [el,state] of hosts)if(el.dataset.engine3d==='inspect')state.act(button.dataset.choice)
})
window.AeroEngine={action,refresh}
if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',refresh,{once:true})
else refresh()
