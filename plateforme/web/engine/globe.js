import * as T from 'three'
import {mergeGeometries} from 'three/examples/jsm/utils/BufferGeometryUtils.js'
// Globe terrestre 3D de la vue d'ensemble : terres dessinées depuis un GeoJSON dans une
// texture canvas (aucune ressource réseau), terminateur jour/nuit. Chaque avion a une route fixe (base -> destination) : posé à sa base tant
// qu'aucun vol n'est joué, un seul aller-retour par vol joué (fly), jamais de rotation automatique.
// Repère : le rayon de la Terre vaut 1 ; lng/lat -> (cos(lat)cos(lng), sin(lat), -cos(lat)sin(lng)).
const COLORS={vol:0x7fd4ff,sol:0xa9b4c2,alerte:0xff5a3c}
const TRAIL=16,TRAIL_STEP=.5,BASE=3.75,MIN_DIST=1.25
const clamp=(v,min,max)=>Math.max(min,Math.min(v,max))
const rad=Math.PI/180
let current
function ll(lng,lat,r,out){
 const la=lat*rad,lo=lng*rad
 return (out||new T.Vector3()).set(Math.cos(la)*Math.cos(lo),Math.sin(la),-Math.cos(la)*Math.sin(lo)).multiplyScalar(r||1)
}
// Hash stable d'une immatriculation, pour décaler les avions dans le temps.
function hash(text){
 let h=2166136261
 for(let i=0;i<text.length;i++){h^=text.charCodeAt(i);h=Math.imul(h,16777619)}
 return (h>>>0)/4294967295
}
// Résultat mémorisé : chaque test créerait sinon un contexte WebGL de plus (limite du navigateur).
let webgl
function supported(){
 if(webgl!==undefined)return webgl
 try{
  const c=document.createElement('canvas')
  const gl=c.getContext('webgl2')||c.getContext('webgl')
  webgl=!!gl
  // Libère aussitôt le contexte d'essai.
  gl&&gl.getExtension('WEBGL_lose_context')?.loseContext()
 }catch(e){webgl=false}
 return webgl
}
// Texture équirectangulaire : océan, graticule, terres et traits de côte.
function landTexture(land){
 const W=2048,H=1024,c=document.createElement('canvas')
 c.width=W;c.height=H
 const g=c.getContext('2d')
 const sea=g.createLinearGradient(0,0,0,H)
 sea.addColorStop(0,'#0c2a4a');sea.addColorStop(.5,'#123a63');sea.addColorStop(1,'#0c2a4a')
 g.fillStyle=sea;g.fillRect(0,0,W,H)
 g.strokeStyle='rgba(140,190,255,.07)';g.lineWidth=1
 g.beginPath()
 for(let lng=-180;lng<=180;lng+=30){g.moveTo((lng+180)/360*W,0);g.lineTo((lng+180)/360*W,H)}
 for(let lat=-60;lat<=60;lat+=30){g.moveTo(0,(90-lat)/180*H);g.lineTo(W,(90-lat)/180*H)}
 g.stroke()
 g.fillStyle='#3f7a63';g.strokeStyle='rgba(190,235,215,.55)';g.lineWidth=1.1;g.lineJoin='round'
 for(const f of (land&&land.features)||[]){
  const geo=f.geometry
  if(!geo)continue
  const polys=geo.type==='Polygon'?[geo.coordinates]:geo.type==='MultiPolygon'?geo.coordinates:[]
  for(const poly of polys){
   // Anneaux qui franchissent l'antiméridien : longitudes rendues continues, puis anneau dessiné aussi
   // décalé d'un tour complet pour que la part qui sort d'un bord rentre par l'autre (sans bande parasite).
   const rings=poly.map(ring=>{let prev=ring[0][0],shift=0;return ring.map(([lng,lat],i)=>{if(i){const d=lng-prev;if(d>180)shift-=360;else if(d<-180)shift+=360}prev=lng;return [lng+shift,lat]})})
   const wraps=rings.some(r=>r.some(([lng])=>lng<-180||lng>180))
   for(const turn of wraps?[-360,0,360]:[0]){
    g.beginPath()
    for(const ring of rings){
     ring.forEach(([lng,lat],i)=>{
      const x=(lng+turn+180)/360*W,y=(90-lat)/180*H
      if(i)g.lineTo(x,y);else g.moveTo(x,y)
     })
     g.closePath()
    }
    g.fill('evenodd')
   }
   // Trait de côte segment par segment : on saute les segments posés sur le bord de la carte
   // (fermeture des polygones qui touchent le pôle Sud ou l'antiméridien).
   g.beginPath()
   for(const ring of poly){
    for(let i=1;i<ring.length;i++){
     const x0=(ring[i-1][0]+180)/360*W,y0=(90-ring[i-1][1])/180*H,x1=(ring[i][0]+180)/360*W,y1=(90-ring[i][1])/180*H
     const edge=(y0>H-2&&y1>H-2)||(x0<2&&x1<2)||(x0>W-2&&x1>W-2)||Math.abs(x1-x0)>W/2
     if(edge)continue
     g.moveTo(x0,y0);g.lineTo(x1,y1)
    }
   }
   g.stroke()
  }
 }
 const tex=new T.CanvasTexture(c)
 tex.colorSpace=T.SRGBColorSpace
 tex.anisotropy=4
 return tex
}
function glowTexture(){
 const c=document.createElement('canvas')
 c.width=c.height=32
 const g=c.getContext('2d'),r=g.createRadialGradient(16,16,0,16,16,16)
 r.addColorStop(0,'rgba(255,236,190,1)');r.addColorStop(.35,'rgba(255,200,120,.55)');r.addColorStop(1,'rgba(255,180,90,0)')
 g.fillStyle=r;g.fillRect(0,0,32,32)
 return new T.CanvasTexture(c)
}
// Avion procédural : fuselage, nez, ailes, empennage (nez vers +Z, dessus vers +Y).
function planeGeometry(){
 const body=new T.CylinderGeometry(.05,.05,.62,8).rotateX(Math.PI/2)
 const nose=new T.ConeGeometry(.05,.18,8).rotateX(Math.PI/2).translate(0,0,.4)
 const wing=new T.BoxGeometry(1,.018,.2).translate(0,0,-.04)
 const tail=new T.BoxGeometry(.36,.016,.11).translate(0,0,-.3)
 const fin=new T.BoxGeometry(.016,.16,.13).translate(0,.08,-.3)
 const geo=mergeGeometries([body,nose,wing,tail,fin])
 for(const p of [body,nose,wing,tail,fin])p.dispose()
 return geo
}
// Distance de la caméra pour que des points écartés de `radius` radians du centre de vue restent
// dans le champ (80 % du demi-champ le plus étroit), bornée entre le zoom maximal et la vue d'ensemble.
function fitDistance(radius,halfFov){
 const a=halfFov*.8,r=clamp(radius,.02,1.2)
 return clamp(Math.cos(r)+Math.sin(r)/Math.tan(a),MIN_DIST,BASE)
}
// Aller-retour : t monte de 0 à 1 puis redescend ; w est la fraction (0..1) du cycle.
const wave=w=>w<.5?w*2:2-w*2
function create(host,data){
 const controller=new AbortController()
 const on=(el,type,fn,opt)=>el.addEventListener(type,fn,{...opt,signal:controller.signal})
 let cfg=data,dead=false,lost=false,raf=0,last=0,visible=true,reduced=!!data.reducedMotion
 // Globe posé sur une page claire : vu d'assez loin pour rester entier, centré sur data.center (lng, lat).
 let width=0,height=0,dist=BASE,distTarget=BASE,yaw=-Math.PI/2-(data.center?data.center[0]:10)*rad,pitch=(data.center?data.center[1]:20)*rad,velYaw=0,velPitch=0
 let dragging=null,focusReg=null,landRef=null,airKey='',sunKey='',host0=null,trip=null,viewKey='',fitD=BASE,labelKey='',tags=new Map(),aim=null,pendingFit=false,fitted=false
 const canvas=document.createElement('canvas')
 const renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:true,powerPreference:'low-power'})
 renderer.setClearColor(0,0)
 const veil=document.createElement('div')
 veil.className='glabels';veil.setAttribute('aria-hidden','true')
 veil.style.cssText='position:absolute;inset:0;overflow:hidden;pointer-events:none'
 const scene=new T.Scene(),world=new T.Group()
 scene.add(world)
 const camera=new T.PerspectiveCamera(35,1,.1,50)
 const sun=new T.Vector3(1,0,0),sunTarget=new T.Vector3(1,0,0)
 // Terre : le soleil est exprimé dans le repère de la Terre, le terminateur suit donc la rotation.
 const earthMat=new T.ShaderMaterial({
  uniforms:{map:{value:null},sun:{value:sun}},
  vertexShader:'varying vec2 vUv;varying vec3 vN;varying vec3 vV;void main(){vUv=uv;vN=normal;vV=normalize(normalMatrix*normal);gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
  fragmentShader:'uniform sampler2D map;uniform vec3 sun;varying vec2 vUv;varying vec3 vN;varying vec3 vV;void main(){'+
   'vec3 col=texture2D(map,vUv).rgb;float d=dot(normalize(vN),normalize(sun));float k=smoothstep(-.12,.14,d);'+
   'vec3 night=col*.55+vec3(.01,.02,.05);vec3 c=mix(night,col*(.7+.5*max(d,0.)),k);'+
   'float rim=pow(1.-max(dot(normalize(vV),vec3(0.,0.,1.)),0.),3.);c+=vec3(.08,.25,.6)*rim*(.15+.35*k);'+
   'gl_FragColor=vec4(c,1.);\n#include <colorspace_fragment>\n}'
 })
 const earth=new T.Mesh(new T.SphereGeometry(1,96,64),earthMat)
 world.add(earth)
 const haloMat=new T.ShaderMaterial({
  vertexShader:'varying vec3 vV;void main(){vV=normalize(normalMatrix*normal);gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
  fragmentShader:'varying vec3 vV;void main(){float k=clamp(-dot(vV,vec3(0.,0.,1.))/.46,0.,1.);gl_FragColor=vec4(vec3(.35,.6,1.),pow(k,2.)*.75);}',
  side:T.BackSide,transparent:true,depthWrite:false
 })
 const halo=new T.Mesh(new T.SphereGeometry(1.12,64,48),haloMat)
 scene.add(halo)
 const glow=glowTexture()
 const airMat=new T.PointsMaterial({map:glow,size:.045,sizeAttenuation:true,transparent:true,depthWrite:false,blending:T.AdditiveBlending})
 let airports=null,baseMark=null
 const baseMat=new T.PointsMaterial({map:glow,size:.11,sizeAttenuation:true,transparent:true,depthWrite:false,color:0xffffff,blending:T.AdditiveBlending})
 const planeGeo=planeGeometry()
 const mats={}
 for(const k in COLORS)mats[k]=new T.MeshBasicMaterial({color:COLORS[k]})
 const entries=new Map(),tmpA=new T.Vector3(),tmpB=new T.Vector3(),tmpC=new T.Vector3(),mat=new T.Matrix4()
 const ray=new T.Vector3()
 function setLand(){
  if(landRef===cfg.land)return
  landRef=cfg.land
  earthMat.uniforms.map.value?.dispose()
  earthMat.uniforms.map.value=landTexture(cfg.land)
 }
 function setAirports(){
  const list=cfg.airports||[],key=list.length+':'+list.map(a=>a[0]).join('')
  if(key===airKey)return
  airKey=key
  if(airports){world.remove(airports);airports.geometry.dispose()}
  const pos=new Float32Array(list.length*3)
  list.forEach(([,lng,lat],i)=>ll(lng,lat,1.003,tmpA).toArray(pos,i*3))
  const g=new T.BufferGeometry()
  g.setAttribute('position',new T.BufferAttribute(pos,3))
  airports=new T.Points(g,airMat)
  airports.frustumCulled=false
  world.add(airports)
 }
 // Aéroport de base : repère plus grand, au centre du parking des avions.
 function setBase(){
  if(baseMark){world.remove(baseMark);baseMark.geometry.dispose();baseMark=null}
  if(!cfg.base)return
  const g=new T.BufferGeometry()
  g.setAttribute('position',new T.BufferAttribute(new Float32Array(ll(cfg.base[0],cfg.base[1],1.006).toArray()),3))
  baseMark=new T.Points(g,baseMat)
  baseMark.frustumCulled=false
  world.add(baseMark)
 }
 // Position du soleil : déclinaison saisonnière, midi UTC du jour choisi au méridien de Greenwich.
 function setDate(day){
  const m=/^(\d{4})-(\d{2})-(\d{2})/.exec(day||'')
  if(!m||day===sunKey)return
  sunKey=day
  const t=Date.UTC(+m[1],+m[2]-1,+m[3]),doy=(t-Date.UTC(+m[1],0,0))/864e5
  const decl=23.44*Math.sin(2*Math.PI*(doy-81)/365)
  ll(0,decl,1,sunTarget)
  if(!last)sun.copy(sunTarget)
  next()
 }
 function removePlane(e){
  world.remove(e.mesh)
  if(e.trail){world.remove(e.trail);e.trail.geometry.dispose();e.trail.material.dispose()}
  if(e.line){world.remove(e.line);e.line.geometry.dispose();e.line.material.dispose()}
 }
 function addPlane(p){
  const e={p,sig:JSON.stringify([p.status,p.route,p.at]),reg:p.registration,status:COLORS[p.status]?p.status:'vol'}
  e.mesh=new T.Mesh(planeGeo,mats[e.status])
  e.mesh.matrixAutoUpdate=false;e.mesh.frustumCulled=false
  world.add(e.mesh)
  const at=p.at||(p.route&&p.route[0])||[0,0]
  e.ground=ll(at[0],at[1],1.004)
  e.heading=hash(p.registration+'cap')*Math.PI*2
  // La route existe pour tous les avions ; seuls ceux en état de voler (statut autre que sol) la parcourent.
  e.fly=p.status!=='sol'
  if(p.route){
   // Route fixe : de la place de parking à la destination, grand cercle.
   e.a=ll(p.route[0][0],p.route[0][1]);e.b=ll(p.route[1][0],p.route[1][1])
   e.omega=Math.acos(clamp(e.a.dot(e.b),-1,1))
   if(e.omega<.01)e.a=null
   else{
    // Cap au sol : le nez pointe vers la destination.
    e.toward=e.b.clone().addScaledVector(e.a,-e.a.dot(e.b)).normalize()
    const pts=new Float32Array(48*3)
    for(let i=0;i<48;i++)along(e,i/47,tmpA).toArray(pts,i*3)
    const lg=new T.BufferGeometry()
    lg.setAttribute('position',new T.BufferAttribute(pts,3))
    e.line=new T.Line(lg,new T.LineBasicMaterial({color:COLORS[e.status],transparent:true,opacity:e.fly?.55:.3,depthWrite:false}))
    e.line.frustumCulled=false
    world.add(e.line)
   }
   if(e.a&&e.fly){
    const pos=new Float32Array(TRAIL*3),col=new Float32Array(TRAIL*3),c=new T.Color(COLORS[e.status])
    for(let i=0;i<TRAIL;i++)c.clone().multiplyScalar(Math.pow(1-i/TRAIL,2)*.8).toArray(col,i*3)
    const g=new T.BufferGeometry()
    g.setAttribute('position',new T.BufferAttribute(pos,3));g.setAttribute('color',new T.BufferAttribute(col,3))
    e.trail=new T.Line(g,new T.LineBasicMaterial({vertexColors:true,transparent:true,depthWrite:false,blending:T.AdditiveBlending}))
    e.trail.frustumCulled=false;e.trail.visible=false
    world.add(e.trail)
   }
  }
  entries.set(p.registration,e)
 }
 function setPlanes(){
  const seen=new Set()
  for(const p of cfg.planes||[]){
   seen.add(p.registration)
   const old=entries.get(p.registration),sig=JSON.stringify([p.status,p.route,p.at])
   if(old&&old.sig===sig){old.p=p;continue}
   if(old)removePlane(old)
   addPlane(p)
  }
  for(const [k,e] of entries)if(!seen.has(k)){removePlane(e);entries.delete(k)}
 }
 // Point du grand cercle à l'abscisse t (0..1), avec une altitude en cloche au-dessus du sol.
 function along(e,t,out){
  const s=Math.sin(e.omega)
  out.copy(e.a).multiplyScalar(Math.sin((1-t)*e.omega)/s).addScaledVector(e.b,Math.sin(t*e.omega)/s).normalize()
  return out.multiplyScalar(1.004+.03*Math.pow(Math.sin(Math.PI*t),.7))
 }
 // Avancement du vol joué (0..1), ou null quand aucun vol n'est en cours.
 function tripU(){
  return trip?clamp((performance.now()-trip.start)/trip.dur,0,1):null
 }
 // Position sur la route : null = posé à la base. Hors vol joué, rien ne vole ;
 // en mouvement réduit, la lecture fige les avions à mi-route.
 function routeT(e,u){
  if(!e.a||!e.fly)return null
  if(u!==null&&u<1)return wave((u*trip.trips)%1)
  return reduced&&cfg.airborne?.5:null
 }
function orient(e,pos,fwd,scale){
  const up=tmpC.copy(pos).normalize()
  fwd.addScaledVector(up,-fwd.dot(up)).normalize()
  const right=tmpB.crossVectors(up,fwd)
  mat.makeBasis(right.multiplyScalar(scale),up.clone().multiplyScalar(scale),fwd.multiplyScalar(scale)).setPosition(pos)
  e.mesh.matrix.copy(mat)
 }
 function placePlanes(){
  const scale=.085*Math.pow(dist/BASE,.7),u=tripU()
  for(const e of entries.values()){
   const pos=tmpA,t=routeT(e,u)
   if(t===null){
    pos.copy(e.ground)
    const fwd=tmpB.set(0,0,0)
    if(e.toward)fwd.copy(e.toward)
    else{
     const up=pos.clone().normalize(),east=new T.Vector3(0,1,0).cross(up).normalize(),north=up.clone().cross(east)
     fwd.copy(east).multiplyScalar(Math.cos(e.heading)).addScaledVector(north,Math.sin(e.heading))
    }
    e.pos=e.ground.clone()
    orient(e,pos,fwd.clone(),scale*.8)
    if(e.trail)e.trail.visible=false
    continue
   }
   const dir=u!==null&&u<1&&((u*trip.trips)%1)>=.5?-1:1
   along(e,t,pos)
   const fwd=along(e,clamp(t+.01*dir,0,1),new T.Vector3()).sub(pos)
   if(fwd.lengthSq()<1e-12)fwd.set(0,1,0)
   e.pos=pos.clone()
   orient(e,pos,fwd,scale)
   if(e.trail){
    e.trail.visible=!reduced&&u!==null
    if(e.trail.visible){
     const arr=e.trail.geometry.attributes.position.array,span=TRAIL_STEP/(trip.dur/1000)
     for(let i=0;i<TRAIL;i++)along(e,wave((Math.max(0,u-i*span)*trip.trips)%1),tmpA).toArray(arr,i*3)
     e.trail.geometry.attributes.position.needsUpdate=true
    }
   }
  }
 }
 function sync(){
  const nowReduced=!!cfg.reducedMotion
  if(nowReduced!==reduced){reduced=nowReduced;velYaw=0}
  setLand();setAirports();setBase();setPlanes();setLabels();setDate(cfg.date)
  const vk=JSON.stringify(cfg.view||null)
  if(vk!==viewKey){viewKey=vk;pendingFit=true}
  if(pendingFit&&width)doFit()
  placePlanes();next()
 }
 // Étiquettes HTML : immatriculation près de chaque avion, aéroport de base et villes desservies.
 function setLabels(){
  const list=[...(cfg.labels||[]).map(l=>({id:'a:'+l.text,kind:l.kind||'city',text:l.text,v:ll(l.lng,l.lat,1.004)})),
   ...(cfg.planes||[]).map(p=>({id:'p:'+p.registration,kind:'plane',text:p.registration,reg:p.registration,status:p.status}))]
  const key=JSON.stringify(list.map(l=>[l.id,l.status]))
  if(key===labelKey){list.forEach(l=>{const t=tags.get(l.id);if(t&&l.v)t.v=l.v});return}
  labelKey=key
  for(const t of tags.values())t.el.remove()
  tags.clear()
  for(const l of list){
   const el=document.createElement('span')
   el.className='gl gl-'+l.kind+(l.status?' gl-'+l.status:'');el.textContent=l.text
   veil.append(el)
   tags.set(l.id,{...l,el,shown:true})
  }
 }
 const spot=new T.Vector3(),pivot=new T.Vector3()
 // Position écran d'un point du repère de la Terre ; front = côté visible du globe.
 function screenOf(v,out){
  spot.copy(v).applyMatrix4(world.matrixWorld)
  const front=spot.z*dist>1.0
  spot.project(camera)
  out.x=(spot.x+1)/2*width;out.y=(1-spot.y)/2*height
  return front
 }
 const sa={x:0,y:0},sb={x:0,y:0}
 function placeLabels(){
  if(!width||!height)return
  world.updateMatrixWorld();camera.updateMatrixWorld()
  const hasBase=cfg.base&&screenOf(ll(cfg.base[0],cfg.base[1],1.004,pivot.clone()),sb)
  // Positions écran des avions : une ville est masquée quand un avion arrive dessus, pour que l'immatriculation reste lisible.
  const flying=[];let nPlanes=0
  for(const t of tags.values())if(t.kind==='plane')t.rank=nPlanes++
  for(const t of tags.values()){const v=t.kind==='plane'&&entries.get(t.reg)?.pos;if(v&&screenOf(v,sa))flying.push([sa.x,sa.y])}
  for(const t of tags.values()){
   const v=t.kind==='plane'?entries.get(t.reg)?.pos:t.v
   const front=v?screenOf(v,sa):false
   if(front!==t.shown){t.shown=front;t.el.style.display=front?'':'none'}
   if(!front)continue
   if(t.kind==='plane'){
    // Étiquette repoussée vers l'extérieur de la base, pour ne pas masquer les avions voisins.
    let dx=sa.x-sb.x,dy=sa.y-sb.y;const d=Math.hypot(dx,dy)
    // Posés à la base, les étiquettes sont empilées au-dessus d'elle (une par rang), sans se recouvrir.
    if(!hasBase||d<30){dx=0;dy=-(t.rank+1)*1.15}else{dx/=d;dy/=d}
    t.el.style.transform='translate('+(sa.x+dx*26)+'px,'+(sa.y+dy*20)+'px) translate(-50%,-50%)'
   }else if(t.kind==='base')t.el.style.transform='translate('+sa.x+'px,'+(sa.y+16)+'px) translate(-50%,-50%)'
   else{
    t.el.style.transform='translate('+(sa.x+8)+'px,'+(sa.y-10)+'px)'
    t.el.style.visibility=flying.some(([x,y])=>Math.hypot(x-sa.x,y-sa.y)<60)?'hidden':''
   }
  }
 }
 // Cadrage : centre et distance de la caméra pour que tout le périmètre (cfg.view) soit lisible.
 function halfFov(){
  const v=camera.fov/2*rad
  return Math.min(v,Math.atan(Math.tan(v)*camera.aspect))
 }
 function viewAim(lng,lat,radius){
  const c=ll(lng,lat,1)
  return {yaw:-Math.PI/2-Math.atan2(-c.z,c.x),pitch:Math.asin(clamp(c.y,-1,1)),dist:fitDistance(radius,halfFov())}
 }
 function doFit(snap){
  const v=cfg.view
  if(!v||!width){return}
  const first=!fitted,a=viewAim(v.center[0],v.center[1],v.radius)
  fitD=a.dist;pendingFit=false;fitted=true
  if(first||snap){yaw=a.yaw;pitch=a.pitch;dist=distTarget=a.dist;aim=null}else aim=a
  next()
 }
 const wrap=a=>Math.atan2(Math.sin(a),Math.cos(a))
 function frame(now){
  raf=0
  if(dead||lost||!visible||document.hidden)return
  const dt=last?Math.min((now-last)/1000,.1):0
  last=now
  if(aim&&!dragging){
   // Recentrage demandé (bouton, avion choisi) : glissement doux vers la cible, puis plus rien ne bouge seul.
   const k=1-Math.exp(-dt*4)
   yaw+=wrap(aim.yaw-yaw)*k;pitch+=(aim.pitch-pitch)*k;distTarget=aim.dist
   if(Math.abs(wrap(aim.yaw-yaw))<.002&&Math.abs(aim.pitch-pitch)<.002){yaw=aim.yaw;pitch=aim.pitch;aim=null}
  }else if(!dragging){
   yaw+=velYaw*dt;pitch=clamp(pitch+velPitch*dt,-1.25,1.25)
   const f=Math.exp(-dt*3);velYaw*=f;velPitch*=f
  }
  dist+=(distTarget-dist)*(1-Math.exp(-dt*8))
  sun.lerp(sunTarget,1-Math.exp(-dt*2.5)).normalize()
  world.rotation.set(pitch,yaw,0)
  camera.position.set(0,0,dist)
  placePlanes()
  renderer.render(scene,camera)
  placeLabels()
  // La boucle ne tourne que pendant un vol joué, une interaction ou une transition.
  const busy=trip||dragging||aim||Math.abs(velYaw)>.01||Math.abs(velPitch)>.01||Math.abs(dist-distTarget)>.003||sun.distanceToSquared(sunTarget)>1e-6
  if(busy)next()
 }
 function endTrip(done){
  if(!trip)return
  const t=trip
  trip=null;clearTimeout(t.timer)
  placePlanes();next();t.resolve(done)
 }
 function next(){
  if(!raf&&!dead&&!lost&&visible&&!document.hidden)raf=requestAnimationFrame(frame)
 }
 function resize(){
  const w=host0.clientWidth,h=host0.clientHeight
  if(w===width&&h===height)return
  width=w;height=h
  if(!w||!h)return
  const ratio=Math.min(devicePixelRatio||1,2,Math.sqrt(2400000/(w*h)))
  renderer.setSize(Math.round(w*ratio),Math.round(h*ratio),false)
  camera.aspect=w/h
  // Sur un hôte étroit, le champ vertical est élargi pour garder le globe entier visible.
  camera.fov=w/h<1?35/Math.max(w/h,.6):35
  camera.updateProjectionMatrix()
  if(pendingFit)doFit()
  next()
 }
 const ro=new ResizeObserver(resize),io=new IntersectionObserver(([en])=>{visible=en.isIntersecting;last=0;next()})
 // Avion le plus proche du point visé (rayon de 18 px), côté visible du globe uniquement.
 function pick(x,y){
  world.updateMatrixWorld();camera.updateMatrixWorld()
  const r=canvas.getBoundingClientRect()
  let best=null,bd=18*18
  for(const e of entries.values()){
   if(!e.pos)continue
   ray.copy(e.pos).applyMatrix4(world.matrixWorld)
   if(ray.z*dist<1.02)continue
   ray.project(camera)
   const dx=(ray.x+1)/2*r.width-(x-r.left),dy=(1-ray.y)/2*r.height-(y-r.top),d=dx*dx+dy*dy
   if(d<bd){bd=d;best=e.reg}
  }
  return best
 }
 canvas.style.cssText='position:absolute;inset:0;width:100%;height:100%;display:block;touch-action:pan-y;cursor:grab'
 on(canvas,'pointerdown',e=>{
  dragging={x:e.clientX,y:e.clientY,sx:e.clientX,sy:e.clientY,t:performance.now()}
  velYaw=velPitch=0;aim=null
  try{canvas.setPointerCapture(e.pointerId)}catch(_){}
  canvas.style.cursor='grabbing';next()
 })
 on(canvas,'pointermove',e=>{
  if(!dragging){canvas.style.cursor=pick(e.clientX,e.clientY)?'pointer':'grab';return}
  const k=.0052*(dist/BASE),dx=e.clientX-dragging.x,dy=e.clientY-dragging.y
  yaw+=dx*k;pitch=clamp(pitch+dy*k,-1.25,1.25)
  const dt=Math.max((performance.now()-dragging.t)/1000,.008)
  velYaw=clamp(dx*k/dt,-3,3);velPitch=clamp(dy*k/dt,-3,3)
  dragging.x=e.clientX;dragging.y=e.clientY;dragging.t=performance.now()
  if(focusReg&&Math.hypot(e.clientX-dragging.sx,e.clientY-dragging.sy)>6)focusReg=null
  next()
 })
 const release=e=>{
  const d=dragging
  dragging=null;canvas.style.cursor='grab'
  if(d&&e.type==='pointerup'&&Math.hypot(e.clientX-d.sx,e.clientY-d.sy)<5){
   velYaw=velPitch=0
   const reg=pick(e.clientX,e.clientY)
   if(reg&&cfg.onPick)cfg.onPick(reg)
  }
  next()
 }
 on(canvas,'pointerup',release);on(canvas,'pointercancel',release)
 // La molette seule fait défiler la page ; le zoom passe par les boutons, Ctrl + molette ou le pincement.
 on(canvas,'wheel',e=>{
  if(!e.ctrlKey&&!e.metaKey)return
  const nd=clamp(distTarget*Math.exp(.0015*e.deltaY),MIN_DIST,6);aim=null
  // Aux bornes de zoom, la molette laisse la page défiler.
  if(nd===distTarget)return
  e.preventDefault();distTarget=nd;next()
 },{passive:false})
 // Clavier : flèches pour tourner, + et - pour zoomer.
 canvas.tabIndex=0;canvas.setAttribute('role','img');canvas.setAttribute('aria-label','Globe de la flotte. Flèches pour tourner, plus et moins pour zoomer.')
 on(canvas,'keydown',e=>{
  const step=.12*(dist/BASE),m={ArrowLeft:[-step,0],ArrowRight:[step,0],ArrowUp:[0,step],ArrowDown:[0,-step]}[e.key]
  if(m){yaw+=m[0];pitch=clamp(pitch+m[1],-1.25,1.25);focusReg=null;aim=null}
  else if(e.key==='+'||e.key==='=')distTarget=clamp(distTarget/1.25,MIN_DIST,6)
  else if(e.key==='-')distTarget=clamp(distTarget*1.25,MIN_DIST,6)
  else return
  e.preventDefault();next()
 })
 on(document,'visibilitychange',()=>{last=0;next()})
 on(canvas,'webglcontextlost',e=>{e.preventDefault();lost=true;cancelAnimationFrame(raf);raf=0})
 on(canvas,'webglcontextrestored',()=>{lost=false;last=0;next()})
 function attach(el){
  host0=el
  ro.disconnect();io.disconnect()
  if(getComputedStyle(el).position==='static')el.style.position='relative'
  el.append(canvas,veil)
  width=height=0
  ro.observe(el);io.observe(el);resize();next()
 }
 const api={
  get canvas(){return canvas},
  attach,
  update(d){cfg=d||cfg;sync()},
  setDate(day){cfg={...cfg,date:day};setDate(day)},
  // Zoom des petits boutons et retour au cadrage de départ (toutes les routes visibles).
  zoom(f){distTarget=clamp(distTarget/f,MIN_DIST,6);aim=null;next()},
  reset(){focusReg=null;pendingFit=true;if(width&&cfg.view)doFit();next()},
  // Centre le globe sur la route d'un avion (position fixe, aucune poursuite).
  focus(reg){
   focusReg=reg||null
   const e=focusReg&&entries.get(focusReg)
   if(e){
    const mid=e.a?e.a.clone().add(e.b).normalize():e.ground.clone().normalize()
    const lat=Math.asin(clamp(mid.y,-1,1))/rad,lng=Math.atan2(-mid.z,mid.x)/rad
    aim=viewAim(lng,lat,e.a?e.omega/2*1.3+.05:.1)
   }else if(cfg.view)aim=viewAim(cfg.view.center[0],cfg.view.center[1],cfg.view.radius)
   next()
  },
  // Joue un aller-retour par avion en état de voler pendant `ms` millisecondes (`trips` allers-retours).
  // Résout à true à l'atterrissage, false si le vol est annulé. En mouvement réduit : aucune animation.
  fly(ms,trips=1){
   endTrip(false)
   if(reduced)return Promise.resolve(true)
   return new Promise(resolve=>{
    trip={start:performance.now(),dur:ms,trips:Math.max(1,trips),resolve,timer:setTimeout(()=>endTrip(true),ms)}
    next()
   })
  },
  cancel(){endTrip(false)},
  dispose(){
   endTrip(false)
   dead=true;cancelAnimationFrame(raf);ro.disconnect();io.disconnect();controller.abort()
   for(const e of entries.values())removePlane(e)
   entries.clear()
   if(airports)airports.geometry.dispose()
   if(baseMark)baseMark.geometry.dispose()
   baseMat.dispose();veil.remove()
   planeGeo.dispose();Object.values(mats).forEach(m=>m.dispose())
   earth.geometry.dispose();halo.geometry.dispose()
   earthMat.uniforms.map.value?.dispose();earthMat.dispose();haloMat.dispose()
   airMat.dispose();glow.dispose()
   renderer.dispose();renderer.forceContextLoss();canvas.remove()
   if(current===api)current=null
  }
 }
 attach(host)
 sync()
 return api
}
function mount(host,data){
 // Un seul globe à la fois : un second appel rattache simplement le même canvas.
 if(current){current.attach(host);current.update(data);return current}
 current=create(host,data)
 return current
}
window.AeroGlobe={supported,mount}
