import * as T from 'three'
const pi=Math.PI,tau=2*pi,{sin,cos,pow,max,min}=Math
const alloy=[182,194,207,.34], light=[216,221,222,.27], polish=[224,233,243,.18], steel=[125,139,155,.32], nickel=[161,160,151,.37], hot=[176,136,92,.293], dark=[70,80,92,.365], deep=[32,38,47,.45],black=[16,19,24,.46],carbon=[31,37,47,.36,4],blue=[29,79,119,.31],hub=[58,67,81,.235], nose=[36,42,50,.275],white=[238,241,241,.57,1],blade=[121,141,161,.31,2],inlet=[82,94,105,.43,3], lip=[187,195,206,.24,5]
const polar=(r,a,z)=>[r*cos(a),r*sin(a),z]
function build(){
 let xyz=[],indices=[],tint=[],surface=[]
 function vertex(p,m,a=1){
  xyz.push(p[0],p[1],p[2])
  tint.push(m[0],m[1],m[2],Math.round(255*min(a,1)))
  surface.push(Math.round(255*m[3]),m[4]||0)
 }
 function grid(u,v,f,m){
  const k=xyz.length/3
  for(let j=0;j<=v;j++)for(let i=0;i<=u;i++){
   let point=f(i/u,j/v,i,j),p=k+i+j*(u+1)
   vertex(point,point[4]||m,point[3])
   if(i*j)indices.push(p-u-2,p-u-1,p,p,p-1,p-u-2)
  }
 }
 function lathe(m,points,n=128,a=0,len=tau){
  grid(n,points.length-1,(x,y,i,j)=>{
   const [r,z,shade,mat]=points[j],b=a+len*x
   return [r*cos(b),r*sin(b),z,shade,mat]
  },m)
 }
 function ring(m,r,z,w,d=.005,n=128,a=0,l=tau){
  const s=z+w/2,e=z-w/2,b=min(w*.24,d*.42)
  lathe(m,[[r-d,s,.42],[r-b,s,.84],[r,s-b],[r,e+b],[r-b,e,.87],[r-d,e,.46]],n,a,l)
 }
 function rod(m,p,q,r,n=10,end=r,cap=true){
  const start=new T.Vector3(...p),len=new T.Vector3(...q).sub(start),norm=len.clone().normalize()
  const u=new T.Vector3(0,0,1)
  if(Math.abs(norm.z)>.94)u.set(0,1,0)
  u.cross(norm).normalize()
  const v=norm.clone().cross(u)
  const k=xyz.length/3
  for(let i=0;i<n;i++){
   const h=i*tau/n,rad=u.clone().multiplyScalar(cos(h)).addScaledVector(v,sin(h))
   const b=k+2*i,c=k+2*((i+1)%n)
   vertex(start.clone().addScaledVector(rad,r).toArray(),m,.75)
   vertex(start.clone().add(len).addScaledVector(rad,end).toArray(),m)
   indices.push(b,c,c+1,b,c+1,b+1)
  }
  if(cap){
   vertex(q,m)
   for(let i=0;i<n;i++)indices.push(k+2*i+1,k+2*((i+1)%n)+1,k+2*n)
  }
 }
 function bolts(r,z,count=64,size=.009,m=light,a=0,l=tau){
  for(let i=0;i<count;i++){
   const h=a+(i+.5)*l/count
   rod(black,polar(r-.003,h,z),polar(r+.0008,h,z),size*1.35,8)
   rod(m,polar(r+.0008,h,z),polar(r+size*.46,h,z),size,6,size*.88)
  }
 }
 function box(m,r,a,z,h,w,l){
  const f=(x,y,k)=>[(r+x*h)*cos(a)-y*w*sin(a),(r+x*h)*sin(a)+y*w*cos(a),z+k*l]
  for(let j=0;j<3;j++)for(let s of [-.5,.5]){
   grid(1,1,(u,v)=>{let b=[u-.5,v-.5];b.splice(j,0,s);return [...f(...b),b[0]+.5>.1?1:.56]},m)
  }
 }
 function pipe(m,r,points,n=18,k=7){
  const g=new T.TubeGeometry(new T.CatmullRomCurve3(points.map(p=>new T.Vector3(...polar(...p)))),n,r,k)
  const t=xyz.length/3
  for(let i=0;i<g.attributes.position.count;i++)vertex(g.attributes.position.array.subarray(i*3,i*3+3),m)
  for(const id of g.index.array)indices.push(id+t)
  g.dispose()
 }
 function spool(z0,z1,r0,r1,h0,h1,N,mat=steel){
  const dz=(z1-z0)/N
  for(let j=0;j<N;j++){
   const x=j/N,z=z0+dz*j,r=r0+(r1-r0)*x,h=h0+(h1-h0)*x
   lathe(dark,[[r-.013,z,.25],[r,z-.006,.56],[r,z+dz+.005,.67],[r-.012,z+dz,.26]],60)
   ring(mat,r+.004,z+dz*.53,-dz*.42,.009,60)
   if(j%2===1){
    const R=r+h
    lathe(steel,[[R-.004,z+dz*.13,.47],[R+.003,z+dz*.13,.78],[R+.004,z+dz*.23],[R+.004,z+dz*.84],[R-.005,z+dz*.88,.63]],70)
    ring(dark,R+.005,z+dz*.38,.006,.003,70)
   }
   let number=40+(j%3)*3
   for(let i=0;i<number;i++){
    const a=tau*(i+.22*j)/number,s=j%2===0?1:-1
    grid(3,3,(u,v)=>{
     const rad=r+h*v,alpha=a+s*((u-.5)*(.12+.1*(1-v))+.033*v*v)
     return [...polar(rad,alpha,z+dz*(.09+.76*u-.075*sin(pi*u)+.045*v)),(.21+.79*v)*(.68+.32*cos(u*pi)),u<.1?light:mat]
    },mat)
   }
  }
 }
 function finish(){
  const g=new T.BufferGeometry()
  g.setAttribute('position',new T.Float32BufferAttribute(xyz,3))
  g.setAttribute('tint',new T.Uint8BufferAttribute(tint,4,true))
  g.setAttribute('surface',new T.Uint8BufferAttribute(surface,2,false))
  g.setIndex(indices);g.computeVertexNormals();g.computeBoundingSphere()
  xyz=[];indices=[];tint=[];surface=[]
  return g
 }
 // Fan disc and broad-chord airfoils
 const nFan=20
 for(let i=0;i<nFan;i++){
  const airfoil=(t,x,back=0)=>{
   const span=.78,r=.219+span*x,
    sweep=.35*x-.55*x*x+.06*sin(pi*x), leading=.092+.065*sin(pi*x)+.024*x,
    chord=.255+.093*x,
    a=tau*i/nFan+sweep+(tau/nFan)*(1.79-.81*x)*t+.041*sin(pi*t)*(1.35-x),
    z=leading-chord*t+.046*sin(pi*t)*(1-.32*x)-back*(.004+.028*sin(pi*t)**.63)*(1-.52*x)
   const ao=(.52+.48*min(x*6,1))*(1-.5*x**12)*(.05+.95*(1-t)**1.45)
   return [...polar(r,a,z),ao*(back?.6:1)]
  }
  const f=t=>t*t*(3-2*t)
  grid(18,26,(u,x)=>airfoil(f(u),x),blade)
  grid(12,21,(u,x)=>airfoil(f(u),x,1),steel)
  grid(3,26,(u,x)=>{
   const p=airfoil((.019+.013*x)*u,x);p[2]+=.00085+.0006*sin(u*pi);p[3]=.63+.29*sin(pi*x)
   return p
  },polish)
  grid(3,26,(u,x)=>{
   const p=airfoil(0,x,u);p[2]+=.00055*(1-u);return p
  },light)
  grid(18,1,(u,v)=>airfoil(f(u),1,v),deep)
  ring(dark,.228,-.013,.253,.023,7,tau*i/nFan+.006,tau/nFan-.013)
 }
 lathe(black,[[.215,-.225],[.217,.121],[.001,.12]],90)
 ring(light,.228,.113,.013,.012)
 ring(deep,.231,.104,.007)
 bolts(.226,.126,32,.006)
 const curve=x=>[.223*sin(x*pi/2)**.91,.132+.267*cos(x*pi/2)**1.12]
 lathe(nose,Array.from({length:45},(_,i)=>curve((i+.001)/44.001)))
 grid(7,144,(u,v)=>{
  const x=.055+.769*v+(u-.5)*(.032-.021*v)/.37,r=curve(x)[0],z=curve(x)[1]
  return polar(r+.0017,1.28+v*2.15*pi-(u-.5)*(.02*(1-v)**3)/r,z+.0017)
 },white)
 ring(hub,.224,.128,.018,.012)
 ring(light,.2242,.147,.002,.0012,120)
 const fan=finish()
 // Rolled metal inlet and honeycomb acoustic barrel
 lathe(inlet,[[1.007,-.311,.16],[1.006,-.066,.36],[1.006,.032,.42],[1.007,.143,.65],[1.011,.209,.76],[1.014,.226,.82]],184)
 lathe(lip,[[1.014,.224,.64],[1.015,.247,.8],[1.019,.271,.88],[1.024,.29],[1.032,.308],[1.043,.321],[1.055,.33],[1.07,.335],[1.086,.335],[1.101,.331],[1.116,.321],[1.129,.305],[1.14,.284],[1.147,.261],[1.152,.235],[1.155,.205],[1.157,.159],[1.157,.139],[1.156,.136,.66]],192)
 lathe(carbon,[[1.148,.148,.35],[1.153,.11,.73],[1.15,.036],[1.146,-.25],[1.141,-.328,.59],[1.125,-.349,.5],[1.012,-.351,.2],[1.006,-.316,.15]],160)
 ring(deep,1.158,.131,.009)
 ring(steel,1.1572,.151,.0024,.001,192)
 for(let j=0;j<12;j++){
  const h=tau*j/12
  for(let k of [-1,1]){
   const a=h+.011*k
   for(const z of [.172,.203,.232]){
    const r=1.1566-(z-.172)*.05
    rod(steel,polar(r-.003,a,z),polar(r+.0007,a,z),.0025,8)
   }
  }
 }
 ring(steel,1.156,.116,.018,.006)
 bolts(1.156,.116,144,.0038,deep)
 ring(deep,1.155,.097,.012,.007)
 for(let i=0;i<12;i++){
  const a=i*tau/12
  box(deep,1.149,a,-.103,.009,.014,.392)
  for(const z of [.061,-.072,-.231])box(dark,1.154,a,z,.01,.024,.031)
 }
 for(const z of [.055,-.263,-.315]){
  ring(deep,1.155,z,.035,.015)
  ring(steel,1.159,z,.016,.009)
 }
 ring(alloy,1.174,-.354,.027,.059)
 bolts(1.174,-.354,96,.008)
 ring(deep,1.148,-.383,.038,.06)
 lathe(steel,[[1.145,-.393,.6],[1.135,-.408],[1.087,-.424],[1.03,-.426,.7],[1.002,-.419,.48],[1.003,-.32,.22]],144)
 lathe(black,[[.10,-.228,.26],[.32,-.231,.23],[.443,-.324,.31],[.476,-.51,.64],[.48,-.634,.76],[.389,-.634,.5],[.255,-.618,.5],[.043,-.618,.38]])
 ring(dark,.487,-.597,.022,.021)
 ring(steel,.415,-.637,.011,.036)
 lathe(dark,[[.088,-.627],[.093,-.695],[.073,-.7],[.06,-.696,.24],[.06,-.626,.16]])

 for(let i=0;i<44;i++)grid(5,7,(u,x)=>[...polar(.356+.65*x,i*tau/44-.18*x-.19*u,-.24-.12*u-.037*x),.19+.18*u],dark)
 for(let i=0;i<12;i++)grid(6,7,(u,x)=>[...polar(.455+.575*x,i*tau/12+.065*x+.046*sin(pi*u),-.372-.26*u+.22*x*u),.46+.31*sin(pi*x)],dark)
 ring(steel,.537,-.574,.085,.069)
 bolts(.537,-.572,48,.011)
 for(let k=0;k<12;k++){
  const h=tau*(k+.5)/12
  for(let j=0;j<4;j++){
   const a=h+(j-1.5)*.021
   rod(steel,polar(1.13,a,-.395),polar(.52,a+.03,-.594),.009,7)
  }
  for(const z of [-.025,-.199]){
   box(deep,1.15,h,z,.01,.067,.039)
   for(let j of [-1,1])rod(steel,polar(1.151,h+.019*j,z),polar(1.158,h+.019*j,z),.005,6)
  }
 }
 for(const a of [-.21,1.88,2.89,-1.47]){
  for(let j=0;j<2;j++){
   const h=a+j*.016
   pipe(j===0?dark:steel,.006,[[1.138,h,.106],[1.163,h,.081],[1.163,h,.046],[1.168,h+.032,-.032],[1.164,h+.041,-.168],[1.163,h+.055,-.214],[1.162,h+.055,-.27],[1.145,h+.055,-.293]],16,7)
  }
  for(let [off,z] of [[0,.029],[.038,-.121],[.055,-.227]])box(steel,1.163,a+off+.008,z,.023,.042,.013)
 }
 const casing=finish()
 // Low- and high-pressure compressor with open inspection sector
 spool(-.613,-1.426,.252,.35,.224,.098,10)
 const cutoff=.20,arc=tau-1.42
 lathe(steel,[[.423,-.621,.37],[.519,-.62,.65],[.509,-.771],[.488,-1.209],[.479,-1.416,.76],[.44,-1.43,.56]],106,cutoff+1.42,arc)
 function flange(r,z,l=tau,a=0,m=alloy){
  ring(deep,r-.018,z,.065,.037,90,a,l)
  ring(m,r,z,.039,.037,90,a,l)
  ring(dark,r+.001,z,.004,.005,90,a,l)
  bolts(r,z-.009,Math.round(51*l/tau),.0085,light,a,l)
 }
 flange(.557,-.647)
 flange(.529,-.93,arc,1.62)
 flange(.518,-1.286,arc,1.62,steel)
 flange(.52,-1.413)
 for(let i=0;i<28;i++){
  const a=1.62+i*arc/28
  box(steel,.492,a,-1.068,.022,.021,.675)
  box(light,.514,a,-.797,.022,.019,.19)
  box(alloy,.51,a,-1.2,.018,.024,.105)
  rod(dark,polar(.502,a,-.894),polar(.55,a,-.894),.012,8)
  rod(hot,polar(.548,a,-.894),polar(.552,a,-.894),.011,6)
 }
 for(let z of [-.741,-.773,-1.18,-1.233]) ring(nickel,.518,z,.016,.018,100,1.62,arc)
 for(let a of [.196,1.622]){
  box(light,.48,a,-1.028,.04,.019,.72)
  for(let i=0;i<7;i++)rod(dark,polar(.499,a,-.712-.099*i),polar(.514,a,-.712-.099*i),.007,6)
 }
 function module(a,z,r,h,w,l,m){
  box(deep,r,a,z,h,w,l)
  box(m,r+h*.055,a,z,h,w*.95,l*.945)
  box(dark,r+h*.565,a,z,.012,w*.83,l*.81)
  for(let i=0;i<6;i++)box(steel,r+h*.629,a,z+(i-2.5)*l*.118,.012,w*.79,l*.051)
  for(let i of [-1,1]) for(let j of [-1,1])rod(light,polar(r+h*.529,a+i*w*.408/r,z+j*l*.398),polar(r+h*.655,a+i*w*.408/r,z+j*l*.398),.0075,6)
 }
 function tank(m,r,a,z,w,h){
  rod(m,polar(r,a,z),polar(r,a,z-h),w,18)
  for(const x of [.1,.8])rod(light,polar(r,a,z-x*h),polar(r,a,z-(x+.065)*h),w+.005,18)
  rod(steel,polar(r,a,z-h),polar(r,a,z-h-.018),w*.85,20)
  rod(black,polar(r,a,z-h-.018),polar(r,a,z-h-.028),w*.46,9)
 }
 for(let [a,z] of [[-.35,-.983],[-.82,-.86],[-1.85,-1.122],[2.5,-1.17],[2.11,-.805]])module(a,z,.567,.134,.206,.32,nickel)
 tank(steel,.605,-.072,-.76,.062,.358)
 tank(nickel,.58,-1.39,-.821,.098,.42)
 tank(steel,.605,1.87,-.723,.054,.507)
 for(let [a,m] of [[-.55,alloy],[-1.58,light],[2.69,hot],[3.32,steel],[1.68,steel]]){
  for(let j=0;j<3;j++){
   const h=a+.051*j
   pipe(j===2?dark:m,j===2?.014:.008,[[.532,h,-.66],[.584,h,-.686],[.581,h,-.86],[.598,h-.115,-1.01],[.659,h-.157,-1.221],[.586,h-.37,-1.349],[.514,h-.375,-1.377]])
  }
 }
 function bearing(z,r,sign,m){
  lathe(dark,[[r,z,.52],[r-.012,z+sign*.012],[r*.66,z+sign*.012,.63],[r*.62,z+sign*.013,.53],[r*.26,z+sign*.014,.46],[r*.15,z+sign*.009,.22],[.001,z,.34]],80)
  for(const f of [.88,.73,.47,.29])ring(m,r*f,z+sign*.016,.008,.013,64)
  for(let i=0;i<24;i++){
   let a=tau*i/24
   rod(black,polar(r*.805,a,z),polar(r*.805,a,z+sign*.018),.012,8)
   rod(light,polar(r*.805,a,z+sign*.018),polar(r*.805,a,z+sign*.021),.008,6)
  }
 }
 bearing(-.614,.251,1,steel)
 bearing(-1.416,.343,-1,steel)
 for(let j=0;j<4;j++){
  const h=-.255-.034*j,z=-.721-.037*j
  pipe([hot,steel,dark,steel][j],.008,[[.59,h,-1.314],[.609,h,-1.273],[.667,h,-1.219],[.677,h,-1.031],[.684,h-.18,-.96],[.682,h-.226,-.847],[.63,h-.298,z],[.617,h-1.01,z-.023],[.552,h-1.18,z-.05]],32,7)
 }
 for(let a of [-1.19,1.615,-.01,2.43])for(let j of [0,1]){
  const h=a+j*.035
  pipe(j?light:dark,.009,[[.529,h,-.675],[.601,h,-.697],[.632,h,-.778],[.635,h,-.875],[.622,h+.142,-.986],[.617,h+.142,-1.17],[.556,h+.12,-1.36],[.514,h+.04,-1.372]],21)
  for(let z of [-.773,-.889])rod(nickel,polar(.622,h,z),polar(.649,h,z),.016,6)
 }
 const compressor=finish()
 // Annular combustor liner, fuel manifold, injectors
 lathe(nickel,[[.02,-1.44,.34],[.298,-1.44,.53],[.376,-1.507],[.397,-1.619],[.395,-1.753],[.37,-1.892,.67],[.29,-1.924,.43],[.01,-1.924,.26]])
 lathe(steel,[[.041,-1.442,.35],[.458,-1.446],[.487,-1.515],[.489,-1.721],[.461,-1.91],[.32,-1.935,.51]],91,1.62,arc)
 for(let i=0;i<7;i++){
  const z=-1.52-i*.051
  ring(hot,.402,z,.031,.023,40,.19,1.45)
  for(let j=0;j<17;j++)rod(black,polar(.395,.213+j*.084,z),polar(.404,.213+j*.084,z),.007,7)
 }
 flange(.518,-1.467)
 flange(.498,-1.918)
 for(let z of [-1.537,-1.577,-1.81]) ring(steel,.505,z,.024,.019,90,1.62,arc)
 ring(hot,.535,-1.612,.021,.02,92,1.62,arc)
 for(let i=0;i<19;i++){
  const h=1.65+i*arc/19
  rod(deep,polar(.48,h,-1.744),polar(.51,h,-1.744),.04,10)
  rod(alloy,polar(.509,h,-1.744),polar(.541,h,-1.744),.031,6,.026)
  rod(dark,polar(.539,h,-1.744),polar(.569,h,-1.744),.018,8)
  pipe(light,.009,[[.562,h,-1.744],[.582,h,-1.738],[.585,h,-1.686],[.55,h+.081,-1.61],[.524,h+.081,-1.61]],12)
  box(steel,.487,h,-1.806,.024,.024,.139)
 }
 bearing(-1.444,.323,1,nickel)
 bearing(-1.928,.302,-1,hot)
 for(let j=0;j<5;j++){
  const a=.242+.311*j
  rod(steel,polar(.391,a,-1.821),polar(.398,a,-1.57),.009,7)
 }
 const combustion=finish()
 // Turbine stages, exhaust guide vanes, exhaust cone
 spool(-1.949,-2.61,.324,.276,.118,.218,8,nickel)
 lathe(dark,[[.44,-1.94,.45],[.47,-1.97],[.485,-2.159],[.535,-2.554],[.543,-2.62],[.501,-2.635,.54]],100,1.62,arc)
 for(let i=0;i<6;i++){
  const r=.49+i*.008,z=-2.007-i*.095
  ring(i%2===0?steel:nickel,r,z,.062,.016,100,1.62,arc)
  ring(dark,r+.002,z,.012,.007,100,1.62,arc)
 }
 for(let i=0;i<28;i++){
  const a=1.625+i*arc/28
  rod(steel,polar(.486,a,-2.068),polar(.539,a,-2.583),.011,7)
  box(light,.545,a,-2.561,.02,.025,.052)
 }
 flange(.512,-1.976)
 flange(.579,-2.634)
 lathe(steel,[[.496,-2.6,.33],[.554,-2.644],[.562,-2.761],[.552,-2.873],[.51,-3.026,.78],[.504,-3.027,.61],[.492,-2.893,.49],[.476,-2.764,.29],[.475,-2.62,.23]],132)
 ring(dark,.566,-2.779,.026)
 ring(light,.566,-2.785,.007)
 bolts(.562,-2.738,66,.006,deep)
 for(let i=0;i<18;i++){
  const a=i*tau/18
  grid(4,3,(u,x)=>[...polar(.204+.286*x,a+.115*u,-2.623-.159*u),.3+.38*u],dark)
  lathe(deep,[[.553,-2.872],[.511,-3.023]],1,a,.004)
 }
 lathe(nickel,[[.004,-2.616,.29],[.27,-2.618,.39],[.272,-2.761,.48],[.242,-2.969,.77],[.18,-3.132,.88],[.078,-3.301],[.038,-3.337],[.012,-3.341,.54],[.001,-3.342,.4]],94)
 ring(dark,.231,-3.005,.009,.009)
 bearing(-1.948,.321,1,nickel)
 for(let j=0;j<3;j++){
  const a=-.218-j*.041
  pipe([light,dark,hot][j],.008,[[.49,a,-2],[.528,a,-2.066],[.557,a-.14,-2.128],[.559,a-.182,-2.29],[.57,a-.229,-2.344],[.575,a-.39,-2.531],[.54,a-.379,-2.59]])
 }
 for(let i=0;i<8;i++){
  const a=1.69+i*.54
  box(nickel,.52,a,-2.303,.042,.059,.166)
  for(let z of [-2.235,-2.36])rod(dark,polar(.535,a,z),polar(.557,a,z),.012,6)
 }
 const turbine=finish()
 return [casing,fan,compressor,combustion,turbine]
}
export {build}
