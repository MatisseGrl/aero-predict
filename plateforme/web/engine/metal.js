import * as T from 'three'
const vertexShader=`
 attribute vec4 tint;
 attribute float cavity;
 attribute vec2 surface;
 varying vec3 vNorm;
 varying float occ;
 varying vec3 local;
 varying vec3 toEye;
 varying vec4 metal;
 varying vec2 coat;
 void main(){
   vec4 p=modelViewMatrix*vec4(position,1.);
   gl_Position=projectionMatrix*p;
   toEye=-p.xyz;
   local=position;
   vNorm=normalMatrix*normal;
   metal=tint;
   occ=cavity;
   coat=surface;
 }
`
const fragmentShader=`
 varying vec3 vNorm;
 varying float occ;
 varying vec3 local;
 varying vec3 toEye;
 varying vec4 metal;
 varying vec2 coat;
 uniform float selectedPart;
 uniform float inspect;
 uniform float focus;

 float sat(float x){return clamp(x,0.,1.);}
 float hash12(vec2 p){
   vec3 q=fract(vec3(p.xyx)*.1031);
   q+=dot(q,q.yzx+33.33);
   return fract((q.x+q.y)*q.z);
 }
 float strip(vec3 r,vec3 aim,vec3 right,vec2 size,float blur){
   vec3 axis=normalize(aim);
   vec3 up=normalize(cross(right,axis));
   vec2 xy=abs(vec2(dot(r,cross(axis,up)),dot(r,up)));
   vec2 d=max(xy-size,0.);
   return smoothstep(.02,.38,dot(axis,r))*exp(-dot(d,d)/(blur*blur));
 }
 vec3 studio(vec3 r,float rough){
   float b=rough*rough*.87+.022;
   float f=1./(1.+rough*rough*8.);
   vec3 c=vec3(.011,.013,.017)+vec3(.05,.06,.076)*(r.y*.5+.5)+inspect*vec3(.04);
   const vec3 X=vec3(1.,0.,0.);
   const vec3 Y=vec3(0.,1.,0.);
   c+=vec3(1.,.975,.948)*strip(r,vec3(-.57,.79,.43),vec3(.87,.41,0.),vec2(.59,.195),b+.105)*3.47*f;
   c+=vec3(.72,.86,1.)*strip(r,vec3(.76,.44,-.46),vec3(.3,1.,.32),vec2(.63,.106),b+.033)*3.4*f;
   c+=vec3(.97,.98,1.)*strip(r,vec3(.83,-.69,.55),vec3(-.06,.92,.01),vec2(.346,.13),b+.08)*1.84*f;
   c+=vec3(.39,.64,1.)*strip(r,vec3(-.88,-.36,-.57),Y,vec2(.57,.118),b+.052)*2.8*f;
   c+=vec3(.72,.81,1.)*strip(r,vec3(.08,-.95,-.57),X,vec2(.61,.061),b+.023)*1.9*f;
   c+=vec3(.92,.97,1.)*strip(r,vec3(-.08,.975,-.65),X,vec2(.81,.125),b+.036)*4.3*f;
   c+=vec3(.82,.92,1.)*strip(r,vec3(-.55,-.039,.86),vec3(.17,1.,0.),vec2(.39,.043),b+.02)*1.95*f;
   return c;
 }
 void main(){
   vec3 n=normalize(vNorm);
   vec3 v=normalize(toEye);
   if(dot(v,n)<0.)n=-n;
   float fres=pow(1.-sat(dot(n,v)),4.);
   float rough=coat.x/255.;
   vec3 base=pow(metal.rgb,vec3(2.));
   vec3 refl=reflect(-v,n);
   float ao=metal.a;
   float r=length(local.xy);
   float a=atan(local.y,local.x);
   float grain=hash12(gl_FragCoord.xy)-.5;
   float brushed=hash12(vec2(floor(r*1211.+local.z*1610.),floor(a*9.)))-.5;
   float micro=grain*.032+brushed*.034;
   rough+=micro*.35;
   float key=sat(dot(n,normalize(vec3(-.47,.72,.69))));
   float fill=sat(dot(n,normalize(vec3(.79,-.08,.44))));
   float rim=sat(dot(n,normalize(vec3(.42,.54,-.74))));
   vec3 spec=studio(refl,rough);
   vec3 ambient=vec3(.04,.053,.08)*(1.+n.y*.52)+vec3(.239*key+.053*fill)+vec3(.32,.43,.58)*rim+inspect*.08;
   float type=floor(coat.y+.5);
   if(type==2.){
    spec*=.69;
    vec3 cyan=vec3(.195,.411,.734);
    spec+=cyan*pow(sat(dot(refl,normalize(vec3(-.69,.13,.67)))),17.)*.42;
    spec+=vec3(.53,.71,.99)*pow(sat(dot(refl,normalize(vec3(.34,-.1,.94)))),34.)*.21;
    ao*=.4+.6*smoothstep(-.154,.159,local.z);
    ambient+=vec3(.058);
   } else if(type==3.){
    float cell=sin(a*774.)*sin(local.z*791.);
    ao*=.50+.035*cell;
   } else if(type==4.){
    float c=sin((a+local.z)*253.)*sin((a-local.z)*253.);
    ao*=.84+.035*c;
    spec*=.34;
   } else if(type==5.){
    micro*=1.39;
    float steelGrain=hash12(vec2(floor(local.z*830.+r*550.),floor(a*3.)))-.5;
    micro+=.036*steelGrain;
    float panel=hash12(vec2(floor(a*1.909859),.49))-.5;
    micro+=panel*.033;
    spec+=vec3(.08,.255,.51)*strip(refl,vec3(-.87,.023,-.54),vec3(.17,1.,0.),vec2(.41,.069),.104);
    float seam=abs(fract(a*1.909859+.5)-.5);
    float w=max(.0002,fwidth(seam));
    ao*=.52+.48*smoothstep(.002-w,.002+w,seam);
    spec*=.74;
   }
   vec3 color=base*ambient+spec*(base+vec3(.026))+spec*fres*.38;
   if(type==4.){
    color+=vec3(.006,.026,.057)*pow(sat(dot(refl,normalize(vec3(.11,.87,-.67)))),8.);
   }
   if(type==1.)color=vec3(.83,.88,.94)*(.68+.32*key);
   color*=ao*(1.+micro)*(.14+.86*pow(occ,2.25));
   color+=vec3(.00195,.00242,.00331)*(1.-sat(ao*.88));
   color=mix(color,color*vec3(.54,.91,1.34)+vec3(.012,.13,.31)*(fres+.4),selectedPart);
   color*=1.-.56*(focus-selectedPart);
   color=1.-exp(-color*1.04);
   gl_FragColor=vec4(color,1.);
   #include <colorspace_fragment>
 }
`
function metal(inspect){
 return new T.ShaderMaterial({vertexShader,fragmentShader,uniforms:{selectedPart:{value:0},focus:{value:0},inspect:{value:+inspect}},side:T.DoubleSide})
}
export {metal}
