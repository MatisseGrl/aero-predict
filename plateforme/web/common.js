// Parcours de soutenance : les annexes restent accessibles depuis le sommaire.
window.PUBLIC_PAGE_ORDER = [
 'mission', 'equipe', 'parcours', 'recherche', 'marche', 'engagements',
 'architecture', 'technique', 'technique/signaux', 'technique/modeles',
 'technique/resultats', 'demo', 'demo/valeur', 'demo/entretien',
 'technique/indicateurs', 'technique/tests', 'technique/limites', 'transmission'
];
window.api=async(path,body,method=body===undefined?'GET':'POST',blob=false)=>{
 const multipart=body instanceof FormData;
 let res;
 try {
  res=await fetch('/api/'+path,{method,credentials:'same-origin',cache:'no-store',
   signal:AbortSignal.timeout(120000),headers:body!==undefined&&!multipart?{'Content-Type':'application/json'}:{},
   body:multipart?body:JSON.stringify(body)});
 }catch{throw Error('Serveur inaccessible. Vérifiez la connexion et réessayez.')}
 if(res.ok&&blob)return res.blob();
 if(res.status===204)return;
 const data=await res.json().catch(()=>null);
 if(!res.ok||!data){
  const detail=data?.detail||data?.error;
  throw Object.assign(Error(typeof detail==='string'?detail:res.status===422?'Vérifiez les champs demandés.':'Service momentanément indisponible. Réessayez.'),{status:res.status});
 }
 return data;
};
window.icon=(id,size=20)=>'<svg aria-hidden="true" width="'+size+'" height="'+size+'" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'+(AP.icons[id]||AP.icons.info)+'</svg>';
window.brand=(dark=false)=>'<a class="brand'+(dark?' dark':'')+'" href="#mission"><span class="ico">'+icon('fan',29)+'</span>Aero Predict</a>';
window.photo=key=>AP.images[key];
window.go=route=>location.hash==='#'+route?routePage():location.hash=route;
(() => {
 const site=document.getElementById('site'),app=document.getElementById('app');
 const reduced=matchMedia('(prefers-reduced-motion: reduce)');
 const appear=(item,delay=0)=>{
  if(reduced.matches||!item.animate)return;
  item.animate([{opacity:0,translate:'0 13px'},{opacity:1,translate:'0 0'}],{duration:500,delay,easing:'cubic-bezier(.2,.8,.2,1)',fill:'backwards'});
 };
 const observer='IntersectionObserver' in window?new IntersectionObserver(entries=>{
  for(const entry of entries)if(entry.isIntersecting){
   observer.unobserve(entry.target);
   appear(entry.target);
  }
 }):null;
 function enter(view){
  observer?.disconnect();
  if(reduced.matches||!view)return;
  let delay=0;
  const elements=view.querySelectorAll('.region > *, .openingBody > *, .heroMotor, .introFoot, .headline, .demoBack, .pageIn > :not(.duo,.headline,.demoBack), .pageIn > .duo > :not([hidden]), .trail');
  for(const node of elements){
   const rect=node.getBoundingClientRect();
   if(!rect.height)continue;
   if(rect.top>=window.innerHeight)observer?.observe(node);
   else{appear(node,delay);delay=Math.min(210,delay+55)}
  }
 }
 if('scrollRestoration' in history)history.scrollRestoration='manual';
 window.routePage=()=>{
  const path=location.hash.slice(1)||'mission',pro=path.startsWith('app/');
  if(!pro&&!app.hidden)window.Enterprise?.close();
  site.hidden=pro;app.hidden=!pro;
  if(pro){document.title='Espace entreprise · Aero Predict';Enterprise.open(path.slice(4))}
  else showPublic(path);
  window.scrollTo(0,0);
  // L'espace entreprise s'affiche net d'emblée : pas de fondu carte par carte (réservé à la landing).
  enter(pro?null:site.querySelector('[data-page]:not([hidden])'));
 };
 window.addEventListener('hashchange',routePage);
 window.addEventListener('DOMContentLoaded',routePage);
})();
