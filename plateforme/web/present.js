// Mode présentation : sommaire fixe à gauche, un clic (ou →) fait apparaître l'information suivante,
// puis passe à la page suivante. « Découvrir » le lance, Échap le quitte. Le site normal ne change pas.
(() => {
 const body=document.body,site=document.getElementById('site'),main=document.getElementById('publicMain');
 if(!site||!main)return;
 // Parties et sous-parties, dans l'ordre du sommaire de la soutenance.
 const PARTS=[
  ['Ouverture',[['mission','Mission'],['equipe','Équipe'],['parcours','Notre parcours']]],
  ['Le moteur et la valeur',[['recherche','Le moteur'],['marche','La valeur']]],
  ['Nos engagements',[]],
  ['Données et architecture',[['architecture','Architecture'],['technique','Les données'],['technique/signaux','Les signaux']]],
  ['Modèles et choix',[['technique/modeles','Les modèles'],['technique/resultats','Les résultats']]],
  ['Démonstration',[['demo','Les scénarios'],['demo/valeur','AeroLease'],['demo/entretien','SkyWay'],['app/accueil','Espace client']]],
  ['Les preuves',[['technique/indicateurs','Les indicateurs'],['technique/tests','Les tests']]],
  ['Limites et transmission',[['technique/limites','Les limites'],['transmission','Transmission']]]
 ];
 const ORDER=PARTS.flatMap(([,pages])=>pages.map(([route])=>route));
 // Ce qui apparaît clic après clic sur chaque page (dans l'ordre). Le titre reste toujours visible.
 const BUILDS={
  equipe:['.photoBlock','.org > *'],
  parcours:['.defenceGrid > *','.callout'],
  marche:['.market > .navyBox','.market > .explained'],
  architecture:['.archDiagram > svg > .bstep','.archKey'],
  technique:['.dataKey','.dataTable','.callout'],
  'technique/signaux':['.steps > article'],
  'technique/modeles':['.mlfig > svg > .bstep'],
  'technique/resultats':['.rankingBox','.performance > .navyBox','.callout'],
  demo:['.callout','.sceneGrid > *'],
  'technique/indicateurs':['.defenceLead','.fold'],
  'technique/tests':['.defenceLead','.testDuo > *'],
  'technique/limites':['.protocolGaps','.limitDuo > *','.callout'],
  transmission:['.duo > *','.callout']
 };
 // Pages où le clic passe de lui-même à l'onglet suivant quand le premier est fini.
 const AUTO_TABS=['technique/modeles'];
 const KEY='apPresent';
 let pending='none';
 const route=()=>location.hash.slice(1)||'mission';
 const sectionOf=r=>site.querySelector('[data-page="'+r+'"]');
 const isOn=()=>body.classList.contains('present');

 // Sommaire latéral.
 const nav=document.createElement('nav');
 nav.id='presentNav';
 nav.setAttribute('aria-label','Sommaire de la présentation');
 let html='<div class="pnBrand">Aero Predict</div><ol class="pnParts">';
 PARTS.forEach(([title,pages],i)=>{
  html+='<li class="pnPart" data-part="'+i+'"><div class="pnPartTitle"><span>'+(i+1)+'</span>'+title+(pages.length?'':' <em>à l’oral</em>')+'</div>';
  if(pages.length){
   html+='<ol class="pnPages">';
   for(const [r,label] of pages)html+='<li><a href="#'+r+'" data-present-go="'+r+'">'+label+'</a></li>';
   html+='</ol>';
  }
  html+='</li>';
 });
 html+='</ol><div class="pnFoot"><button type="button" data-present-step="-1" aria-label="Précédent">‹</button><span class="pnCount"></span><button type="button" data-present-step="1" aria-label="Suivant">›</button><button type="button" class="pnQuit" data-present-quit="" title="Quitter la présentation (Échap)" aria-label="Quitter la présentation">✕</button></div>';
 nav.innerHTML=html;
 body.appendChild(nav);
 // Retour depuis l'espace client, qui a son propre menu.
 const back=document.createElement('button');
 back.id='presentBack';back.type='button';back.textContent='Revenir à la présentation ›';
 body.appendChild(back);

 // Regroupe une fois les morceaux de SVG qui doivent apparaître ensemble.
 function prepare(section){
  if(!section||section.dataset.prepared)return;
  section.dataset.prepared='1';
  const wrap=(svg,startsGroup)=>{
   let group=null;
   for(const node of [...svg.children]){
    if(/^(defs|title|desc)$/i.test(node.tagName))continue;
    if(!group||startsGroup(node)){group=document.createElementNS('http://www.w3.org/2000/svg','g');group.setAttribute('class','bstep');svg.appendChild(group)}
    group.appendChild(node);
   }
  };
  // Architecture : la chaîne d'entraînement, puis la chaîne de démonstration.
  section.querySelectorAll('.archDiagram > svg').forEach(svg=>wrap(svg,n=>n.classList?.contains('lane')));
  // Modèles : l'entrée, puis chaque modèle (une carte par clic).
  section.querySelectorAll('.mlfig > svg').forEach(svg=>wrap(svg,n=>n.classList?.contains('card')));
 }
 const visible=el=>!el.closest('[hidden]')&&el.getClientRects().length>0;
 function steps(section){
  const list=[];
  for(const sel of BUILDS[section.dataset.page]||[])section.querySelectorAll(sel).forEach(el=>{if(!list.includes(el))list.push(el)});
  return list;
 }
 // Cache tout (« none ») ou montre tout (« all ») sur la page courante.
 function reset(mode){
  const section=sectionOf(route());
  if(!section)return;
  prepare(section);
  for(const el of steps(section)){el.dataset.bstep='';el.classList.toggle('bhide',mode!=='all')}
 }
 // Page réellement affichée (et non l'adresse, qui change avant l'affichage lors d'un double appui).
 const shownPage=()=>site.hidden?route():(site.querySelector('[data-page]:not([hidden])')?.dataset.page||route());
 // Pages hors parcours ouvertes en cours de route : on les rattache à leur page du parcours.
 const PARENT={capteurs:'recherche','recherche/compresseur':'recherche'};
 let last=0;
 const indexOf=r=>{const i=ORDER.indexOf(r);if(i>=0)return i;if(PARENT[r])return ORDER.indexOf(PARENT[r]);return -1};
 function next(){
  const page=shownPage(),section=sectionOf(page);
  if(section&&ORDER.includes(page)){
   const hidden=steps(section).find(el=>el.classList.contains('bhide')&&!el.closest('[hidden]'));
   if(hidden){hidden.classList.remove('bhide');return}
   // Modèles : après le machine learning, le clic suivant ouvre l'onglet du deep learning.
   if(AUTO_TABS.includes(page)){
    const waiting=steps(section).find(el=>el.classList.contains('bhide')&&el.closest('[data-panel][hidden]'));
    const panel=waiting?.closest('[data-panel][hidden]');
    const tab=panel&&section.querySelector('[data-switch="'+panel.dataset.panel+'"][data-choice="'+panel.dataset.choice+'"]');
    if(tab){tab.click();waiting.classList.remove('bhide');return}
   }
  }
  let i=indexOf(page);
  if(i<0)i=last;
  if(ORDER[i+1]){pending='none';go(ORDER[i+1])}
 }
 function prev(){
  const page=shownPage(),section=sectionOf(page);
  if(section&&ORDER.includes(page)){
   const shown=steps(section).filter(el=>!el.classList.contains('bhide')&&visible(el));
   if(shown.length){shown.at(-1).classList.add('bhide');return}
   // Modèles : revenir à l'onglet du machine learning avant de quitter la page.
   if(AUTO_TABS.includes(page)){
    const done=steps(section).find(el=>!el.classList.contains('bhide')&&el.closest('[data-panel][hidden]'));
    const panel=done?.closest('[data-panel][hidden]');
    const tab=panel&&section.querySelector('[data-switch="'+panel.dataset.panel+'"][data-choice="'+panel.dataset.choice+'"]');
    if(tab){tab.click();return}
   }
  }
  const i=ORDER.indexOf(page);
  // Depuis une page hors parcours, ← ramène à la page du parcours dont elle dépend.
  if(i<0){const base=indexOf(page)>=0?indexOf(page):last;pending='all';go(ORDER[base]);return}
  if(i>0){pending='all';go(ORDER[i-1])}
 }
 function sync(){
  const r=route(),inApp=r.startsWith('app/');
  body.classList.toggle('presentApp',isOn()&&inApp);
  const i=indexOf(r);
  if(i>=0)last=i;
  const mark=i>=0?ORDER[i]:r;
  nav.querySelectorAll('[data-present-go]').forEach(a=>{if(a.dataset.presentGo===mark)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current')});
  nav.querySelectorAll('.pnPart').forEach(li=>li.classList.toggle('active',!!li.querySelector('[aria-current]')));
  nav.querySelector('.pnCount').textContent=i>=0?(i+1)+' / '+ORDER.length:'';
  if(isOn()&&!inApp)reset(pending);
  pending='none';
 }
 // Ouvre une page entièrement masquée, même si c'est la page déjà affichée.
 function open(r){
  pending='none';
  if(route()===r){go(r);sync()}else go(r);
 }
 function start(r){
  body.classList.add('present');
  sessionStorage.setItem(KEY,'1');
  pending='none';
  if(route()===r)sync();else go(r);
 }
 function quit(){
  body.classList.remove('present','presentApp');
  sessionStorage.removeItem(KEY);
  site.querySelectorAll('.bhide').forEach(el=>el.classList.remove('bhide'));
 }
 window.addEventListener('hashchange',()=>setTimeout(sync));
 window.addEventListener('DOMContentLoaded',()=>{if(sessionStorage.getItem(KEY))body.classList.add('present');setTimeout(sync)});
 if(sessionStorage.getItem(KEY))body.classList.add('present');

 document.addEventListener('click',ev=>{
  const startBtn=ev.target.closest('[data-present-start]');
  if(startBtn){ev.preventDefault();start(startBtn.dataset.presentStart||'equipe');return}
  if(!isOn())return;
  const goLink=ev.target.closest('[data-present-go]');
  if(goLink){ev.preventDefault();goLink.blur();open(goLink.dataset.presentGo);return}
  const step=ev.target.closest('[data-present-step]');
  if(step){ev.preventDefault();step.blur();step.dataset.presentStep==='1'?next():prev();return}
  if(ev.target.closest('[data-present-quit]')){ev.preventDefault();quit();return}
  if(ev.target===back){ev.preventDefault();const i=ORDER.indexOf(route());pending='none';go(i>=0&&ORDER[i+1]?ORDER[i+1]:'technique/indicateurs');return}
  // Un clic dans la page avance, sauf sur un contrôle ou une zone interactive (démos, graphiques, 3D).
  if(!main.contains(ev.target)||route().startsWith('app/'))return;
  if(ev.target.closest('a,button,input,select,textarea,label,summary,details,canvas,[role="tab"],[data-switch],.stage,.signalChart,.modelCard,.cutaway,.heroMotor,.rankingBox'))return;
  if(getSelection&&String(getSelection()).length)return;
  next();
 });
 // Phase de capture : passe avant la navigation habituelle par flèches.
 document.addEventListener('keydown',ev=>{
  if(!isOn()||ev.metaKey||ev.ctrlKey||ev.altKey)return;
  if(route().startsWith('app/'))return;
  if(ev.key==='Escape'){quit();return}
  // Les champs de saisie gardent toutes leurs touches.
  if(ev.target.closest('textarea,select,[contenteditable="true"],input:not([type="range"]):not([type="checkbox"]):not([type="radio"])'))return;
  const remote=ev.key==='PageDown'||ev.key==='PageUp';
  // Les flèches et Espace restent aux contrôles qui s'en servent (3D, curseurs) ; la télécommande passe partout.
  if(!remote&&ev.target.closest('canvas,input[type="range"],[role="slider"]'))return;
  const fwd=ev.key==='ArrowRight'||ev.key==='PageDown'||(ev.key===' '&&!ev.target.closest('button,a,summary,input'));
  const bwd=ev.key==='ArrowLeft'||ev.key==='PageUp';
  if(!fwd&&!bwd)return;
  ev.preventDefault();ev.stopImmediatePropagation();
  fwd?next():prev();
 },true);
})();
