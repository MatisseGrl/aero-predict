// Mode présentation : un clic (ou →) fait apparaître l'information suivante, puis passe à la diapositive
// suivante. Le sommaire s'ouvre en glissant la souris sur le bord gauche. « Découvrir » lance, Échap quitte.
// L'ordre suit la répétition du 16/12 : l'architecture sert de fil conducteur et se complète à chaque retour.
(() => {
 const body=document.body,site=document.getElementById('site'),main=document.getElementById('publicMain');
 if(!site||!main)return;
 // Nœuds du schéma d'architecture déjà visibles à l'arrivée, puis ceux qui apparaissent clic après clic.
 const A1=['Données NASA'],A2=[...A1,'Nettoyer','Normaliser','Lisser'],A3=[...A2,'Comparer'];
 // Diapositives : [page, libellé du sommaire, partie, options].
 const SLIDES=[
  ['mission','Mission',0],
  ['equipe','Équipe',0],
  ['parcours','Notre parcours',0],
  ['architecture','Architecture · données NASA',1,{arch:[[],[['Données NASA']]]}],
  ['technique','Les données',1],
  ['recherche','Le moteur',1],
  ['capteurs','Les 21 capteurs',1],
  ['architecture','Architecture · préparer',2,{arch:[A1,[['Nettoyer'],['Normaliser'],['Lisser']]]}],
  ['technique/signaux','Les signaux',2],
  ['architecture','Architecture · comparer',3,{arch:[A2,[['Comparer']]]}],
  ['technique/modeles','Les modèles',3],
  ['technique/resultats','Les résultats',3],
  ['architecture','Architecture · retenir',3,{arch:[A3,[['Retenir'],['Enregistrer'],['lane2'],['role:api'],['role:db'],['role:blob'],['key']]]}],
  ['technique/indicateurs','Les indicateurs',4],
  ['demo','Les scénarios',5],
  ['demo/entretien','SkyWay',5],
  ['marche','La valeur',5],
  ['demo/valeur','AeroLease',5],
  ['technique/tests','Les tests',6],
  ['app/accueil','Espace client',7]
 ];
 const PARTS=['Ouverture','Les données','Préparer les signaux','Modèles et choix','Les indicateurs','Démonstration','Les preuves','Espace client'];
 // Pages retirées du parcours oral, gardées au sommaire en attendant confirmation.
 const ASIDE=[['technique/limites','Les limites'],['transmission','Transmission']];
 // Ce qui apparaît clic après clic sur chaque page. Un tableau groupe plusieurs éléments dans un même clic.
 const BUILDS={
  equipe:['.photoBlock','.org > *'],
  parcours:['.defenceGrid > *','.callout'],
  technique:['.dataKey','.dataTable','.callout'],
  capteurs:['.sensorCols > *','.callout'],
  'technique/signaux':['.steps > article'],
  'technique/modeles':['.mlfig > svg > .bstep','.optunaNote'],
  'technique/resultats':['.rankingBox','.performance > .navyBox','.callout'],
  'technique/indicateurs':['.defenceLead','.fold'],
  demo:['.callout','.sceneGrid > *'],
  marche:['.market > .navyBox','.market > .explained'],
  // AeroLease : la valeur de A, puis celle de B (et l'écart), puis les deux pourcentages de vie restante, puis le rapport qualité-prix.
  'demo/valeur':['.compare .lifeCard:first-child .worth',['.revealHdr','.compare .lifeCard:last-child .worth'],['.lifeTop','.lifeBar','.truth'],'.qp'],
  // Tests : le bandeau IVVQ, puis une étape par clic (intégration, vérification, validation, qualification).
  'technique/tests':['.defenceLead','.ivvqWide > .recapTile'],
  'technique/limites':['.protocolGaps','.limitDuo > *','.callout'],
  transmission:['.duo > *','.callout']
 };
 // Boutons cliqués un à un par le clic suivant, une fois la démo ouverte.
 const ACTIONS={'demo/entretien':['[data-detail=""]']};
 // Onglets parcourus dans l'ordre par le clic suivant.
 const TABS={'technique/modeles':['model',['classiques','reseaux','race']],'technique/resultats':['results',['0','1','2','3']]};
 // Étapes gardées pour la fin, une fois tous les onglets parcourus (la conclusion après les 4 jeux).
 const DEFER={'technique/resultats':['.callout']};
 const KEY='apPresent',POS='apPresentPos';
 let pos=+sessionStorage.getItem(POS)||0,pending='none';
 const route=()=>location.hash.slice(1)||'mission';
 const sectionOf=r=>site.querySelector('[data-page="'+r+'"]');
 const isOn=()=>body.classList.contains('present');
 const shownPage=()=>site.hidden?route():(site.querySelector('[data-page]:not([hidden])')?.dataset.page||route());

 // Sommaire latéral, ouvert au survol du bord gauche.
 const nav=document.createElement('nav');
 nav.id='presentNav';
 nav.setAttribute('aria-label','Sommaire de la présentation');
 let html='<div class="pnBrand">Aero Predict</div><ol class="pnParts">';
 PARTS.forEach((title,p)=>{
  html+='<li class="pnPart"><div class="pnPartTitle"><span>'+(p+1)+'</span>'+title+'</div><ol class="pnPages">';
  SLIDES.forEach(([r,label,part],i)=>{if(part===p)html+='<li><a href="#'+r+'" data-present-slide="'+i+'">'+label+'</a></li>'});
  html+='</ol></li>';
 });
 html+='<li class="pnPart pnAside"><div class="pnPartTitle"><span>·</span>Hors parcours <em>à confirmer</em></div><ol class="pnPages">';
 for(const [r,label] of ASIDE)html+='<li><a href="#'+r+'" data-present-go="'+r+'">'+label+'</a></li>';
 html+='</ol></li></ol><div class="pnFoot"><button type="button" data-present-step="-1" aria-label="Précédent">‹</button><span class="pnCount"></span><button type="button" data-present-step="1" aria-label="Suivant">›</button><button type="button" class="pnQuit" data-present-quit="" title="Quitter la présentation (Échap)" aria-label="Quitter la présentation">✕</button></div>';
 nav.innerHTML=html;
 const edge=document.createElement('div');
 edge.id='presentEdge';edge.setAttribute('aria-hidden','true');
 const back=document.createElement('button');
 back.id='presentBack';back.type='button';back.textContent='‹ Revenir à la présentation';
 body.append(nav,edge,back);
 edge.addEventListener('mouseenter',()=>body.classList.add('navOpen'));
 nav.addEventListener('mouseleave',()=>body.classList.remove('navOpen'));
 nav.addEventListener('focusin',()=>body.classList.add('navOpen'));

 // Regroupe une fois les morceaux de SVG qui doivent apparaître ensemble.
 function prepare(section){
  if(!section||section.dataset.prepared)return;
  section.dataset.prepared='1';
  // Architecture : un groupe par nœud (avec la flèche qui y entre), le titre de chaîne va avec le nœud suivant.
  section.querySelectorAll('.archDiagram > svg').forEach(svg=>{
   let group=null,lane=[],chain=0;
   for(const node of [...svg.children]){
    if(/^(defs|title|desc)$/i.test(node.tagName))continue;
    if(node.classList.contains('lane')){lane.push(node);chain++;continue}
    // Rôles de la phase 2 : hors des nœuds, révélés chacun par son clic.
    if(node.classList.contains('role'))continue;
    if(node.classList.contains('node')){
     group=document.createElementNS('http://www.w3.org/2000/svg','g');
     group.setAttribute('class','anode');
     group.dataset.label=node.querySelector('text')?.textContent.trim()||'';
     group.dataset.chain=String(chain);
     svg.appendChild(group);
     for(const l of lane)group.appendChild(l);
     lane=[];
    }
    if(group)group.appendChild(node);
   }
  });
  // Modèles : l'entrée, puis chaque modèle (une carte par clic).
  section.querySelectorAll('.mlfig > svg').forEach(svg=>{
   let group=null;
   for(const node of [...svg.children]){
    if(/^(defs|title|desc)$/i.test(node.tagName))continue;
    if(!group||node.classList.contains('card')){group=document.createElementNS('http://www.w3.org/2000/svg','g');group.setAttribute('class','bstep');svg.appendChild(group)}
    group.appendChild(node);
   }
  });
 }
 const visible=el=>!el.closest('[hidden]')&&el.getClientRects().length>0;
 const slide=()=>SLIDES[pos]||[];
 // Étapes de la diapositive courante : chaque étape est une liste d'éléments révélés ensemble.
 function steps(section){
  const list=[];
  const arch=slide()[0]===section.dataset.page&&slide()[3]?.arch;
  if(arch){
   const nodes=[...section.querySelectorAll('.archDiagram .anode')];
   for(const labels of arch[1]){
    let els;
    if(labels[0]==='lane2')els=nodes.filter(n=>n.dataset.chain==='2');
    else if(labels[0]==='key')els=[...section.querySelectorAll('.archKey')];
    else if(labels[0].startsWith('role:'))els=[...section.querySelectorAll('.archDiagram .role[data-role="'+labels[0].slice(5)+'"]')];
    else els=nodes.filter(n=>labels.includes(n.dataset.label));
    if(els.length)list.push(els);
   }
   return list;
  }
  for(const sel of BUILDS[section.dataset.page]||[]){
   if(Array.isArray(sel)){const els=sel.flatMap(s=>[...section.querySelectorAll(s)]);if(els.length)list.push(els)}
   else section.querySelectorAll(sel).forEach(el=>list.push([el]));
  }
  return list;
 }
 const isHidden=step=>step.every(el=>el.classList.contains('bhide'));
 const show=step=>step.forEach(el=>{el.classList.remove('bhide');if(el.tagName==='DETAILS')el.open=true});
 const hide=step=>step.forEach(el=>el.classList.add('bhide'));
 const shownStep=step=>step.some(visible);
 // Prépare la page à l'arrivée : tout caché (« none ») ou tout montré (« all »).
 function reset(mode){
  const section=sectionOf(shownPage());
  if(!section)return;
  prepare(section);
  section.dataset.action='0';
  if(section.dataset.page==='architecture'){
   // Les nœuds d'un passage précédent restent affichés ; les autres attendent leur clic.
   const arch=slide()[0]==='architecture'&&slide()[3]?.arch;
   section.querySelectorAll('.archDiagram .anode, .archDiagram .role, .archKey').forEach(n=>{
    n.dataset.bstep='';
    n.classList.toggle('bhide',!!arch&&!arch[0].includes(n.dataset.label));
   });
  }
  for(const step of steps(section))for(const el of step){el.dataset.bstep='';el.classList.toggle('bhide',mode!=='all')}
 }
 function tabState(section){
  const conf=TABS[section.dataset.page];
  if(!conf)return null;
  const [group,choices]=conf;
  const current=choices.findIndex(c=>!section.querySelector('[data-panel="'+group+'"][data-choice="'+c+'"]')?.hidden);
  return {group,choices,current};
 }
 const clickTab=(section,group,choice)=>section.querySelector('[data-switch="'+group+'"][data-choice="'+choice+'"]')?.click();
 function goSlide(i,mode){
  if(!SLIDES[i])return;
  pos=i;sessionStorage.setItem(POS,String(pos));
  pending=mode;
  if(route()===SLIDES[i][0]){go(SLIDES[i][0]);sync()}else go(SLIDES[i][0]);
 }
 function next(){
  const page=shownPage(),section=sectionOf(page);
  if(section&&slide()[0]===page){
   // Démos : le premier clic lance le calcul, les suivants ouvrent les vues prévues.
   const scene=section.querySelector('[data-scene]:not(.revealed)');
   const launch=scene&&!scene.classList.contains('working')&&section.querySelector('[data-reveal]');
   if(launch){launch.click();return}
   if(section.querySelector('[data-scene].working'))return;
   const tabs=tabState(section);
   const tabsLeft=tabs&&tabs.current<tabs.choices.length-1;
   const later=step=>tabsLeft&&(DEFER[page]||[]).some(sel=>step[0].matches(sel));
   const hidden=steps(section).find(step=>isHidden(step)&&shownStep(step)&&!later(step));
   if(hidden){show(hidden);return}
   const actions=ACTIONS[page]||[],done=+section.dataset.action||0;
   if(actions[done]){section.dataset.action=String(done+1);section.querySelector(actions[done])?.click();return}
   if(tabsLeft){
    clickTab(section,tabs.group,tabs.choices[tabs.current+1]);
    const first=steps(section).find(step=>isHidden(step)&&shownStep(step)&&!later(step));
    if(first)show(first);
    return;
   }
  }
  goSlide(Math.min(pos+1,SLIDES.length-1),'none');
 }
 function prev(){
  const page=shownPage(),section=sectionOf(page);
  if(section&&slide()[0]===page){
   const shownSteps=steps(section).filter(step=>!isHidden(step)&&shownStep(step));
   if(shownSteps.length){hide(shownSteps.at(-1));return}
   const tabs=tabState(section);
   if(tabs&&tabs.current>0){clickTab(section,tabs.group,tabs.choices[tabs.current-1]);return}
  }
  if(pos>0)goSlide(pos-1,'all');
 }
 function sync(){
  const r=route(),inApp=r.startsWith('app/');
  body.classList.toggle('presentApp',isOn()&&inApp);
  // Une page atteinte autrement que par la présentation : on retrouve sa diapositive la plus proche.
  if(SLIDES[pos]?.[0]!==r){
   let best=-1;
   SLIDES.forEach(([sr],i)=>{if(sr===r&&(best<0||Math.abs(i-pos)<Math.abs(best-pos)))best=i});
   if(best>=0){pos=best;sessionStorage.setItem(POS,String(pos))}
  }
  const onSlide=SLIDES[pos]?.[0]===r;
  nav.querySelectorAll('[data-present-slide],[data-present-go]').forEach(a=>{
   const mine=a.dataset.presentSlide!==undefined?onSlide&&+a.dataset.presentSlide===pos:a.dataset.presentGo===r;
   if(mine)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');
  });
  nav.querySelectorAll('.pnPart').forEach(li=>li.classList.toggle('active',!!li.querySelector('[aria-current]')));
  nav.querySelector('.pnCount').textContent=onSlide?(pos+1)+' / '+SLIDES.length:'';
  if(isOn()&&!inApp)reset(pending);
  pending='none';
 }
 function start(r){
  body.classList.add('present');
  sessionStorage.setItem(KEY,'1');
  goSlide(Math.max(0,SLIDES.findIndex(([sr])=>sr===r)),'none');
 }
 function quit(){
  body.classList.remove('present','presentApp','navOpen');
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
  const slideLink=ev.target.closest('[data-present-slide]');
  if(slideLink){ev.preventDefault();slideLink.blur();body.classList.remove('navOpen');goSlide(+slideLink.dataset.presentSlide,'none');return}
  const goLink=ev.target.closest('[data-present-go]');
  if(goLink){ev.preventDefault();goLink.blur();body.classList.remove('navOpen');pending='none';go(goLink.dataset.presentGo);return}
  const step=ev.target.closest('[data-present-step]');
  if(step){ev.preventDefault();step.blur();step.dataset.presentStep==='1'?next():prev();return}
  if(ev.target.closest('[data-present-quit]')){ev.preventDefault();quit();return}
  // L'espace client est la dernière diapositive : le bouton ramène aux tests.
  if(ev.target===back){ev.preventDefault();goSlide(SLIDES.length-2,'all');return}
  // Un clic dans la page avance, sauf sur un contrôle ou une zone interactive (démos, graphiques, 3D).
  if(!main.contains(ev.target)||route().startsWith('app/'))return;
  if(ev.target.closest('a,button,input,select,textarea,label,summary,details,canvas,[role="tab"],[data-switch],.stage,.signalChart,.modelCard,.cutaway,.heroMotor,.rankingBox'))return;
  if(String(getSelection()).length)return;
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
