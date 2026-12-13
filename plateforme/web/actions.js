(() => {
 'use strict';
 const site=document.getElementById('site');
 const one=selector=>site.querySelector(selector);
 const all=selector=>[...site.querySelectorAll(selector)];
 const byId=id=>document.getElementById(id);
 const order=['mission','equipe','recherche','capteurs','marche','cas','demo','demo/valeur','demo/entretien','technique','technique/signaux','technique/modeles','technique/resultats','technique/limites'];
 const menu=byId('publicNav'),toggle=byId('menuToggle'),full=byId('fullToggle');
 const signal=byId('signalRange'),play=byId('signalPlay');
 const timers=new Map();
 let current='',interval=0;
 function setMenu(on){
  menu?.classList.toggle('open',on);
  toggle?.setAttribute('aria-expanded',String(on));
 }
 function fullState(){
  if(!full)return;
  full.hidden=!document.fullscreenEnabled||!document.documentElement.requestFullscreen;
  const on=!!document.fullscreenElement;
  full.setAttribute('aria-pressed',String(on));
  full.title=on?'Quitter le plein écran':'Plein écran';
  full.setAttribute('aria-label',full.title);
 }
 fullState();
 document.addEventListener('fullscreenchange',fullState);
 function updateSignal(){
  if(!signal||!AP.press)return;
  const index=Number(signal.value),raw=AP.press[index-1],smooth=AP.press.slice(index-5,index).reduce((a,b)=>a+b,0)/5;
  const x=(index-1)/161*760;
  for(const [key,value] of Object.entries({index,raw,smooth})){
   all('[data-readout="'+key+'"]').forEach(node=>node.textContent=key==='index'?String(value):value.toFixed(2).replace('.',','));
   const dot=byId(key+'Dot');
   if(dot){dot.setAttribute('cx',x);dot.setAttribute('cy',(48.3-value)/1.3*235)}
  }
  byId('signalCut')?.setAttribute('width',x);
  if(play)(play.querySelector('span')||play).textContent=interval?'Pause':index===162?'Rejouer':'Continuer';
 }
 function pause(){
  clearInterval(interval);interval=0;updateSignal();
 }
 function run(){
  if(interval){pause();return}
  if(+signal.value>=162)signal.value='5';
  interval=setInterval(()=>{
   signal.value=String(+signal.value+1);
   if(+signal.value===162)pause();
   else updateSignal();
  },1000/22);
  updateSignal();
 }
 function resetScene(scene,reset=true){
  clearTimeout(timers.get(scene));timers.delete(scene);
  scene.classList.remove('working');
  if(reset)scene.classList.remove('revealed');
  if(reset)scene.querySelector('[data-switch="worth"][data-choice="B"],[data-switch="timing"][data-choice="real"]')?.click();
  scene.querySelectorAll('[data-reveal]').forEach(node=>node.disabled=false);
  scene.setAttribute('aria-busy','false');
 }
 const number=(x,digits=0)=>x.toLocaleString('fr-FR',{minimumFractionDigits:digits,maximumFractionDigits:digits});
 const evaluateEngine=id=>api('demo/'+id+'/predict',{});
 async function calculate(scene){
  if(scene.dataset.scene==='entretien'){
   const [a,b]=await Promise.all(['4-103','4-55'].map(evaluateEngine));
   scene.querySelector('[data-forecast]').textContent=number(a.prediction,1);
   scene.querySelector('.segments').style.setProperty('--extent',a.prediction/12*100+'%');
   scene.querySelector('.flightCount>div:last-child').textContent=b.prediction>=125?
    'Pour le n° 744055, l’estimation atteint le plafond du modèle, fixé à 125 vols.':
    'Pour le n° 744055, la durée de vie restante est estimée à '+number(b.prediction,1)+' vols.';
  }else{
   const values=(await Promise.all(['1-82','1-57'].map(evaluateEngine))).map(({prediction,members,n},i)=>{
    const panel=scene.querySelectorAll('.theEstimate')[i];
    const price=v=>5000000*v/(n+v), mean=price(prediction);
    const low=price(Math.min(...members)),high=price(Math.max(...members));
    const set=(sel,v)=>panel.querySelector(sel).textContent=number(v)+' €';
    set('.anchorValue strong',mean);set('.limits>div:first-child b',low);set('.limits>div:last-child b',high);
    panel.querySelector('.spectrum').style.setProperty('--place',100*(mean-low)/(high-low)+'%');
    const caption=panel.querySelector('.why');
    caption.querySelector('b').textContent=number(prediction,1)+' vols estimés';
    caption.querySelector('i').nextSibling.textContent=' '+number(mean/50000,2)+' % de vie restante ';
    return mean;
   });
   scene.querySelector('.revealHdr em').textContent=number((values[1]-values[0])/1000000,2)+' M€ de plus.';
  }
 }
 function reveal(scene){
  if(!scene||scene.classList.contains('working')||scene.classList.contains('revealed'))return;
  scene.querySelector('.failure')?.remove();
  const fail=()=>{
   resetScene(scene);
   const p=document.createElement('p');p.className='failure';p.role='alert';
   p.textContent='Serveur de calcul indisponible. Vérifiez la connexion et relancez l’analyse.';
   scene.querySelector('[data-reveal]').after(p);
  };
  scene.classList.add('working');
  scene.setAttribute('aria-busy','true');
  scene.querySelectorAll('[data-reveal]').forEach(node=>node.disabled=true);
  const motion=!matchMedia('(prefers-reduced-motion: reduce)').matches;
  if(scene.getBoundingClientRect().top<0)scene.scrollIntoView({block:'start'});
  const job=setTimeout(async()=>{
   try{await calculate(scene)}catch{if(timers.get(scene)===job)fail();return}
   if(timers.get(scene)!==job)return;
   timers.set(scene,setTimeout(()=>{
    resetScene(scene,false);scene.classList.add('revealed');
   },motion?1050:0));
  },motion?60:0);timers.set(scene,job);
 }
 byId('exportScores')?.addEventListener('click',ev=>{
  const rows=[['Jeu de données','Modèle','RMSE au dernier relevé (vols)']];
  all('#raceBars .barList').forEach((list,i)=>list.querySelectorAll('.scoreRow').forEach(row=>{
   rows.push(['Dataset '+(i+1),row.firstElementChild.textContent,row.lastElementChild.textContent]);
  }));
  window.exportAeroCSV(ev.currentTarget,'Aero-Predict-resultats.csv',rows);
 });
 function stop(){
  setMenu(false);
  if(interval)pause();
  for(const scene of timers.keys())resetScene(scene);
 }
 new MutationObserver(()=>{if(site.hidden)stop()}).observe(site,{attributes:true,attributeFilter:['hidden']});
 window.showPublic=route=>{
  stop();
  const inspect=route==='recherche/compresseur';
  if(inspect)route='recherche';
  const sections=all('[data-page]');
  const section=sections.find(el=>el.dataset.page===route)||sections.find(el=>el.dataset.page==='mission');
  if(!section)return;
  sections.forEach(el=>el.hidden=el!==section);
  site.classList.toggle('inspection',inspect);
  byId('inspectionBack').hidden=!inspect;
  if(inspect){
   // The engine part command selects and opens the exploded view idempotently.
   window.AeroEngine?.refresh();
   one('[data-switch="parts"][data-choice="02"]').click();
  }
  const previous=current;
  current=section.dataset.page;
  const anchor=['capteurs','marche'].includes(current)?'recherche':current.split('/')[0];
  all('[data-nav]').forEach(el=>{
   if(el.dataset.nav===anchor)el.setAttribute('aria-current','page');
   else el.removeAttribute('aria-current');
  });
  document.title=(section.dataset.title||section.querySelector('h1,h2')?.textContent.trim().replace(/\s+/g,' ')||'Accueil')+' · Aero Predict';
  site.classList.toggle('home',current==='mission');
  if(current.startsWith('demo/')&&previous==='demo')section.querySelectorAll('[data-scene]').forEach(scene=>resetScene(scene));
  if(current==='technique/signaux')updateSignal();
 };
 site.addEventListener('pointerdown',ev=>{if(!ev.target.closest('.ap-nav'))setMenu(false)});
 site.addEventListener('click',ev=>{if(ev.target.closest('a'))setMenu(false)});
 site.addEventListener('input',ev=>{if(ev.target===signal)pause()});
 site.addEventListener('click',ev=>{
  const node=ev.target.closest('[data-switch],[data-reveal],[data-replay],[data-toggle],[data-race],#signalPlay,#menuToggle,#fullToggle');
  if(!node||node.disabled)return;
  const d=node.dataset;
  if(node===toggle)setMenu(!menu.classList.contains('open'));
  else if(node===full){
   const request=document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
   request?.catch(()=>{full.title='Plein écran indisponible dans cette fenêtre'});
  }else if(node===play)run();
  else if(d.switch){
   all('[data-switch]').filter(el=>el.dataset.switch===d.switch).forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.choice===d.choice)));
   all('[data-panel]').filter(el=>el.dataset.panel===d.switch).forEach(el=>el.hidden=el.dataset.choice!==d.choice);
  }else if(d.toggle){
   const panel=byId(d.toggle);
   if(panel){panel.hidden=!panel.hidden;node.setAttribute('aria-expanded',String(!panel.hidden))}
  }else if(d.reveal||d.replay){
   const scene=node.closest('[data-scene]')||all('[data-scene]').find(el=>el.dataset.scene===(d.reveal||d.replay));
   if(scene){if(d.reveal)reveal(scene);else resetScene(scene)}
  }else if(d.race){
   const race=byId(d.race);
   if(d.race==='raceSeries')byId('simHold').checked=false;
   if(race){
    race.classList.remove('running');void race.offsetWidth;race.classList.add('running');
    (node.querySelector('span')||node).textContent='Rejouer la comparaison';
   }
  }
 });
 document.addEventListener('keydown',ev=>{
  if(site.hidden&&ev.key.toLowerCase()==='g'&&!ev.metaKey&&!ev.ctrlKey&&!ev.altKey&&!ev.target.closest('input,textarea,select,dialog,[contenteditable=true]')){ev.preventDefault();go('guide');return}
  if(site.hidden||ev.metaKey||ev.altKey||ev.ctrlKey||ev.defaultPrevented)return;
  if(ev.key==='Escape'){setMenu(false);return}
  if(ev.target.closest('input,textarea,select,button,canvas,[contenteditable="true"],[role="slider"]'))return;
  if(ev.key.toLowerCase()==='g'){ev.preventDefault();go('guide');return}
  if(ev.key==='Enter'&&!ev.target.closest('a')){
   const scene=one('[data-page]:not([hidden]) [data-scene]:not(.revealed)');
   if(scene){ev.preventDefault();reveal(scene)}
  }
  const i=order.indexOf(current);
  const next=ev.key==='ArrowRight'?i+1:ev.key==='ArrowLeft'?i-1:-1;
  if(i>=0&&order[next]){ev.preventDefault();go(order[next])}
 });
})();
