(() => {
 'use strict';
 const site=document.getElementById('site');
 const one=selector=>site.querySelector(selector);
 const all=selector=>[...site.querySelectorAll(selector)];
 const byId=id=>document.getElementById(id);
 const order=window.PUBLIC_PAGE_ORDER;
 const menu=byId('publicNav'),toggle=byId('menuToggle'),full=byId('fullToggle');
 const signal=byId('signalRange'),play=byId('signalPlay');
 const timers=new Map();
 let current='',interval=0;
 function setMenu(on){
  menu?.classList.toggle('open',on);
  toggle?.setAttribute('aria-expanded',String(on));
 }
 /** Affiche un panneau et synchronise les états des boutons et des onglets accessibles. */
 function selectPanel(group,choice){
  for(const button of all('[data-switch]')){
   if(button.dataset.switch!==group)continue;
   const selected=button.dataset.choice===choice;
   if(button.getAttribute('role')==='tab')button.setAttribute('aria-selected',String(selected));
   else button.setAttribute('aria-pressed',String(selected));
  }
  for(const panel of all('[data-panel]')){
   if(panel.dataset.panel===group)panel.hidden=panel.dataset.choice!==choice;
  }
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
 // Vue de détail refermée au retour (SkyWay : capteurs ou étapes du calcul).
  if(reset)showDetail(scene,false);
  if(reset&&scene===live.scene)stopLive();
  scene.querySelectorAll('[data-reveal]').forEach(node=>node.disabled=false);
  scene.setAttribute('aria-busy','false');
 }
 // SkyWay : une seule vue de détail à la fois, « detailed » (capteurs) ou « behindOn » (étapes du calcul).
 function showDetail(scene,on,view='detailed'){
  scene.classList.remove('detailed','behindOn');
  if(on)scene.classList.add(view);
  scene.querySelectorAll('[data-detail]').forEach(button=>{
   const mine=on&&(button.dataset.detail||'detailed')===view;
   button.firstChild.textContent=mine?button.dataset.labelOn:button.dataset.labelOff;
  });
 }
 const number=(x,digits=0)=>x.toLocaleString('fr-FR',{minimumFractionDigits:digits,maximumFractionDigits:digits});
 const evaluateEngine=id=>api('demo/'+id+'/predict',{});
 // Écrit un texte dans l'élément marqué data-out="nom" de la scène.
 const put=(scene,name,value)=>{const node=scene.querySelector('[data-out="'+name+'"]');if(node)node.textContent=value};
 // Écart signé, avec un vrai signe moins typographique (ex. « −8,6 »).
 const signed=(x,digits)=>(x>=0?'+':'−')+number(Math.abs(x),digits);
 // Durée de vie restante réelle des moteurs de démonstration, en vols. Le serveur ne la connaît pas :
 // elle vient des fichiers de vérité NASA du dépôt (data/), moteur A : FD001 ligne 82,
 // moteur B : FD002 ligne 232.
 const VIE_RESTANTE_REELLE={'1-82':9,'2-232':101};
 // Capteurs gardés par jeu après le retrait des capteurs constants (plateforme/server/apmodel/FD00X.json).
 const CAPTEURS_GARDES={1:15,2:17,3:16,4:17};
 // Fourchette de prix d'un CFM56-5B d'occasion (étude R&D de l’équipe, p. 9) :
 // 3 millions de dollars (bas) et 8 millions de dollars (haut), convertis en euros
 // au cours de référence BCE du 11/12/2026 : 1 € = 1,0820 $.
 const DOLLARS_PAR_EURO=1.0820;
 const PRIX_BAS=3000000/DOLLARS_PAR_EURO;
 const PRIX_HAUT=8000000/DOLLARS_PAR_EURO;
 // Prix affiché en millions d'euros, deux décimales (ex. « 4,53 M€ »).
 const millions=v=>number(v/1000000,2)+' M€';
 // Noms courts des 21 capteurs, pour le SHAP simplifié du use case 1.
 const CAPTEURS={1:'Température à l’entrée',2:'Température compresseur BP',3:'Température compresseur HP',4:'Température sortie turbine BP',5:'Pression à l’entrée',6:'Pression du flux secondaire',7:'Pression totale compresseur HP',8:'Vitesse de la soufflante',9:'Vitesse du cœur',10:'Rapport des pressions',11:'Pression sortie compresseur HP',12:'Débit de carburant / pression',13:'Vitesse corrigée de la soufflante',14:'Vitesse corrigée du cœur',15:'Taux de dilution',16:'Rapport carburant / air',17:'Enthalpie de l’air prélevé',18:'Consigne de vitesse soufflante',19:'Consigne de vitesse corrigée',20:'Refroidissement turbine HP',21:'Refroidissement turbine BP'};
 // ---------- Use case 1 : dashboard en temps réel (moteur n° 100 du Dataset 1) ----------
 // Durée de vie restante réelle au dernier vol observé, en vols : data/RUL_FD001.txt ligne 100.
 const VRAIE_FIN_1_100=20;
 // Seuil d'alerte (en vols restants prédits) et plafond du modèle.
 const SEUIL_ALERTE=30;
 const PLAFOND=125;
 // État de la lecture en temps réel : données reçues de l'API, vol affiché, minuterie.
 const live={curve:[],n:0,cycle:0,timer:0,scene:null};
 // Courbe en SVG : vols restants prédits (bleu) et réels (pointillés), du vol 1 au vol affiché.
 function drawLive(svg,curve,upto,n,trueEnd){
  // Zone de tracé dans le repère 640 x 290 du SVG ; axe vertical de 0 à 150 vols.
  const left=46,right=626,top=12,bottom=252,yMax=150;
  const x=t=>left+(right-left)*(t-1)/Math.max(1,n-1);
  const y=v=>bottom-(bottom-top)*Math.min(v,yMax)/yMax;
  let out='';
  // Zone d'alerte (sous le seuil) teintée en rouge, et ligne du seuil.
  out+='<rect x="'+left+'" y="'+y(SEUIL_ALERTE)+'" width="'+(right-left)+'" height="'+(bottom-y(SEUIL_ALERTE))+'" fill="#fbe6e6"/>';
  // Quadrillage horizontal et graduations.
  for(const g of [0,50,100,150]){
   out+='<line x1="'+left+'" x2="'+right+'" y1="'+y(g)+'" y2="'+y(g)+'" stroke="#e6e6e9"/>';
   out+='<text x="'+(left-8)+'" y="'+(y(g)+4)+'" text-anchor="end">'+g+'</text>';
  }
  out+='<line x1="'+left+'" x2="'+right+'" y1="'+y(SEUIL_ALERTE)+'" y2="'+y(SEUIL_ALERTE)+'" stroke="#c62828" stroke-width="2" stroke-dasharray="7 5"/>';
  out+='<text x="'+(left+8)+'" y="'+(y(SEUIL_ALERTE)-7)+'" style="fill:#c62828;font-weight:650">Seuil d’alerte 30</text>';
  for(const t of [1,50,100,150,n]){
   out+='<text x="'+x(t)+'" y="'+(bottom+22)+'" text-anchor="'+(t===n?'end':'middle')+'">'+(t===n?'Vol '+n:t)+'</text>';
  }
  // Vols restants réels : vie totale (dernier vol + vraie durée restante) moins le vol t.
  // La ligne commence quand il reste 150 vols réels ou moins (haut du graphique).
  let real='';
  let pred='';
  for(let t=1;t<=upto;t++){
   const realLeft=n+trueEnd-t;
   if(realLeft<=yMax)real+=(real===''?'M':'L')+x(t).toFixed(1)+','+y(realLeft).toFixed(1);
   pred+=(t===1?'M':'L')+x(t).toFixed(1)+','+y(curve[t-1]).toFixed(1);
  }
  out+='<path d="'+real+'" fill="none" stroke="#1d1d1f" stroke-width="2" stroke-dasharray="6 5"/>';
  out+='<path d="'+pred+'" fill="none" stroke="#0066cc" stroke-width="3" stroke-linejoin="round"/>';
  // Point du vol affiché.
  const last=curve[upto-1];
  out+='<circle cx="'+x(upto)+'" cy="'+y(last)+'" r="6" fill="'+(last<=SEUIL_ALERTE?'#c62828':'#0066cc')+'" stroke="white" stroke-width="3"/>';
  svg.innerHTML=out;
 }
 // Met à jour tout le dashboard pour le vol t (1 à n).
 function showCycle(t){
  const scene=live.scene;
  if(!scene)return;
  live.cycle=t;
  const n=live.n;
  const pred=live.curve[t-1];
  // Vraie durée de vie restante au vol t : vie totale (n + 20) moins t.
  const real=n+VRAIE_FIN_1_100-t;
  const alert=pred<=SEUIL_ALERTE;
  put(scene,'live-cycle','Vol '+t+' / '+n);
  scene.querySelector('[data-live="range"]').value=String(t);
  put(scene,'live-pred',number(pred,1));
  put(scene,'live-real',real+' vols');
  // Écart = prédit − réel : négatif si le modèle annonce la fin trop tôt.
  const gap=pred-real;
  put(scene,'live-gap',signed(gap,1)+(Math.abs(gap)<2?' vol':' vols'));
  // Jauge de 0 à 125 vols : le repère avance (ou recule) avec la prédiction.
  scene.querySelector('[data-out="live-mark"]').style.setProperty('--x',100*Math.min(pred,PLAFOND)/PLAFOND+'%');
  // Bandeau : vert « en service », rouge « alerte maintenance » sous le seuil de 30 vols.
  const banner=scene.querySelector('[data-out="live-banner"]');
  banner.classList.toggle('on',alert);
  scene.querySelector('.dashGrid').classList.toggle('alerting',alert);
  put(scene,'live-state',alert?'Alerte maintenance':'Moteur en service');
  put(scene,'live-advice',alert?'Moins de 30 vols restants prédits · intervention à planifier avant le vol SW 451':'Aucune alerte · plus de 30 vols restants prédits');
  drawLive(scene.querySelector('[data-out="live-svg"]'),live.curve,t,n,VRAIE_FIN_1_100);
 }
 // Lecture automatique : un vol toutes les 45 ms, jusqu'au dernier vol.
 function stopLive(){
  clearInterval(live.timer);
  live.timer=0;
  const label=live.scene?.querySelector('[data-live="play"] span');
  if(label)label.textContent='Lecture';
 }
 function playLive(){
  stopLive();
  if(live.cycle>=live.n)live.cycle=0;
  const label=live.scene?.querySelector('[data-live="play"] span');
  if(label)label.textContent='Pause';
  live.timer=setInterval(()=>{
   // On arrête si la page n'est plus affichée.
   if(!live.scene||live.scene.offsetParent===null){stopLive();return}
   showCycle(live.cycle+1);
   if(live.cycle>=live.n)stopLive();
  },45);
 }
 // Graphique SHAP en cascade : on part du point de départ du modèle, chaque capteur
 // retire (barre vers la gauche) ou ajoute (vers la droite) des vols, jusqu'à l'estimation.
 // Couleur descriptive : une contribution qui retire plus de 10 vols est en rouge ;
 // entre 5 et 10 vols, elle est orange ; aucune couleur ne prescrit une intervention.
 function drawTicket(scene,shap,base,xgb){
  const sensors=[];
  for(const key of Object.keys(shap)){
   if(key!=='0')sensors.push([+key,shap[key]]);
  }
  // Du capteur qui retire le plus de vols à celui qui en ajoute le plus.
  sensors.sort((a,b)=>a[1]-b[1]);
  // Lignes du graphique : capteurs dont l'effet atteint 3 vols, puis les autres regroupés,
  // puis le nombre de vols déjà effectués (qui n'est pas un capteur).
  const rows=[];
  let others=0;
  let othersCount=0;
  for(const [sensor,value] of sensors){
   if(Math.abs(value)>=3){
    const code='S'+String(sensor).padStart(2,'0');
    // Seuls les capteurs qui retirent plus de 10 vols sont mis en avant ; les autres restent en gris.
    const level=value<=-10?'urgent':'';
    rows.push({code:code,label:CAPTEURS[sensor],value:value,level:level});
   }else{
    others+=value;
    othersCount+=1;
   }
  }
  if(othersCount)rows.push({code:'',label:othersCount+' autres capteurs',value:others,level:''});
  rows.push({code:'',label:'Vols déjà effectués',value:shap['0'],level:''});
  // Géométrie : colonne des noms à gauche, zone des barres à droite (0 à vMax vols).
  const W=580,labelW=236,left=labelW+10,right=W-14,top=8;
  const rowH=27;
  const total=rows.length+2;
  const bottom=top+total*rowH;
  // Échelle horizontale : du 0 au plus grand total cumulé atteint, arrondi à la dizaine.
  let cum=base;
  let vMax=base;
  for(const row of rows){cum+=row.value;vMax=Math.max(vMax,cum)}
  vMax=Math.ceil((vMax+14)/10)*10;
  const x=v=>left+(right-left)*v/vMax;
  const yRow=i=>top+i*rowH;
  let out='';
  // Graduations verticales légères.
  for(let g=0;g<=vMax;g+=25){
   out+='<line x1="'+x(g)+'" x2="'+x(g)+'" y1="'+top+'" y2="'+bottom+'" stroke="#eeeef0"/>';
   out+='<text x="'+x(g)+'" y="'+(bottom+18)+'" text-anchor="middle" style="fill:#8e8e93">'+g+'</text>';
  }
  out+='<text x="'+right+'" y="'+(bottom+34)+'" text-anchor="end" style="fill:#8e8e93">vols restants</text>';
  // Ligne 0 : point de départ (moyenne des moteurs appris).
  out+='<text x="10" y="'+(yRow(0)+18)+'" style="font-weight:700">Point de départ</text>';
  out+='<rect x="'+x(0)+'" y="'+(yRow(0)+7)+'" width="'+(x(base)-x(0))+'" height="'+(rowH-14)+'" rx="3" fill="#e3e3e6"/>';
  out+='<text x="'+(x(base)+6)+'" y="'+(yRow(0)+18)+'" style="font-weight:700">'+number(base,1)+'</text>';
  // Une ligne par contribution : barre partant du total courant.
  cum=base;
  rows.forEach((row,i)=>{
   const y0=yRow(i+1);
   const from=cum;
   const to=cum+row.value;
   let color='#c7c7cc';
   if(row.level==='urgent')color='#c62828';
   else if(row.level==='bad')color='#ef8a3c';
   // Trait pointillé qui relie la barre précédente à celle-ci.
   out+='<line x1="'+x(from)+'" x2="'+x(from)+'" y1="'+(y0-rowH+rowH-7)+'" y2="'+(y0+7)+'" stroke="#9c9ca1" stroke-dasharray="2 3"/>';
   out+='<rect x="'+x(Math.min(from,to))+'" y="'+(y0+6)+'" width="'+Math.max(2,Math.abs(x(to)-x(from)))+'" height="'+(rowH-12)+'" rx="3" fill="'+color+'"/>';
   // Couleurs proportionnelles à l’influence, sans diagnostic de panne.
   const cls=row.level?' class="'+row.level+'"':'';
   if(row.code)out+='<text x="10" y="'+(y0+18)+'"'+(row.level?cls:' class="code"')+'>'+row.code+'</text>';
   out+='<text x="'+(row.code?52:10)+'" y="'+(y0+18)+'"'+cls+'>'+row.label+'</text>';
   // Valeur à côté de la barre, du côté où elle va.
   const valueX=row.value<0?x(to)-6:x(to)+6;
   out+='<text x="'+valueX+'" y="'+(y0+18)+'" text-anchor="'+(row.value<0?'end':'start')+'"'+cls+'>'+signed(row.value,1)+'</text>';
   cum=to;
  });
  // Dernière ligne : l'estimation (point de départ + toutes les barres).
  const yEnd=yRow(rows.length+1);
  out+='<line x1="'+x(cum)+'" x2="'+x(cum)+'" y1="'+(yEnd-7)+'" y2="'+(yEnd+7)+'" stroke="#9c9ca1" stroke-dasharray="2 3"/>';
  out+='<text x="10" y="'+(yEnd+18)+'" style="font-weight:700;fill:#0066cc">Estimation</text>';
  out+='<rect x="'+x(0)+'" y="'+(yEnd+6)+'" width="'+(x(xgb)-x(0))+'" height="'+(rowH-12)+'" rx="3" fill="#0066cc"/>';
  out+='<text x="'+(x(xgb)+6)+'" y="'+(yEnd+18)+'" style="font-weight:700;fill:#0066cc">'+number(xgb,1)+' vols</text>';
  const svg=scene.querySelector('[data-out="shap-svg"]');
  svg.setAttribute('viewBox','0 0 '+W+' '+(bottom+40));
  svg.innerHTML=out;
  // Colonne de droite : les contributions les plus fortes à la baisse.
  const urgent=rows.filter(row=>row.level==='urgent');
  const toCheck=rows.filter(row=>row.level==='bad');
  // Le titre compte exactement les pastilles affichées (effets de plus de 10 vols à la baisse).
  const count=urgent.length+toCheck.length;
  let title='Aucun capteur mis en avant';
  if(count===1)title='Le capteur mis en avant';
  else if(count>1)title='Les '+count+' capteurs mis en avant';
  put(scene,'shap-title',title);
  // Pastilles : contributions à la baisse, regroupées par amplitude.
  let chips='';
  for(const row of urgent)chips+='<span class="urgent">'+row.code+' · '+row.label+'</span>';
  for(const row of toCheck)chips+='<span class="check">'+row.code+' · '+row.label+'</span>';
  scene.querySelector('[data-out="shap-bad"]').innerHTML=chips;
  put(scene,'ticket-xgb',number(xgb,1));
 }
 async function calculate(scene){
  if(scene.dataset.scene==='entretien'){
   // Moteur n° 100 du Dataset 1 : prédictions vol par vol, SHAP du dernier vol.
   const data=await evaluateEngine('1-100');
   live.scene=scene;
   live.curve=data.curve;
   live.n=data.n;
   scene.querySelector('[data-live="range"]').max=String(data.n);
   drawTicket(scene,data.shap,data.base,data.xgb);
   // Ce qui se passe derrière, au dernier vol : valeurs réelles du calcul.
   const alerte=data.prediction<=SEUIL_ALERTE;
   put(scene,'sb-1',data.n+' vols × 21 capteurs');
   put(scene,'sb-2',CAPTEURS_GARDES[1]+' capteurs, lissés sur 5 vols');
   put(scene,'sb-3','sur '+data.length+' vols : '+(data.members||[]).map(x=>number(x,1)).join(' · '));
   put(scene,'sb-4',number(data.prediction,1)+' vols restants');
   put(scene,'sb-5',number(data.prediction,1)+(alerte?' ≤ ':' > ')+SEUIL_ALERTE+(alerte?' : alerte':' : pas d’alerte'));
   put(scene,'sb-6','XGBoost : '+number(data.xgb,1)+' vols');
   put(scene,'sb-real',VRAIE_FIN_1_100+' vols');
   put(scene,'sb-gap',signed(data.prediction-VRAIE_FIN_1_100,1)+' vol');
   // Le dashboard démarre au premier vol ; la lecture se lance une fois l'écran affiché.
   showCycle(1);
   setTimeout(playLive,1100);
  }else{
   // Les deux moteurs sont calculés puis comparés : vie restante en %, valeur marchande, écart de prix.
   const keys = ['1-82', '2-232'];
   const results = await Promise.all(keys.map(evaluateEngine));
   // Vie restante en part de la vie totale estimée : vols restants ÷ (vols effectués + vols restants).
   const prices = [];
   for (let i = 0; i < keys.length; i++) {
    const result = results[i];
    const tag = i === 0 ? 'A' : 'B';
    const real = VIE_RESTANTE_REELLE[keys[i]];
    const share = result.prediction / (result.n + result.prediction);
    const realShare = real / (result.n + real);
    const price = PRIX_BAS + (PRIX_HAUT - PRIX_BAS) * share;
    prices.push(price);
    put(scene, tag + '-done', String(result.n));
    put(scene, tag + '-share', number(share * 100) + ' %');
    put(scene, tag + '-real', number(realShare * 100) + ' %');
    put(scene, tag + '-price', millions(price));
    const bar = scene.querySelector('[data-bar="' + tag + '"]');
    if (bar) bar.style.width = (share * 100).toFixed(1) + '%';
   }
   put(scene, 'gap-price', millions(prices[1] - prices[0]));
   // Rapport qualité-prix : prix payé par % de vie restante, pour chaque moteur.
   // Calculé à partir des valeurs affichées (prix au centième de M€, vie au %), pour que
   // le calcul se refasse de tête à l'écran.
   const perPoint = [];
   for (let i = 0; i < keys.length; i++) {
    const tag = i === 0 ? 'A' : 'B';
    const shownPrice = Math.round(prices[i] / 10000) * 10000;
    const shownShare = Math.round(results[i].prediction / (results[i].n + results[i].prediction) * 100);
    // Au moins 1 % pour éviter une division par zéro sur un moteur en fin de vie.
    const divisor = Math.max(shownShare, 1);
    const cost = shownPrice / divisor;
    perPoint.push(cost);
    put(scene, tag + '-ratio', number(cost / 1000) + ' k€');
    put(scene, tag + '-calc', millions(shownPrice) + ' ÷ ' + divisor);
   }
   // Le moteur le moins cher par % de vie restante, et de combien.
   const best = perPoint[1] <= perPoint[0] ? 1 : 0;
   const factor = perPoint[1 - best] / perPoint[best];
   // Une décimale sous 2, pour ne jamais écrire « 1 fois moins cher ».
   put(scene, 'qp-verdict', 'Moteur ' + (best ? 'B' : 'A') + ' : ' + number(factor, factor < 2 ? 1 : 0) + ' fois moins cher par % de vie restante.');
   scene.querySelectorAll('.qpCard').forEach((card, i) => card.classList.toggle('best', i === best));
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
  // Chaque nouvelle visite retrouve l'ouverture prévue pour la soutenance.
  const initialTab=section.querySelector('[data-default-tab]');
  if(initialTab)selectPanel(initialTab.dataset.switch,initialTab.dataset.choice);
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
 site.addEventListener('input',ev=>{
  if(ev.target===signal)pause();
  // Curseur du dashboard : on se place sur le vol choisi.
  if(ev.target.dataset.live==='range'){stopLive();showCycle(+ev.target.value)}
 });
 site.addEventListener('click',ev=>{
  const node=ev.target.closest('[data-switch],[data-reveal],[data-replay],[data-toggle],[data-race],[data-detail],[data-live],#signalPlay,#menuToggle,#fullToggle');
  if(!node||node.disabled)return;
  const d=node.dataset;
  if(node===toggle)setMenu(!menu.classList.contains('open'));
  else if(node===full){
   const request=document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
   request?.catch(()=>{full.title='Plein écran indisponible dans cette fenêtre'});
  }else if(node===play)run();
  else if(d.switch){
   selectPanel(d.switch,d.choice);
  }else if(d.toggle){
   const panel=byId(d.toggle);
   if(panel){panel.hidden=!panel.hidden;node.setAttribute('aria-expanded',String(!panel.hidden))}
  }else if(d.reveal||d.replay){
   const scene=node.closest('[data-scene]')||all('[data-scene]').find(el=>el.dataset.scene===(d.reveal||d.replay));
   if(scene){if(d.reveal)reveal(scene);else resetScene(scene)}
  }else if(d.live==='play'){
   if(live.timer)stopLive();else playLive();
  }else if(d.live==='end'){
   stopLive();showCycle(live.n);
  }else if('detail' in d){
   if(node.closest('[data-scene="entretien"]'))stopLive();
   const scene=node.closest('[data-scene]');
   const view=d.detail||'detailed';
   if(scene)showDetail(scene,!scene.classList.contains(view),view);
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
  // Les champs, curseurs et contrôles 3D gardent leurs propres touches directionnelles.
  if(ev.target.closest('input,textarea,select,canvas,[contenteditable="true"],[role="slider"]'))return;
  // Un bouton cliqué garde le focus dans Chrome : les flèches doivent néanmoins changer de page.
  if(ev.key==='ArrowRight'||ev.key==='ArrowLeft'){
   const i=order.indexOf(current);
   const next=ev.key==='ArrowRight'?i+1:i-1;
   if(i>=0&&order[next]){ev.preventDefault();go(order[next])}
   return;
  }
  if(ev.key.toLowerCase()==='g'){ev.preventDefault();go('guide');return}
  // Ne pas détourner Entrée ou Espace : le navigateur active le contrôle focalisé.
  if(ev.target.closest('button,[role="button"],summary'))return;
  if(ev.key==='Enter'&&!ev.target.closest('a')){
   const scene=one('[data-page]:not([hidden]) [data-scene]:not(.revealed)');
   if(scene){ev.preventDefault();reveal(scene)}
  }
 });
})();
