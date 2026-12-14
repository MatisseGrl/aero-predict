(() => {
'use strict';
const pad = n => String(n).padStart(3,'0');
const fmt = (n,k=0) => n.toLocaleString('fr-FR',{minimumFractionDigits:k,maximumFractionDigits:k});
const euro = n => fmt(n)+'\u00a0€';
const esc = s => String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const glyph = (name,size=17) => '<span class="ico">'+icon(name,size)+'</span>';
const btn = (label,cmd,ic='',style='',extra='') => '<button type="button" class="'+style+'" data-ae="'+cmd+'" '+extra+'>'+(ic?glyph(ic):'')+label+'</button>';
const square = (name,cmd,title) => btn('',cmd,name,'sq','title="'+title+'" aria-label="'+title+'"');
const nav = (label,path,ic='',style='link') => btn(label,'to:'+path,ic,style);
const badge = (text,color='info',ic='') => '<span class="badge '+color+'">'+(ic?glyph(ic):'')+text+'</span>';
const card = (body,style='') => '<div class="card '+style+'">'+body+'</div>';
const flex = body => '<div class="flex">'+body+'</div>';
const spread = (a,b) => '<div class="spread">'+a+b+'</div>';
const stack = body => '<div class="stack">'+body+'</div>';
const pair = (a,b) => '<div class="pair">'+a+b+'</div>';
const stat = (title,value,note='') => '<div><span class="sub">'+title+'</span><strong>'+value+'</strong><p>'+note+'</p></div>';
const heading = (title,details='',actions='') => spread('<div><h1>'+title+'</h1><p>'+details+'</p></div>',flex(actions));
const callout = (a,b='',style='info') => '<div class="callout '+style+'">'+spread('<div>'+a+'</div>',b)+'</div>';
const table = (labels,rows) => {let i=0;return '<div class="tablebox"><table><thead><tr>'+labels.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.replace(/<td>/g,()=>'<td data-label="'+labels[i++%labels.length]+'">')+'</tbody></table></div>'};
const tr = (values,cmd='') => '<tr '+(cmd?'data-ae="'+cmd+'"':'')+'>'+values.map(value=>'<td>'+value+'</td>').join('')+'</tr>';
const entries = obj => Object.entries(obj).map(([label,v])=>spread('<span class="sub">'+label+'</span>','<b>'+v+'</b>')).join('');
const airports = {CDG:['Paris',2.55,49.01],LYS:['Lyon',5.09,45.73],BCN:['Barcelone',2.08,41.30],NCE:['Nice',7.21,43.66],TLS:['Toulouse',1.36,43.63],MAD:['Madrid',-3.57,40.5],LHR:['Londres',-.46,51.47],FCO:['Rome',12.25,41.80],MRS:['Marseille',5.22,43.44],AMS:['Amsterdam',4.76,52.31],BER:['Berlin',13.5,52.36],LIS:['Lisbonne',-9.14,38.77],VIE:['Vienne',16.57,48.11],ATH:['Athènes',23.94,37.94],ARN:['Stockholm',17.92,59.65],DUB:['Dublin',-6.27,53.42],OPO:['Porto',-8.68,41.24],OSL:['Oslo',11.1,60.2],BUD:['Budapest',19.26,47.43],WAW:['Varsovie',20.97,52.17],AGP:['Malaga',-4.5,36.67],HEL:['Helsinki',24.96,60.32]};
airports.ATL=['Atlanta',-84.43,33.64];
const master = '4-103';
const initial = [[master,'4-55','4-2','4-3','4-4','4-10'],['1-82','2-232']];
const longDay = d => new Date(d+'T00:00:00Z').toLocaleDateString('fr-FR',{timeZone:'UTC',weekday:'long',day:'numeric',month:'long',year:'numeric'});
const shortDay = d => new Date(d+'T00:00:00Z').toLocaleDateString('fr-FR',{timeZone:'UTC',day:'numeric',month:'short',year:'numeric'});
// Ligne de provenance affichée dans l'interface : on ne prétend jamais que ce sont des capteurs d'avions réels.
const PROV='Relevés capteurs rejoués depuis le jeu NASA C-MAPSS · estimations recalculées en direct par les 5 LSTM';
const ticketStages=['Proposition','En attente','Validée','À revoir'];
const geo={lng:6,lat:40,zoom:1};
let root,company=0,page='flotte',id=master,plane=0,playing=0,active=false,dispose=()=>{},modal='',lastFocus,filter=-1,search='',compare=[],selection,hasMotion=false;
let pendingModel='',focusReg='',pendingRewind='',globeCtl=null,S,user,sky=false,stock=[],profiles=[],flights=[],jets=[],companies=[],ticket,note,review,budget,perLeg,ops;
let measures=[],maxManual=200,manual={model:'',rows:[]};
// Lecture de la flotte : `flying` = un aller-retour est joué ; `runToken` invalide une lecture abandonnée ; `flat` = vol joué sur le globe 2D de secours.
let flying=false,runToken=0,flat=null,geoKey='';
let cursor=null,recent=false,allShap=false,addMode='catalog',revision=0,busy=false,pendingTarget='',replaying=0;
const statuses=['Alerte','Sous suivi','Moteur sain','Neuf'];
const colors=['warn','info','ok','info'];
const status=e=>badge(statuses[e.state],colors[e.state],['triangle-alert','activity','shield-check','sparkles'][e.state]);
const aircraft=i=>S.aircraft[i]?.type||'';
const product=model=>stock.find(x=>x.model===model);
const demoName=kind=>kind==='aerolease'?'AeroLease':'SkyWay Airlines';
const isScenario=()=>sky&&S.aircraft.some(a=>a.registration==='F-SKYA'&&a.left===master&&a.right==='4-55');
function hydrate(data){
 const accountChanged=user?.id!==data.user.id;
 S=data;user=S.user;sky=user.kind==='skyway';company=Number(user.kind==='aerolease');
 companies=[esc(user.company),esc(user.company)];
 S.keys=Object.keys(S.engines);

 // Rang de création : il fixe la place de parking de l'avion, donc sa route, quels que soient les ajouts suivants.
 S.aircraft.forEach((a,i)=>{a.rank=i});
 S.aircraft.sort((a,b)=>a.registration==='F-SKYA'?-1:b.registration==='F-SKYA'?1:a.registration.localeCompare(b.registration));
 jets=S.aircraft.map(a=>a.registration);
 flights=jets.map(k=>S.flights[k]||[]);
 ({ticket,note,review,ops}=S.operations);
 ({budget,perLeg}=S.settings);
 if(accountChanged){filter=-1;search='';plane=0;cursor=null;compare=[]}
 if(plane>=jets.length)plane=0;
 if(compare.length!==2||compare.some(k=>!S.keys.includes(k)))compare=company?[...initial[1]]:S.keys.slice(0,2);
}
// Minimum courant des estimations de vols restants (≥ 95 % du plafond ramené à 125 comme côté serveur), par tronçon entre deux révisions : sans révision,
// la capacité affichée ne remonte jamais (principe de précaution), même si l'estimation brute oscille.
const floors=new WeakMap();
const floorOf=data=>{
 let low=Infinity,f=floors.get(data);
 if(!f){
  const cuts=new Set((data.events||[]).map(x=>x.cycle-1));
  f=data.pred.map((v,i)=>(cuts.has(i)&&(low=Infinity),low=Math.min(low,v>=118.75?125:v)));
  floors.set(data,f);
 }
 return f;
};
const engineAt=(key,vol)=>{
 const data=S.engines[key];if(!data)return null;
 const live=vol==null,n=vol??data.n,events=data.events||[];
 // Seuls les relevés postérieurs à la dernière révision comptent : m = vols depuis cette révision.
 const since=live?data.since:Math.max(0,...events.filter(x=>x.cycle<=n).map(x=>x.cycle-1));
 const rd=floorOf(data),raw=data.pred[n-1];
 const m=n-since,grounded=live&&data.grounded,r=grounded?0:rd[n-1];
 const state=!n||m<=0?3:r<=30?0:r<125?1:2;
 // Part de vie r/(r+m) ; au plafond (r ≥ 125), borne basse 125/(125+m).
 const bound=state===2,share=state===3?null:bound?125/(125+m):r/(r+m);
 const purchase=data.price,basePrice=data.valuationPrice??purchase;
 const craft=S.aircraft.findIndex(a=>a.left===key||a.right===key);
 return {...data,key,craft,jet:jets[craft]||'Non affecté',side:craft<0?'—':S.aircraft[craft].left===key?'Gauche':'Droit',
 total:data.n,n,r,raw,rd,m,since,grounded,state,bound,share,purchase,basePrice,price:share==null?null:share*basePrice};
};
const get=key=>engineAt(key,key===id?cursor:null);
const fleet=()=>S.keys.map(k=>engineAt(k));
const alerts=()=>fleet().filter(e=>e.state===0);
const worst=list=>[...list].sort((a,b)=>(a.share??2)-(b.share??2))[0];
const valued=()=>fleet().filter(e=>e.price!==null).sort((a,b)=>b.price-a.price);
const amount=e=>e.price===null?'—':(e.bound?'≥ ':'')+euro(e.price);
// Capacité restante en % : « Neuf » sans relevé depuis la révision, « ≥ X % » au plafond de 125 vols.
const cap=e=>e.state===3?'Neuf':e.share===null?'—':(e.bound?'≥ ':'')+fmt(100*e.share,0)+' %';
// Valeur brute des cinq LSTM, gardée comme détail technique.
const vols=e=>e.state===3?'—':e.grounded?'0':e.bound?'≥ 125':fmt(e.r,1);
// Seuil d'alerte (30 vols restants) et son équivalent en % pour l'âge actuel du moteur.
const threshold=e=>'Alerte à 30 vols restants'+(e.m>0?' (≈ '+fmt(100*30/(30+e.m),0)+' %)':'');
const shapAt=(engine,n)=>Object.entries(engine.series?.[n]||{}).map(([s,v])=>({s:+s,v,name:AP.sensors[+s]||'Autre mesure'})).sort((a,b)=>Math.abs(b.v)-Math.abs(a.v));
// Each row below is one leg. Two legs in a rotation may fall on separate Paris dates.
const oneWay=i=>flights[i].flatMap(f=>[
 {day:f.day,num:f.num,from:'CDG',to:f.code,out:f.out,end:f.land},
 {day:f.day+Number(f.code==='ATL'),num:f.num+1,from:f.code,to:'CDG',out:f.back,end:f.end}
]);
const legs=i=>oneWay(i).length;
const totalLegs = ()=>flights.reduce((n,list)=>n+2*list.length,0);
const at = e => e.rd.slice(e.since,e.n).findLastIndex(v=>v>30)+e.since+2;
const keyLink = e => nav(e.ref,'moteur/'+e.key,'fan');
const headingMotor = e => e.model+' · '+(/^SN-/i.test(e.sn)?e.sn:'N° '+e.sn);
const alertNote = e => 'Seuil de 30 vols restants franchi au vol '+at(e)+'.';
const sensorID=x=>'S'+String(x.s).padStart(2,'0');
const signal=e=>shapAt(e,e.n).filter(x=>x.s>0&&x.v<0).sort((a,b)=>a.v-b.v)[0];
const signalNote=e=>{
 const x=signal(e);
 return x?' '+sensorID(x)+' à vérifier · '+esc(x.name)+'.':' Aucun capteur négatif identifié.';
};
const locateS11=()=>btn('Situer S11 en 3D','out:recherche/compresseur','box','link','title="Zone générale du compresseur · illustration"');

const reduced=()=>matchMedia('(prefers-reduced-motion: reduce)').matches;
const liveMotor=k=>engineAt(k);
const saveOps=(patch={},changes={},log='')=>api('operations',{ticket,note,review,...patch,ops:{step:ops.step,part:ops.part,inspection:ops.inspection,...changes,log:log?[...ops.log,log]:ops.log}},'PUT');
function liveDialog(){
 const e=get(id);
 return ['Analyse Aero Predict · '+e.ref,card('<h2>'+cap(e)+'</h2><p>capacité restante au vol '+e.n+' · '+(e.bound?'plafond de 125 vols atteint':fmt(e.r,4)+' vols restants retenus · estimation brute '+fmt(e.raw,4))+'</p>','dark')+
 entries(Object.fromEntries(e.members.map((v,j)=>['LSTM '+(j+1),v>=125?'Plafond atteint':fmt(v,4)+' vols'])))+
 '<p>Le serveur a recalculé cette estimation à partir des relevés enregistrés depuis la dernière révision. Les résultats sont plafonnés à 125 vols à l’affichage.</p>'];
}
const download=(type,label)=>btn(label,'export:'+type,'download','ops-download');
function csvRows(type){
 const values=e=>[companies[company],e.ref,e.key,e.model,e.sn,e.jet,e.n0,e.total-e.n0,e.n,e.purchase,e.state===3?'Neuf':(e.bound?'≥ ':'')+fmt(100*e.share,2),e.state===3?'':e.bound?'Plafond atteint':fmt(e.r,4),statuses[e.state]];
 const motorFields=['Entreprise','Référence','Identifiant','Modèle','Série','Appareil','Historique initial','Vols reçus','Vols connus','Prix d’achat (€)','Capacité restante (%)','Vols restants estimés (moyenne des 5 LSTM)','État'];
 switch(type){
  case 'catalogue':{
   if(!results().length)throw Error('Aucun moteur à exporter. Effacez les filtres.');
   return [[...motorFields,'Signal à vérifier (SHAP XGBoost)','Contribution en vols'],...results().map(e=>{
    const x=e.state===0&&signal(e);return [...values(e),x?sensorID(x):'',x?fmt(x.v,6):''];
   })];
  }
  case 'finances':return [[...motorFields,'Prix de référence du modèle (€)','Valeur indicative (€)'],...fleet().map(e=>[...values(e),e.basePrice,e.price===null?'':(e.bound?'≥ ':'')+fmt(e.price,2)])];
  case 'shap':{
   const e=get(id);
   return [['Identifiant','Référence','Vol observé','Variable','Libellé','Contribution SHAP XGBoost (vols)','Base XGBoost (vols)'],...shapAt(e,e.n).map(x=>[e.key,e.ref,e.n,x.s?sensorID(x):'Âge',x.name,fmt(x.v,6),fmt(e.base,6)])];
  }
  case 'budget':return [['Budget de décembre 2026','Poste','Quantité','Montant unitaire (€)','Montant (€)','Statut'],
   ['Entretien','Budget',1,budget,budget,'Hypothèse'],...S.interventions.map(t=>[t.id,t.title,1,t.cost,t.cost,interventionLabel[t.status]]),
   ...(isScenario()?[['INT-103','Inspection',1,provision(),provision(),stage()]]:[]),['Entretien','Solde après provision','','',budget-cost(),'Projection'],
   ...jets.map((jet,i)=>[jet,'Vols du plan de démonstration',legs(i),perLeg,legs(i)*perLeg,'Projection']),
   ['Programme','Vols et inspection',totalLegs(),'',perLeg*totalLegs()+reserves(),'Projection']];
 }
}
window.exportAeroCSV=(button,name,rows)=>exportFile('public',button,{name,rows});
async function exportFile(type,button,custom){
 if(button.disabled)return;
 const original=button.dataset.downloadLabel??=button.innerHTML;
 button.classList.add('ops-download');button.disabled=true;button.setAttribute('aria-busy','true');
 button.innerHTML=glyph('loader-circle')+'Préparation…';button.classList.add('ops-busy');
 let file,err;
 try{
  if(custom?.path)file={blob:await api(custom.path,undefined,'GET',true),name:custom.name};else{
  const quote=v=>'"'+(typeof v==='string'&&/^[=+@\-]/.test(v)&&!/^[-+]?[0-9,]+$/.test(v)?"'":"")+String(v).replace(/[\u00a0\u202f]/g,' ').replaceAll('"','""')+'"';
  const content='\ufeff'+(custom?custom.rows:csvRows(type)).map(row=>row.map(quote).join(';')).join('\r\n')+'\r\n';
  const name=custom?custom.name:'Aero-Predict-'+type+(type==='shap'?'-'+id+'-vol-'+get(id).n:'')+'.csv';
  file={blob:new Blob([content],{type:'text/csv;charset=utf-8'}),name};
 }}catch(e){err=e}
 setTimeout(()=>{
  button.classList.remove('ops-busy');button.removeAttribute('aria-busy');
  try{
   if(err)throw err;
   const a=document.createElement('a');
   a.href=URL.createObjectURL(file.blob);a.download=file.name;
   document.body.append(a);
   try{a.click()}finally{a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),60000)}
   button.innerHTML=glyph('check')+'Fichier prêt';
   if(!custom&&button.isConnected)toast('Téléchargement lancé · '+file.name);
  }catch(e){
   button.innerHTML=glyph('rotate-ccw')+'Réessayer';button.disabled=false;
   if(button.isConnected&&active)toast(e.message||'Téléchargement indisponible. Réessayez.');
   return;
  }
  setTimeout(()=>{button.innerHTML=original;button.disabled=false},1650);
 },reduced()?0:620);
}
function rail(){
 const links=[['flotte','Vue d’ensemble','layout-dashboard'],['moteurs','Moteurs','fan'],['avions','Avions','plane'],['maintenance','Maintenance','wrench'],['finances','Finances','wallet'],['comparateur','Comparateur','columns-2']];
 const anchor=['moteur','diagnostic','ajouter'].includes(page)?'moteurs':page==='budget'?'finances':page==='historique'?'maintenance':page;
 const item=([target,text,ic])=>nav(text+(target==='alertes'&&alerts().length?'<span class="count">'+alerts().length+'</span>':''),target,ic,target===anchor?'on':'');
 return '<aside class="rail">'+btn('Aero Predict','out:mission','fan','brand')+btn('<span>'+companies[company]+'<small>'+esc(user.name)+'</small></span>'+glyph('chevrons-up-down'),'modal:client','building-2','identity')+
 links.map(item).join('')+item(['alertes','Alertes','bell'])+item(['reglages','Mon compte','user-round'])+
 '<div style="flex:1"></div><hr>'+btn('Guide de démo','out:guide','book-open')+btn('Déconnexion','logout','log-out')+'</aside>';
}
const pages={avions:'Avions',flotte:'Vue d’ensemble',moteurs:'Mes moteurs',moteur:'Fiche moteur',finances:'Finances',maintenance:'Maintenance',alertes:'Alertes',diagnostic:'Diagnostic',reglages:'Mon compte',comparateur:'Comparateur',ajouter:'Ajouter un moteur',budget:'Budget',historique:'Historique'};
function top(){
 const crumbs=(['moteur','diagnostic','ajouter'].includes(page)?nav('Moteurs','moteurs')+glyph('chevron-right'):'')+(page==='diagnostic'?nav(get(id).ref,'moteur/'+id)+glyph('chevron-right'):'');
 return '<div class="topline spread">'+flex(btn('','menu','menu','sq menubtn','aria-label="Ouvrir le menu"')+'<span class="crumb">'+companies[company]+glyph('chevron-right')+crumbs+'</span><b>'+(page==='moteur'?get(id).ref:page==='finances'&&company?'Valorisation':pages[page])+'</b>')+flex(badge(cursor!=null?'Relecture':user.kind==='private'?'Espace privé':'Démonstration','info','monitor')+btn('','modal:info','info','link','aria-label="Informations sur les données"'))+'</div>';
}
function toolbar(e){
 const replay=cursor!==null;
 // Les moteurs avancent avec l'horloge de la flotte : ici, seulement la relecture et la remise à zéro.
 const actions=replay?btn(replaying?'Pause':'Continuer','replay',replaying?'pause':'play')+btn('Dernier vol','latest','skip-forward','primary'):
 (e.total>1?btn('Relire','replay','history','','title="Relire les vingt derniers vols enregistrés"'):'')+btn('Réinitialiser','modal:reset','rotate-ccw','','title="Retirer les vols reçus depuis l’ajout" '+(e.total<=e.n0&&!fleet().some(m=>e.craft>=0&&m.craft===e.craft&&m.total>m.n0)?'disabled':''));
 return '<div class="strip spread">'+flex(actions)+'<div><b>'+(replay?'Relecture · vol '+e.n+' · '+e.total+' relevés':'Relevés reçus · '+e.ref)+'</b><p>'+(replay?'Lecture seule des mesures enregistrées':(e.craft<0?'Moteur seul : il n’avance que monté sur un avion':e.jet+' · avance avec l’horloge de la flotte'))+'</p></div></div>';
}
const addButton=(style='primary')=>nav('Ajouter un moteur','ajouter','plus',style);
const emptyFleet=()=>card('<h2>Votre premier moteur</h2><p>Achetez un moteur neuf, reprenez un moteur en service ou importez les mesures de plusieurs moteurs. Chaque fiche conserve ses vols et ses estimations.</p>'+flex(addButton()+btn('Voir un exemple','modal:client','play')),'stack');
const addDays=(d,n)=>new Date(Date.parse(d+'T00:00:00Z')+n*864e5).toISOString().slice(0,10);
const dayMonth=d=>new Date(d+'T00:00:00Z').toLocaleDateString('fr-FR',{timeZone:'UTC',day:'numeric',month:'short'});
const firstDay=()=>S.clockStart||S.clock;
// Barre de temps : un seul endroit pour avancer, reculer, lire et choisir une date.
// Tant que la lecture est en pause, aucun avion ne vole : « Jour suivant » joue un seul aller-retour puis repose les avions.
function timeBar(){
 const first=firstDay(),atStart=S.clock<=first,lock=flying?' disabled':'';
 const landing=flying&&!playing;
 return '<div class="timebar" role="group" aria-label="Date de la flotte">'+
  btn('Jour précédent','day:-1','chevron-left','','title="'+(atStart?'Vous êtes au premier jour de la flotte':'Revenir un jour en arrière')+'" '+(atStart||flying?'disabled':''))+
  '<h2 class="today" aria-live="polite">'+longDay(S.clock)+'</h2>'+
  btn('Jour suivant'+glyph('chevron-right'),'day:1','','','title="Jouer l’aller-retour du jour, puis avancer d’un jour"'+lock)+
  '<label class="clockpick"><span>Aller à</span><input type="date" data-clock min="'+first+'" max="'+addDays(S.clock,31)+'" value="'+S.clock+'" aria-label="Choisir un jour de la flotte"'+lock+'></label>'+
  btn(landing?'Atterrissage…':playing?'Pause':'Lecture','run',playing?'pause':'play','primary','title="'+(landing?'Les avions atterrissent, puis la lecture s’arrête':playing?'Arrêter la lecture après l’atterrissage':'Lancer la lecture : un aller-retour par jour')+'" '+(landing?'disabled':''))+
  (atStart?'':btn('Revenir au '+dayMonth(first),'back','history','link','title="Remettre la flotte au premier jour"'+lock))+'</div>';
}
const dotColor=e=>['#d6401b','#b87400','#1a8f4d','#0066cc'][e.state];
// Un avion ne vole que si la lecture est active (ou pendant l'aller-retour d'un jour) et s'il est en état de voler.
const inAir=p=>p.status!=='sol'&&(flying||(playing&&reduced()));
const planeBadge=p=>p.status==='sol'?badge('Immobilisé','warn'):inAir(p)?badge('En vol','info'):badge('Au sol','faint');
// « Ma flotte » : une ligne par avion, sa route fixe, ses moteurs et leur capacité ; cliquer l'avion centre le globe sur sa route.
function fleetPanel(watch){
 const planes=globePlanes();
 const order=S.aircraft.map((a,i)=>i).sort((x,y)=>(S.aircraft[y].left===watch.key||S.aircraft[y].right===watch.key)-(S.aircraft[x].left===watch.key||S.aircraft[x].right===watch.key));
 const rows=order.map(i=>{
  const a=S.aircraft[i],p=planes[i],first=a.left===watch.key||a.right===watch.key;
  const motors=[a.left,a.right].map(k=>engineAt(k)).filter(Boolean).map(m=>'<li><span class="dot" style="background:'+dotColor(m)+'" aria-hidden="true"></span><span class="where">'+m.side+'</span>'+keyLink(m)+'<b>'+cap(m)+'</b></li>').join('');
  return '<div class="fleetrow'+(focusReg===a.registration?' on':'')+'">'+
   btn('<span class="reg"><b>'+esc(a.registration)+'</b><small>'+esc(a.type)+' · Paris ⇄ '+airports[p.code][0]+'</small></span>'+planeBadge(p),'focus:'+a.registration,'','fleethead','aria-pressed="'+(focusReg===a.registration)+'" title="Centrer le globe sur la route de '+a.registration+'"')+
   (p.why?'<p class="flag">'+p.why+'</p>':first&&watch.state===0?'<p class="flag">À surveiller en priorité</p>':'')+'<ul>'+motors+'</ul></div>';
 }).join('');
 return '<aside class="fleetpanel card" aria-label="Ma flotte"><h2>Ma flotte</h2><p>Chaque avion fait un aller-retour entre Paris CDG et sa destination. Cliquez sur un avion pour centrer le globe sur sa route.</p>'+(rows||'<p>Aucun avion pour le moment.</p>')+'</aside>';
}
function dashboard(){
 const list=fleet(),e=worst(list),av=alerts(),v=valued();
 const title=heading('Vue d’ensemble',companies[company]+' · '+jets.length+' avions et '+list.length+' moteurs suivis',addButton('')) ;
 if(!list.length)return title+emptyFleet()+card('<h2>Associer deux moteurs à un avion</h2><p>Une fois deux moteurs du même modèle ajoutés, choisissez leur position gauche ou droite pour suivre leurs vols ensemble.</p>'+nav('Voir les avions','avions','plane','link'),'stack');
 const exact=list.filter(x=>x.share!==null);
 const stats=card(stat('Moteurs suivis',list.length,jets.length+' avions')+stat('Alertes actives',av.length,av.map(x=>x.ref).slice(0,3).join(' · ')||'Aucune alerte')+stat('Capacité moyenne',exact.length?(exact.some(x=>x.bound)?'≥ ':'')+fmt(100*exact.reduce((n,x)=>n+x.share,0)/exact.length,0)+' %':'—',exact.length+' moteurs chiffrés')+stat('Valeur indicative',(v.some(x=>x.bound)?'≥ ':'')+euro(v.reduce((a,x)=>a+x.price,0)),v.length+' moteurs chiffrés'),'stats');
 const overview=spread('<h2>État de la flotte</h2>',nav('Tous les moteurs','moteurs','arrow-right'))+engineTable(list);
 const webgl=!!window.AeroGlobe?.supported();
 const globeBox='<div class="globewrap"><div class="globebox">'+(webgl?'':'<canvas tabindex="0" aria-label="Globe des vols de la flotte. Utilisez les flèches pour pivoter et les touches plus et moins pour zoomer."></canvas>')+
  '<div class="gtools" role="group" aria-label="Zoom du globe">'+square('plus','zoom:1','Zoom avant')+square('minus','zoom:-1','Zoom arrière')+square('locate-fixed','center','Recentrer sur les routes de la flotte')+'</div></div>'+
  '<p class="prov" role="status">'+skyNote()+'</p><p class="prov">'+PROV+' · '+S.perDay+' vols par jour et par avion, soit '+tripsPerDay()+' aller-retour'+(tripsPerDay()>1?'s':'')+' · Fonds de carte Natural Earth</p></div>';
 return title+timeBar()+'<div class="sky">'+globeBox+fleetPanel(e)+'</div>'+statusStrip(e)+stats+(jets.length?'':callout('<b>Suivre des vols en paire</b><p>Affectez deux moteurs compatibles à un avion pour les voir voler.</p>',nav('Gérer les avions','avions','plane','')))+overview;
}
function statusStrip(e){
 const repair=btn('Envoyer en révision','revision:'+e.key,'wrench');
 if(e.grounded)return callout('<b>'+headingMotor(e)+' · fin de vie estimée atteinte</b><p>'+(e.craft>=0?'L’avion '+e.jet+' est immobilisé jusqu’à la révision.':'Le moteur reste en alerte jusqu’à la révision.')+'</p>',repair,'warn');
 return e.state===0?callout('<b>'+headingMotor(e)+' · '+cap(e)+' de capacité restante</b><p>'+alertNote(e)+signalNote(e)+'</p>',nav('Diagnostic','diagnostic/'+e.key,'activity',''),'warn'):callout('<b>'+headingMotor(e)+' · '+(e.state===3?'moteur neuf':cap(e)+' de capacité restante')+'</b><p>'+threshold(e)+'.</p>',nav('Voir le moteur','moteur/'+e.key,'arrow-right'));
}
// Routes fixes : base Paris CDG ↔ une destination propre à chaque avion, tirée de son immatriculation parmi
// ces aéroports (les plus éloignés d'abord, les destinations françaises en dernier recours). Deux avions
// n'ont jamais la même destination tant qu'il en reste ; les collisions se règlent dans l'ordre de création.
const POOL=['HEL','LIS','ATH','ARN','OSL','WAW','BUD','VIE','MAD','DUB','AGP','OPO','FCO','BER','AMS','LHR','BCN','LYS','NCE','TLS','MRS'],FAR=17;
const hashOf=text=>[...text].reduce((h,c)=>(Math.imul(h,31)+c.charCodeAt(0))>>>0,7);
function routeCodes(){
 const taken=new Set(),out={};
 [...S.aircraft].sort((a,b)=>a.rank-b.rank).forEach(a=>{
  // Scénario SkyWay : SW 401 relie Paris à Atlanta (comme la page publique).
  if(a.registration==='F-SKYA'&&isScenario()){taken.add('ATL');out[a.registration]='ATL';return}
  const start=hashOf(a.registration)%FAR,code=POOL.map((_,k)=>POOL[(start+k)%POOL.length]).find(c=>!taken.has(c))||POOL[start];
  taken.add(code);out[a.registration]=code;
 });
 return out;
}
// Une journée = un aller-retour, soit 2 vols. Si perDay change, le nombre d'allers-retours joués par jour suit perDay/2.
const tripsPerDay=()=>Math.max(1,Math.round(S.perDay/2));
const TRIP_MS=7000;
// Place de parking à Paris CDG : spirale de tournesol selon le rang de création, donc stable et sans chevauchement.
// Les places restent à moins de 0,4° (≈ 40 km) de CDG : les avions sont bien posés à Paris ; les étiquettes les distinguent.
function parking(rank){
 const [lng,lat]=airports.CDG.slice(1),r=Math.min(.4,.14*Math.sqrt(rank+1)),a=rank*2.399963;
 return [lng+r*Math.sin(a)/Math.cos(lat*Math.PI/180),lat+r*Math.cos(a)];
}
function globePlanes(){
 const dest=routeCodes();
 return S.aircraft.map(a=>{
  const motors=[a.left,a.right].map(k=>engineAt(k)).filter(Boolean);
  const why=motors.length<2?'Il faut deux moteurs pour voler':motors.some(m=>m.grounded)?'Moteur en fin de vie · immobilisé':motors.some(m=>m.capped)?'Plafond de vols reçus atteint':'';
  const status=why?'sol':motors.some(m=>m.state===0)?'alerte':'vol';
  const code=dest[a.registration],at=parking(a.rank);
  return {registration:a.registration,status,why,code,at,route:[airports.CDG.slice(1),airports[code].slice(1)]};
 });
}
window.AeroPlanes=globePlanes; // lu par les parcours navigateur (tests/qa-ui.py)
// Cadrage : centre moyen de la base, des places de parking et des destinations, et rayon qui les contient tous.
function globeView(planes){
 const rad=Math.PI/180,vec=([lng,lat])=>[Math.cos(lat*rad)*Math.cos(lng*rad),Math.sin(lat*rad),-Math.cos(lat*rad)*Math.sin(lng*rad)];
 const pts=[airports.CDG.slice(1),...planes.map(p=>p.route[1])].map(vec);
 const m=pts.reduce((n,v)=>n.map((x,i)=>x+v[i]),[0,0,0]),len=Math.hypot(...m),c=m.map(x=>x/len);
 const radius=Math.max(.5,...pts.map(v=>Math.acos(Math.min(1,v[0]*c[0]+v[1]*c[1]+v[2]*c[2]))))+.05;
 return {center:[Math.atan2(-c[2],c[0])/rad,Math.asin(c[1])/rad],radius};
}
function skyNote(){
 if(!S.aircraft.length)return 'Aucun avion à suivre.';
 if(playing&&reduced())return 'Mouvement réduit : pendant la lecture, les avions sont figés à mi-route et les jours défilent.';
 if(flying)return 'Aller-retour du jour en cours : départ de Paris CDG, vers la destination, puis retour.';
 return playing?'Lecture active : chaque jour joue un aller-retour Paris CDG ⇄ destination.':'Lecture en pause : tous les avions sont posés à Paris CDG.';
}
function pickPlane(reg){
 const a=S.aircraft.find(x=>x.registration===reg);if(!a)return;
 const weakest=worst([a.left,a.right].map(k=>engineAt(k)).filter(Boolean));
 if(weakest)route('moteur/'+weakest.key);
}
function mountGlobe(){
 if(!window.AeroGlobe?.supported())return false;
 // Un seul globe : mount() rattache le même canvas au nouvel hôte après chaque render().
 const planes=globePlanes(),codes=[...new Set(planes.map(p=>p.code))];
 globeCtl=AeroGlobe.mount(root.querySelector('.globebox'),{view:globeView(planes),base:airports.CDG.slice(1),
  labels:[{kind:'base',text:'Paris CDG',lng:airports.CDG[1],lat:airports.CDG[2]},...codes.map(c=>({kind:'city',text:airports[c][0],lng:airports[c][1],lat:airports[c][2]}))],
  land:AP.land,airports:Object.entries(airports).map(([code,[,lng,lat]])=>[code,lng,lat]),planes,date:S.clock,reducedMotion:reduced(),airborne:!!(playing||flying),onPick:pickPlane});
 if(focusReg)globeCtl.focus(focusReg);
 return true;
}
function dropGlobe(){focusReg='';flatCancel();if(globeCtl){globeCtl.dispose();globeCtl=null}}
// Vol joué sur le globe 2D de secours : même durée et même aller-retour que sur le globe 3D.
function flatCancel(){if(!flat)return;clearTimeout(flat.timer);const done=flat.resolve;flat=null;done(false)}
function flyTrip(ms,trips){
 if(globeCtl)return globeCtl.fly(ms,trips);
 flatCancel();
 return new Promise(resolve=>{
  flat={start:performance.now(),dur:ms,trips,resolve,timer:setTimeout(()=>{flat=null;resolve(true)},ms)};
 });
}
// Cadrage du globe 2D : centre et zoom qui montrent toutes les routes.
function fitGeo(){
 const v=globeView(globePlanes());
 Object.assign(geo,{lng:v.center[0],lat:v.center[1],zoom:Math.max(.22,Math.min(4,.9/Math.sin(Math.min(v.radius,1.4))))});
}
// Secours sans WebGL : globe d3 en 2D. Les avions sont posés à Paris CDG, sauf pendant un aller-retour joué.
function globe(){
 const c=root.querySelector('.globebox canvas'),ctx=c.getContext('2d'),base=document.createElement('canvas'),g=base.getContext('2d');
 const sphere={type:'Sphere'},grid=d3.geoGraticule().step([10,10])(),projection=d3.geoOrthographic().precision(.35),path=d3.geoPath(projection,g);
 const planes=globePlanes(),paths=planes.map(p=>d3.geoInterpolate(p.route[0],p.route[1])),codes=['CDG',...new Set(planes.map(p=>p.code))];
 const key=JSON.stringify(planes.map(p=>[p.registration,p.code]));
 if(geoKey!==key){geoKey=key;fitGeo()}
 const visible=pt=>d3.geoDistance(pt,[geo.lng,geo.lat])<1.52;
 const shown=new Path2D('M0,-12 Q2,-11 2,-8 L2,-3 11,3 11,5 2,2 1.5,8 5,11 5,12 0,10 -5,12 -5,11 -1.5,8 -2,2 -11,5 -11,3 -2,-3 -2,-8 Q-2,-11 0,-12Z');
 let W,H,R,center,raf,drag=false,ratio,markers=[];
 const colorOf=p=>p.status==='alerte'?'#ff5a3c':p.status==='sol'?'#a9b4c2':'#7fd4ff';
 function paint(){
  W=c.clientWidth;H=c.clientHeight;if(!W||!H)return;
  ratio=Math.min(2,devicePixelRatio);base.width=c.width=Math.round(W*ratio);base.height=c.height=Math.round(H*ratio);
  ctx.setTransform(ratio,0,0,ratio,0,0);g.setTransform(ratio,0,0,ratio,0,0);
  R=Math.min(W,H)*.45*geo.zoom;
  center=[W/2,H/2];
  projection.scale(R).translate(center).rotate([-geo.lng,-geo.lat]);
  function shape(obj,fill,stroke,width=1){g.beginPath();path(obj);if(fill){g.fillStyle=fill;g.fill()}if(stroke){g.lineWidth=width;g.strokeStyle=stroke;g.stroke()}}
  // Océan sombre et terres lisibles, halo bleu pâle : le globe est posé sur le fond clair de la page.
  g.shadowColor='#5c9eff80';g.shadowBlur=ratio*26;shape(sphere,'#123a63','#9cc4f5',1.2);g.shadowBlur=0;
  shape(grid,null,'rgba(140,190,255,.12)',.65);
  shape(AP.land,'#3f7a63','rgba(190,235,215,.55)',.72);
  planes.forEach((p,i)=>{g.setLineDash([3,5]);shape({type:'LineString',coordinates:Array.from({length:51},(_,j)=>paths[i](j/50))},null,p.status==='sol'?'rgba(169,180,194,.6)':'#86c5ff',1.4);g.setLineDash([])});
  for(const code of codes){
   const pt=airports[code].slice(1);if(!visible(pt))continue;
   const [x,y]=projection(pt),main=code==='CDG';
   g.beginPath();g.arc(x,y,main?8:6,0,Math.PI*2);g.fillStyle='#86c5ff66';g.fill();
   g.beginPath();g.arc(x,y,main?4:3,0,Math.PI*2);g.fillStyle='#fff';g.fill();
   g.fillStyle='#fff';g.font='600 12px Inter, sans-serif';g.textAlign=x<center[0]?'right':'left';g.shadowBlur=5;g.shadowColor='#050506';g.fillText(main?'Paris CDG':airports[code][0],x+(x<center[0]?-12:12),y+(main?-12:4));g.shadowBlur=0;
  }
  draw()
 }
 // Position : à la place de parking, sauf pendant le vol joué (aller-retour) ou à mi-route en mouvement réduit.
 function draw(){
  ctx.clearRect(0,0,W,H);ctx.drawImage(base,0,0,W,H);markers=[];
  const u=flat?Math.min(1,(performance.now()-flat.start)/flat.dur):null,home=projection(airports.CDG.slice(1));
  planes.forEach((p,i)=>{
   let t=null;
   if(p.status!=='sol'){
    if(u!==null&&u<1){const w=(u*flat.trips)%1;t=w<.5?w*2:2-w*2}
    else if(playing&&reduced())t=.5;
   }
   const pt=t===null?p.at:paths[i](t);
   if(!visible(pt))return;
   const [x,y]=projection(pt),next=t===null?projection(p.route[1]):projection(paths[i](Math.min(1,t+.01)));
   const color=colorOf(p);
   ctx.save();ctx.translate(x,y);ctx.rotate(Math.atan2(next[1]-y,next[0]-x)+Math.PI/2);ctx.shadowBlur=7;ctx.shadowColor='#050506';ctx.fillStyle=color;ctx.fill(shown);ctx.restore();
   markers.push([x,y,p.registration]);
   // Immatriculation repoussée vers l'extérieur de la base, près de l'avion.
   let dx=x-home[0],dy=y-home[1];const d=Math.hypot(dx,dy)||1;dx/=d;dy/=d;
   if(d<3){dx=0;dy=-1}
   const lx=x+dx*30-29,ly=y+dy*24-10;
   ctx.font='600 11px Inter,sans-serif';ctx.fillStyle='rgba(5,5,6,.92)';ctx.beginPath();ctx.roundRect(lx,ly,58,20,5);ctx.fill();ctx.fillStyle=color;ctx.textAlign='center';ctx.fillText(p.registration,lx+29,ly+14);ctx.textAlign='left';
  });
 }
 // La boucle ne tourne que pendant un aller-retour joué : le reste du temps, rien ne bouge.
 function animate(){
  if(!active||!c.isConnected||!flat)return;
  draw();raf=requestAnimationFrame(animate);
 }
 function shift(dx,dy){geo.lng=(geo.lng-dx*66/R+540)%360-180;geo.lat=Math.max(-80,Math.min(80,geo.lat+dy*66/R));paint()}
 function zoom(factor){geo.zoom=Math.max(.22,Math.min(4,geo.zoom*factor));paint()}
 c.onpointerdown=x=>{c.setPointerCapture(x.pointerId);drag={x:x.clientX,y:x.clientY,moved:false}};
 c.onpointermove=x=>{if(!drag)return;const dx=x.clientX-drag.x,dy=x.clientY-drag.y;drag.x=x.clientX;drag.y=x.clientY;drag.moved=drag.moved||Math.abs(dx)+Math.abs(dy)>3;shift(dx,dy)};
 c.onpointerup=x=>{if(drag&&!drag.moved){const hit=markers.find(([a,b])=>Math.hypot(a-x.offsetX,b-x.offsetY)<20);if(hit)pickPlane(hit[2])}drag=false};
 c.onpointercancel=()=>{drag=false};
 c.onwheel=x=>{if(!x.ctrlKey&&!x.metaKey)return;x.preventDefault();zoom(x.deltaY>0?.9:1.1)};
 c.onkeydown=x=>{const moves={ArrowLeft:[-32,0],ArrowRight:[32,0],ArrowUp:[0,-32],ArrowDown:[0,32]};if(moves[x.key]){x.preventDefault();shift(...moves[x.key])}else if(['+','=','-'].includes(x.key))zoom(x.key==='-'?.8:1.25)};
 const ro=new ResizeObserver(paint);ro.observe(c);paint();if(flat)raf=requestAnimationFrame(animate);
 dispose=()=>{ro.disconnect();cancelAnimationFrame(raf)};
}
function engineTable(list){
 if(!list.length)return card('<div class="blank">Aucun moteur ne correspond à la recherche.<br>'+btn('Effacer les filtres','clear','','link')+'</div>');
 const item=e=>btn(spread('<span class="name">'+glyph('fan')+e.model+'</span>',status(e))+
 '<span class="ref">'+e.maker+' · N° '+e.sn+'<br>Réf. '+e.ref+' · '+e.jet+(e.craft<0?'':' · '+e.side)+'</span>'+
 '<span class="pairline"><span>Vols effectués<b>'+e.n+'</b></span><span>Capacité restante<b>'+cap(e)+'</b></span></span>'+
 '<span class="pairline"><span>Prix d’achat<b>'+euro(e.purchase)+'</b></span><span>Valeur estimée<b>'+amount(e)+'</b></span></span>'+
 '<span class="spread more">Ouvrir la fiche '+glyph('arrow-up-right')+'</span>','to:moteur/'+e.key,'','engine-tile');
 return '<div class="fleetgrid">'+list.sort((a,b)=>company?0:a.state-b.state||(a.share??2)-(b.share??2)).map(item).join('')+'</div>';
}
function matches(e,q){return [e.ref,e.sn,e.maker,e.model,e.jet,'dataset '+e.ds,String(e.id),pad(e.id),e.key].some(x=>String(x).toLowerCase().includes(q.toLowerCase().trim()))}
const results=()=>fleet().filter(e=>(importFilter==null||e.import_id===S.imports[importFilter]?.id)&&(filter<0||filter===e.state)&&matches(e,search));
const engineResults=()=>engineTable(results());
const searchBox=(value,what,label)=>'<label class="search">'+glyph('search')+'<input autocomplete="off" type="search" data-find="'+what+'" value="'+esc(value)+'" placeholder="'+label+'" aria-label="'+label+'"></label>';
const refHelp='La référence interne et le numéro de série sont attribués automatiquement. Vous pouvez les changer avec « Modifier la fiche ».';
function archive(){
 if(!S.imports.length)return '';
 return card('<h2>Fichiers importés</h2>'+S.imports.map((f,i)=>spread('<div class="archive"><b>'+esc(f.filename)+'</b><p>'+f.count+' moteurs · '+esc(f.created_at.slice(0,10))+'</p></div>',flex(btn('Retrouver les moteurs','findimport:'+i,'folder-open','link')+btn('CSV original','original:'+i,'download','ops-download')))).join(''),'stack');
}
let importFilter=null;
function catalogue(){
 const list=fleet();
 const banner=company&&get('1-82').price!=null&&get('2-232').price!=null?card(spread('<div><p>Écart de valeur entre '+get('1-82').ref+' et '+get('2-232').ref+'</p><h1>'+euro(Math.abs(get('1-82').price-get('2-232').price))+'</h1></div>',nav('Comparer les moteurs','comparateur','columns-2','')),'dark'):'';
 return heading(company?'Catalogue AeroLease':'Mes moteurs',list.length+' moteurs · '+jets.length+' avions',(list.length?download('catalogue','Exporter en CSV'):'')+addButton())+banner+
 (list.length?spread(searchBox(search,'fleet','Modèle, référence ou série'),'<div class="tabs">'+['Tous','Alerte','Sous suivi','Sains','Neufs'].map((s,i)=>btn(s+' '+list.filter(e=>i===0||e.state===i-1).length,'filter:'+(i-1),'',filter===i-1?'selected':'')).join('')+'</div>')+
 (importFilter!=null?callout('Fichier · '+esc(S.imports[importFilter].filename),btn('Tout afficher','clear','x','link')):'')+
 '<div id="ae-results">'+engineResults()+'</div><p>'+refHelp+'</p>'+spread(btn('Comprendre les statuts','modal:rules','info','link'),nav('Finances de la flotte','finances','arrow-right')):emptyFleet())+archive();
}
const grid=s=>'<div class="formgrid">'+s+'</div>';
const refField=e=>field('Réf. interne','ref',e?.ref||'','placeholder="Ex. FL-102" minlength="2" maxlength="32"');
const priceField=price=>field('Prix d’achat (€)','price',price,'type="number" min="0.01" step="0.01" max="1000000000"');
const searchStock=()=>searchBox('','stock','Modèle, motoriste ou avion');
const productCard=p=>'<article class="prodcard" data-model="'+esc(p.model)+'"><div class="visual" aria-hidden="true">'+glyph('fan',72)+'</div>'+
 '<div><h3>'+esc(p.model)+'</h3><p>'+esc(p.maker)+'</p></div><p class="fits">'+glyph('plane')+'Pour '+esc(p.aircraft)+'</p>'+
 '<div class="buy"><div><span class="sub">Prix catalogue</span><strong>'+euro(p.price)+'</strong></div>'+btn('Ajouter ce moteur','pick:'+esc(p.model),'plus','outline','aria-label="Ajouter le moteur '+esc(p.model)+'"')+'</div></article>';
function filterProducts(value){
 const normalized=s=>s.toLowerCase().replace(/[^a-z0-9]/g,'');
 const cards=Array.from(root.querySelectorAll('.prodcard'));
 cards.forEach(item=>{item.hidden=!normalized(item.textContent).includes(normalized(value))});
 root.querySelector('#no-product').hidden=cards.some(x=>!x.hidden);
}
// Saisie manuelle : le tableau vit dans `manual` (et non dans le DOM) pour survivre aux ajouts et retraits de lignes.
const MAX_CELLS=24;
const columnName=c=>{const [code,label,unit]=measures[c];return code+' · '+label+(unit?' ('+unit+')':'')};
const blankRow=()=>Array(MAX_CELLS).fill('');
function manualGrid(){
 const head=measures.map(([code,label,unit])=>'<th scope="col" title="'+esc(label)+'"><b>'+esc(code)+'</b><span>'+esc(label)+(unit?' ('+esc(unit)+')':'')+'</span></th>').join('');
 const body=manual.rows.map((r,i)=>'<tr><th scope="row">Vol '+(i+1)+'</th>'+r.map((v,c)=>'<td><input data-cell="'+i+':'+c+'" value="'+esc(v)+'" inputmode="decimal" autocomplete="off" aria-label="Vol '+(i+1)+' · '+esc(columnName(c))+'"></td>').join('')+'<td>'+btn('','mdel:'+i,'trash-2','sq','title="Retirer le vol '+(i+1)+'" aria-label="Retirer le vol '+(i+1)+'"')+'</td></tr>').join('');
 return '<div class="mgrid" tabindex="0" role="region" aria-label="Tableau des vols : défile horizontalement"><table><thead><tr><th scope="col">Vol</th>'+head+'<th scope="col"><span class="sr">Retirer</span></th></tr></thead><tbody>'+body+'</tbody></table></div>';
}
const manualCount=()=>'<p class="sub" id="mcount" role="status">'+manual.rows.length+' vol'+(manual.rows.length>1?'s':'')+' · '+maxManual+' maximum</p>';
function manualForm(){
 if(!manual.rows.length)manual.rows=[blankRow()];
 if(!manual.model)manual.model=stock[0].model;
 const models='<label>Modèle du moteur<select name="model">'+stock.map(p=>'<option value="'+esc(p.model)+'" '+(p.model===manual.model?'selected':'')+'>'+esc(p.maker)+' '+esc(p.model)+' · '+esc(p.aircraft)+'</option>').join('')+'</select></label>';
 const tools=flex(btn('Ajouter un vol','madd','plus','outline')+btn('Remplir avec un exemple','mexample','sparkles','outline')+btn('Vider le tableau','mclear','eraser','link'));
 const paste='<details class="paste"><summary>Coller depuis un tableur</summary><p>Copiez des lignes dans Excel, Numbers ou un CSV, puis collez-les ici. Une ligne par vol : 3 conditions de vol puis 21 capteurs, séparés par une tabulation, un point-virgule, une virgule ou un espace. Vous pouvez aussi coller directement dans une case du tableau.</p>'+
  '<textarea data-paste aria-label="Lignes à coller" placeholder="42000\t0,84\t100\t445\t548,84\t…"></textarea><p class="pasteerror" id="mpasteerr" role="alert"></p>'+btn('Insérer les lignes collées','mpaste','clipboard-paste','outline')+'</details>';
 return submit('measures',models+
  '<p>Une ligne par vol, dans l’ordre : le vol 1 est le premier. Altitude en pieds, vitesse en Mach, manette TRA en %. Les 21 capteurs gardent les unités du jeu NASA (°R, psia, tr/min). La référence, le numéro de série et le prix sont attribués automatiquement.</p>'+
  tools+'<div id="mtable">'+manualGrid()+'</div>'+manualCount()+paste,'Prédire ce moteur',nav('Annuler','moteurs','',''));
}
function refreshManual(){
 root.querySelector('#mtable').innerHTML=manualGrid();
 root.querySelector('#mcount')?.remove();root.querySelector('#mtable').insertAdjacentHTML('afterend',manualCount());
}
// Une ligne sans tabulation ni point-virgule : CSV à virgules si elle donne 24 valeurs (sinon virgule décimale, séparée par des espaces).
const splitLine=l=>/\t|;/.test(l)?l.split(/\t|;/).map(x=>x.trim()):l.split(',').length===MAX_CELLS?l.split(',').map(x=>x.trim()):l.split(/\s+/);
// Texte copié d'un tableur : tabulation, point-virgule, virgule ou espaces ; une première ligne d'en-têtes est ignorée.
function parseGrid(text){
 const lines=text.replace(/\r/g,'').split('\n').map(l=>l.trim()).filter(Boolean);
 const rows=lines.map(splitLine);
 const numeric=x=>x===''||Number.isFinite(+x.replace(',','.'));
 if(rows.length&&!rows[0].every(numeric))rows.shift();
 return rows;
}
// Insère des lignes collées à partir de (row,col) ; refuse tout le bloc s'il déborde du tableau ou contient trop de vols.
function insertGrid(rows,row=0,col=0,strict=false){
 const bad=rows.findIndex(r=>strict?r.length!==MAX_CELLS:col+r.length>MAX_CELLS);
 if(bad>=0)return 'Ligne '+(bad+1)+' : '+(strict?MAX_CELLS+' valeurs attendues (3 conditions de vol et 21 capteurs), '+rows[bad].length+' trouvées':'trop de valeurs à partir de cette case')+'.';
 if(row+rows.length>maxManual)return 'Limite de '+maxManual+' vols. Utilisez un fichier CSV pour en saisir davantage.';
 rows.forEach((r,i)=>{while(manual.rows.length<=row+i)manual.rows.push(blankRow());r.forEach((v,c)=>{manual.rows[row+i][col+c]=v})});
 return '';
}
// Met en évidence la case citée par une erreur du serveur « Vol 3 · T24 · … ».
function markCell(message){
 const m=/^Vol (\d+) · ([^ ]+)/.exec(message||'');if(!m)return;
 const c=measures.findIndex(x=>x[0]===m[2]),cell=root.querySelector('[data-cell="'+(+m[1]-1)+':'+c+'"]');
 root.querySelectorAll('[data-cell][aria-invalid]').forEach(x=>x.removeAttribute('aria-invalid'));
 if(cell){cell.setAttribute('aria-invalid','true');cell.scrollIntoView({block:'nearest',inline:'center'});cell.focus({preventScroll:true})}
}
function addEngine(){
 const tabs='<div class="tabs" role="group" aria-label="Façon d’ajouter un moteur">'+btn('Catalogue','mode:catalog','',addMode==='catalog'?'selected':'')+btn('Importer un fichier CSV','mode:csv','',addMode==='csv'?'selected':'')+btn('Saisir les mesures à la main','mode:manual','',addMode==='manual'?'selected':'')+'</div>';
 const csv=addMode==='csv',hand=addMode==='manual';
 const title=heading(csv?'Importer vos moteurs':hand?'Saisir les mesures d’un moteur':'Catalogue des moteurs',csv?'Un fichier CSV avec les mesures de vos moteurs.':hand?'Entrez à la main les vols d’un moteur : les 5 LSTM l’analysent et vous arrivez sur sa fiche.':'Choisissez un modèle. La référence et le numéro de série sont attribués automatiquement.',nav('Mes moteurs','moteurs','arrow-left'))+tabs;
 if(hand)return title+card(manualForm(),'manual');
 if(csv)return title+card(submit('csv',spread('<h2>Mesures par vol</h2>',btn('Télécharger l’exemple','example','download','ops-download'))+
 '<p>Une ligne par vol et par moteur : référence, modèle, série, prix d’achat, numéro de vol, conditions et 21 capteurs. Gardez les en-têtes de l’exemple.</p><label>Fichier CSV · 10 Mo maximum<input type="file" name="file" accept=".csv,text/csv" required></label><p>Les moteurs sont analysés ensemble. Vous pourrez récupérer le fichier original depuis votre compte.</p>','Importer et analyser',nav('Annuler','moteurs','','')))+archive();
 return title+searchStock()+'<div class="catalog">'+stock.map(productCard).join('')+'</div><div id="no-product" role="status" hidden class="blank">Aucun modèle trouvé. '+btn('Effacer la recherche','clearstock','x','link')+'</div>';
}
function addDialog(){
 const p=product(pendingModel),max=p.maxFlights||361,start=Math.min(100,max);
 return ['Ajouter un '+p.model,submit('addmodel','<div><h3>'+esc(p.maker)+' · '+esc(p.model)+'</h3><p>Pour '+esc(p.aircraft)+'</p></div>'+
  '<fieldset class="seg"><legend>État du moteur</legend><label><input type="radio" name="state" value="new" checked><span><b>Neuf</b><small>Il n’a encore jamais volé.</small></span></label>'+
  '<label><input type="radio" name="state" value="used"><span><b>Déjà en service</b><small>Il a déjà des vols à son compteur.</small></span></label></fieldset>'+
  '<div id="usedbox" class="stack" hidden><label>'+spread('<span>Vols déjà effectués</span>','<output id="nout">'+start+'</output>')+'<input type="range" name="n" min="1" max="'+max+'" value="'+start+'" step="1" aria-describedby="nhelp"></label>'+
  '<p id="nhelp">Un vol compte pour un décollage et un atterrissage. Plus il y en a, plus l’usure estimée est avancée (de 1 à '+max+' vols pour ce modèle).</p></div>'+
  '<div class="panel stack">'+entries({'Prix catalogue':euro(p.price),'Référence':'Attribuée automatiquement','N° de série':'Attribué automatiquement'})+'</div>','Ajouter à ma flotte')];
}
const curve = (e,short=false)=>'<div class="chart" data-key="'+e.key+'" data-short="'+Number(short)+'"></div>';
function graph(node){
 const e=engineAt(node.dataset.key),latest=+node.dataset.short;
 if(!e.n){node.innerHTML='<div class="blank">Aucun relevé reçu : la courbe apparaîtra après le premier vol.</div>';return ()=>{}}
 const events=e.events||[];
 // Une capacité par vol, calculée comme sur la carte : r/(r+m) depuis la dernière révision, borne basse au plafond.
 const points=[];
 for(let i=1;i<=e.n;i++){
  const since=Math.max(0,...events.filter(x=>x.cycle<=i).map(x=>x.cycle-1)),m=i-since;
  const r=e.grounded&&i===e.n?0:e.rd[i-1],capped=r>=125,raw=e.grounded&&i===e.n?0:e.pred[i-1],cr=Math.min(raw,125);
  points.push({i,since,m,capped,raw,y:100*(capped?125/(125+m):r/(r+m)),yraw:100*cr/(cr+m),limit:100*30/(30+m)});
 }
 function draw(){
  const w=node.clientWidth,h=270;if(!w)return;
  const from=latest?Math.max(1,e.total-20):1,to=Math.max(from+1,e.total,...events.map(x=>x.cycle));
  const x=d3.scaleLinear().domain([from,to]).range([52,w-22]),y=d3.scaleLinear().domain([0,100]).range([h-46,28]);
  const line=d3.line().x(d=>x(d.i)).y(d=>y(d.y)),rawLine=d3.line().x(d=>x(d.i)).y(d=>y(d.yraw)),limit=d3.line().x(d=>x(d.i)).y(d=>y(d.limit));
  const hatch=d3.area().x(d=>x(d.i)).y0(y(100)).y1(d=>y(d.y)),fill=d3.area().x(d=>x(d.i)).y0(y(0)).y1(d=>y(d.y));
  // Tronçons entre deux révisions, puis séries consécutives plafonnées ou non (elles partagent leur point de jonction).
  const segments=[];
  for(const p of points.filter(q=>q.i>=from)){
   const last=segments.at(-1);
   if(last&&last.since===p.since)last.points.push(p);else segments.push({since:p.since,points:[p]});
  }
  const runs=[];
  for(const seg of segments){
   let run=null;
   for(const p of seg.points){
    if(!run||run.capped!==p.capped){run={capped:p.capped,points:run?[run.points.at(-1)]:[]};runs.push(run)}
    run.points.push(p);
   }
  }
  const pathEnd=points.at(-1),cx=x(pathEnd.i),cy=y(pathEnd.y);
  const labels=[...new Set([0,1,2,3,4].map(i=>Math.round(from+(to-from)*i/4)))];
  const key=e.key;
  node.innerHTML='<svg role="img" aria-label="Capacité restante estimée de '+esc(e.ref)+', du vol '+from+' au vol '+e.n+'"><defs><linearGradient id="ae-fill-'+key+'" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#0066cc" stop-opacity=".24"/><stop offset="1" stop-color="#0066cc" stop-opacity=".015"/></linearGradient>'+
   '<pattern id="ae-hatch-'+key+'" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><path d="M0 0V7" stroke="#0066cc" stroke-opacity=".5" stroke-width="2"/></pattern></defs>'+
   [0,25,50,75,100].map(v=>'<path stroke="#dedee2" d="M52 '+y(v)+' H'+(w-22)+'"/><text x="46" y="'+(y(v)+4)+'" text-anchor="end">'+v+' %</text>').join('')+
   labels.map(v=>'<text x="'+x(v)+'" y="'+(h-24)+'" text-anchor="middle">'+v+'</text>').join('')+
   '<text class="axis" x="'+(52+(w-74)/2)+'" y="'+(h-6)+'" text-anchor="middle">Vols effectués</text>'+
   '<text class="axis" transform="translate(12 '+(y(50))+') rotate(-90)" text-anchor="middle">Capacité restante (%)</text>'+
   runs.filter(r=>r.capped).map(r=>'<path d="'+(hatch(r.points)||'')+'" fill="url(#ae-hatch-'+key+')"/>').join('')+
   segments.map(seg=>'<path d="'+(fill(seg.points.filter(p=>!p.capped))||'')+'" fill="url(#ae-fill-'+key+')"/>').join('')+
   segments.map(seg=>'<path d="'+(limit(seg.points)||'')+'" fill="none" stroke="#050506" stroke-width="1.4" stroke-dasharray="2 4"/>').join('')+
   segments.map(seg=>'<path class="raw" d="'+(rawLine(seg.points)||'')+'" fill="none" stroke="#a8a8ad" stroke-width="1" stroke-linejoin="round"/>').join('')+
   events.filter(ev=>ev.cycle>=from).map(ev=>{
    const px=x(Math.min(ev.cycle,to)),right=px>w-150;
    return '<path d="M'+px+' '+y(100)+' V'+y(0)+'" stroke="#c4380f" stroke-width="1.5" stroke-dasharray="5 3"/><text class="rev" x="'+(px+(right?-6:6))+'" y="18" text-anchor="'+(right?'end':'start')+'">Révision · vol '+ev.cycle+'</text>';
   }).join('')+
   runs.map(r=>'<path d="'+(line(r.points)||'')+'" fill="none" stroke="'+(r.capped?'#6e9bd1':'#0066cc')+'" stroke-width="2.5" stroke-linejoin="round"'+(r.capped?' stroke-dasharray="6 4"':'')+'/>').join('')+
   '<circle cx="'+cx+'" cy="'+cy+'" r="5" stroke="white" stroke-width="2" fill="'+(e.state===0?'#050506':'#0066cc')+'"/><path class="guide" stroke="#656569" stroke-dasharray="3 3"/></svg><div class="tip" hidden></div>';
  const tip=node.querySelector('.tip'),guide=node.querySelector('.guide');
  node.onpointermove=ev=>{
   const n=Math.max(from,Math.min(e.n,Math.round(x.invert(ev.clientX-node.getBoundingClientRect().left)))),p=points[n-1];
   tip.hidden=false;tip.textContent='Vol '+n+' · capacité '+(p.capped?'≥ ':'')+fmt(p.y,0)+' % · estimation brute '+(p.raw>=125?'≥ 125':fmt(p.raw,0))+' vols'+(p.since?' · révisé au vol '+(p.since+1):'');
   tip.style.left=Math.max(0,Math.min(w-tip.offsetWidth,x(n)-tip.offsetWidth/2))+'px';guide.setAttribute('d','M'+x(n)+' 28 V'+y(0));
  };
  if(e.key===id&&cursor!==null&&cursor>=from)node.querySelector('svg').insertAdjacentHTML('beforeend','<circle r="6" fill="#101015" stroke="white" stroke-width="2" cx="'+x(cursor)+'" cy="'+y(points[cursor-1].y)+'"/>');
  node.onclick=ev=>{if(page==='moteur'||page==='diagnostic')selectVol(Math.max(from,Math.min(e.n,Math.round(x.invert(ev.clientX-node.getBoundingClientRect().left)))))};
  node.onpointerleave=()=>{tip.hidden=true;guide.removeAttribute('d')};
 }
 const ro=new ResizeObserver(draw);ro.observe(node);draw();return ()=>ro.disconnect();
}
function selectVol(n){
 pause();cursor=n===S.engines[id].n?null:n;render();
}
function chartCard(e){
 // Dernière borne basse observée au plafond de 125 vols, pour la légende.
 const capped=[];
 for(let i=1;i<=e.n;i++)if(e.rd[i-1]>=125){const since=Math.max(0,...(e.events||[]).filter(x=>x.cycle<=i).map(x=>x.cycle-1));capped.push(100*125/(125+i-since))}
 const legend='<ul class="legend"><li><i class="k line"></i>Capacité restante estimée</li><li><i class="k dots"></i>Seuil d’alerte (30 vols restants)</li><li><i class="k raw"></i>Estimation brute des 5 LSTM</li>'+
  (capped.length?'<li><i class="k hatch"></i>Le modèle ne distingue pas au-delà de 125 vols : au moins '+fmt(capped.at(-1),0)+' %</li>':'')+
  ((e.events||[]).length?'<li><i class="k rev"></i>Révision : le moteur repart de relevés neufs, la capacité remonte puis décroît de nouveau</li>':'')+'<li class="rule">La capacité ne remonte qu’après une révision (principe de précaution).</li></ul>';
 return card(spread('<div><span class="heading-mini">Aero Predict · Courbe</span><h2>Capacité restante estimée</h2></div>','<div class="tabs">'+btn('Historique','chart:0','',recent?'':'selected')+btn('Derniers vols','chart:1','',recent?'selected':'')+'</div>')+curve(e,recent)+(e.n?legend:'')+
 (e.n?'<div class="history"><span>Vol '+e.n+(e.n>e.n0?' · reçu':' · historique')+'</span><input aria-label="Relire le vol" type="range" min="1" max="'+e.total+'" value="'+e.n+'" data-history><span>'+threshold(e)+'</span></div>':''),'stack');
}
const priceFor=(e,r)=>e.basePrice*r/(e.m+r);
function dispersion(e){
 if(!e.n)return callout('La valorisation sera disponible après la première estimation interprétable.');
 if(e.state===3)return callout('<b>Valeur à recalculer</b><p>Le moteur repart de relevés neufs : la valeur s’affichera dès le premier vol suivant.</p>');
 if(e.grounded)return callout('<b>Valeur indicative · '+amount(e)+'</b><p>Fin de vie estimée atteinte : envoyez le moteur en révision.</p>',btn('Règles','modal:rules','info','link'),'warn');
 if(e.bound)return callout('<b>Valeur minimale · '+amount(e)+'</b><p>Le modèle atteint son plafond de 125 vols : la valeur affichée est un minimum, calculée sur '+euro(e.basePrice)+'.</p>',btn('Règles','modal:rules','info','link'));
 const members=e.members||[];
 if(!members.length||e.n!==e.total)return callout('Valeur indicative · '+amount(e)+'<p>La dispersion est disponible au dernier relevé.</p>');
 const low=Math.min(e.price,priceFor(e,Math.min(...members))),high=Math.max(e.price,priceFor(e,Math.max(...members)));
 return card('<h2>Fourchette de valeur</h2>'+spread('<div><p>Basse</p><b>'+euro(low)+'</b></div>','<div style="text-align:right"><p>Haute</p><b>'+euro(high)+'</b></div>')+'<div class="bar" style="overflow:visible"><i style="position:absolute;background:var(--blue);height:22px;width:5px;top:-6px;left:'+100*(e.price-low)/Math.max(1,high-low)+'%"></i></div><div style="text-align:center"><strong class="price blue">'+amount(e)+'</strong><p>Estimation Aero Predict</p></div><p>Les bornes indiquent la dispersion des cinq prédictions LSTM, ramenée sur la valeur retenue. La valeur centrale repose sur le minimum de leur moyenne depuis la dernière révision (principe de précaution), avec un prix de référence de '+euro(e.basePrice)+' pour le modèle '+e.model+'.</p>','stack');
}
function engineHero(e){
 const tool=(cmd,ic,title)=>'<button type="button" class="sq" data-engine-action="'+cmd+'" title="'+title+'" aria-label="'+title+'">'+glyph(ic)+'</button>';
 return '<div class="card hero" data-engine-stage><div class="rig" data-engine3d="fiche" data-model="'+e.model+'" data-serial="'+e.sn+'" aria-label="Illustration 3D du moteur '+e.model+'"></div>'+
 '<div class="hint">'+glyph('rotate-3d')+'3D · Glisser pour pivoter</div>'+
 '<div class="readout"><span class="eyebrow">'+e.model+' · '+e.jet+(e.craft<0?'':' · '+e.side)+'</span><strong class="'+(e.state===3?'word':'')+'">'+cap(e)+'</strong><p>'+(!e.n?'0 vol effectué':e.state===3?'Révisé · en attente de relevés':e.bound?'au moins · plafond de 125 vols':'capacité restante')+'</p></div>'+
 '<div class="tools">'+tool('spin','fan','Animer ou arrêter la soufflante')+tool('in','plus','Agrandir')+tool('out','minus','Réduire')+tool('reset','rotate-ccw','Recadrer')+'</div></div>';
}
const origin={saisie:'Mesures saisies à la main',seed:'Historique de démonstration',manual:'Historique repris à la création',purchase:'Achat neuf',csv:'Relevés importés'};
function engineDetail(){
 const e=get(id),a=S.aircraft[e.craft],other=a&&engineAt(a.left===id?a.right:a.left),x=signal(e);
 const imp=S.imports.findIndex(f=>f.id===e.import_id);
 const details=heading(headingMotor(e)+' '+status(e),esc(e.maker)+' · Réf. interne '+esc(e.ref)+' · '+(cursor!==null?'Relecture du vol '+e.n:e.n?'Vol '+e.n+' · dernier relevé reçu':'En attente du premier vol'),
 (e.n&&!cursor?btn('Recalculer','predict','refresh-cw'):'')+btn('Modifier la fiche','modal:edit','pencil')+(e.n&&e.m>0&&cursor===null&&!e.grounded?btn('Envoyer en révision','modal:repair','wrench'):'')+(e.n?nav('Voir le diagnostic','diagnostic/'+id,'activity',e.grounded&&cursor===null?'':'primary'):''));
 const banner=e.grounded&&cursor===null?callout('<b>Fin de vie estimée atteinte : '+(a?'l’avion '+a.registration+' est immobilisé':'le moteur reste en alerte')+' jusqu’à la révision</b><p>Après la révision, le moteur repart de relevés neufs et les modèles recalculent l’estimation.</p>',btn('Envoyer en révision','modal:repair','wrench'),'warn'):'';
 const revisions=(e.events||[]).length?callout('<b>Révisions · '+e.events.map(x=>'vol '+x.cycle+' ('+shortDay(x.day)+')').join(' · ')+'</b><p>Les estimations ne tiennent compte que des relevés postérieurs à la dernière révision.</p>'):'';
 return details+banner+'<div class="motorhero">'+engineHero(e)+chartCard(e)+'</div>'+card(toolbar(e),'flush')+revisions+
 card(stat('Historique initial',e.n0,origin[e.source])+stat('Vols reçus',e.total-e.n0,'Depuis l’ajout')+stat('Prix d’achat',euro(e.purchase),'Référence du modèle · '+euro(e.basePrice))+stat('Valeur estimée',amount(e),e.share==null?'Non chiffrée':cap(e)+' du prix de référence'),'stats')+
 (a?callout('<b>'+a.type+' · '+a.registration+'</b><p>Autre moteur · '+other.side.toLowerCase()+' · '+other.model+' · '+other.n+' vols</p>',keyLink(other)):callout('<b>Non affecté</b><p>Associez deux moteurs '+e.model+' à un '+product(e.model).aircraft+'.</p>',nav('Gérer les avions','avions','plane','')))+
 (e.n?card(spread('<div><h2>Diagnostic du vol '+e.n+'</h2><p>'+(x?sensorID(x)+' · '+esc(x.name)+' · '+fmt(x.v,2)+' vols dans l’estimation XGBoost.':'Aucune contribution négative disponible.')+'</p></div>',nav('Voir les contributions','diagnostic/'+id,'activity','link'))):'')+
 pair(card('<h2>Fiche technique</h2>'+entries({'Réf. interne':esc(e.ref),'Moteur':esc(e.maker)+' · '+e.model,'N° de série':esc(e.sn),'Jeu de données':e.ds,'Régimes de vol':'Ceux du moteur NASA de référence'})+
 '<p>'+refHelp+' Les modèles 3D illustrent des familles de moteurs. '+PROV+'.</p>'+flex((e.n?btn('Mesures CSV','readings','download'):'')+(imp>=0?btn('CSV original','original:'+imp,'download'):'')+btn('Modifier la fiche','modal:edit','pencil','link')),'stack'),dispersion(e))+
 spread(nav('Mes moteurs','moteurs','arrow-left'),btn('Comprendre les statuts','modal:rules','info','link'));
}
function diagnostic(){
 const e=get(id),effects=shapAt(e,e.n),total=effects.reduce((n,x)=>n+x.v,0),dominant=effects.filter(x=>+x.s>0).sort((a,b)=>a.v-b.v)[0];
 const title=heading('Diagnostic · '+headingMotor(e),e.ref+' · Vol '+e.n+' · Jeu '+e.ds,(effects.length?download('shap','Détail SHAP'):'')+nav('Fiche moteur','moteur/'+id,'arrow-left',''));
 if(!e.n)return title+chartCard(e)+card(toolbar(e),'flush');
 if(!effects.length)return title+chartCard(e)+card(toolbar(e),'flush')+callout('<b>Contributions indisponibles pour ce vol</b><p>Sélectionnez un relevé plus récent.</p>',btn('Dernier vol','latest','skip-forward','primary'));
 const scale=Math.max(...effects.map(x=>Math.abs(x.v)))||1;
 const signed=v=>(v>0?'+':'')+fmt(v,2);
 const lines=effects.slice(0,allShap?effects.length:6).map(x=>'<div class="barline">'+spread('<span>'+(+x.s?'<b>S'+String(x.s).padStart(2,'0')+'</b> · ':'')+esc(x.name)+'</span>','<b class="'+(x.v<0?'red':'blue')+'">'+signed(x.v)+' vols</b>')+'<div class="bar"><i style="width:'+100*Math.abs(x.v)/scale+'%;background:'+(x.v<0?'#050506':'#0066cc')+'"></i></div></div>').join('');
 return title+chartCard(e)+
 (e.state===0&&dominant&&dominant.v<0?callout('<b>Capteur '+sensorID(dominant)+' · '+esc(dominant.name)+'</b><p>Cette mesure réduit le plus l’estimation XGBoost, de '+fmt(Math.abs(dominant.v),2)+' vols. Elle ne suffit pas à identifier une panne.</p>',flex(status(e)+(dominant.s===11?locateS11():''))):'')+
 pair(card('<h2>Influence des mesures · SHAP</h2>'+lines+(effects.length>6?btn(allShap?'Replier':'Voir les '+effects.length+' contributions','effects',allShap?'chevron-up':'chevron-down','link'):''),'stack'),
 stack(card('<h2>Lecture du modèle XGBoost</h2>'+entries({'Point de départ':fmt(e.base,2)+' vols','Somme des effets':signed(total)+' vols','Estimation XGBoost':cursor===null?fmt(e.xgb,2)+' vols':'Voir le dernier relevé'})+'<div class="line"></div><p>Le signe − indique une baisse, le signe + une hausse. Les mesures sont classées par amplitude.</p>','stack')+
 card('<h2>Prévision de la flotte</h2><strong class="price">'+cap(e)+'</strong><p>'+(e.bound?'Plafond de 125 vols atteint : capacité minimale.':vols(e)+' vols restants estimés · '+threshold(e))+'</p><p>Aero Predict utilise la moyenne de cinq réseaux LSTM pour le suivi. Les contributions SHAP expliquent uniquement le modèle XGBoost.</p>'+btn('Solution technique','out:technique','arrow-up-right',''),'dark stack')))+card(toolbar(e),'flush');
}
function compareView(){
 if(S.keys.length<2)return heading('Comparateur')+callout('Ajoutez au moins deux moteurs pour les comparer.',addButton());const [a,b]=compare.map(get);
 return heading('Comparateur','Choisissez deux moteurs pour comparer leur valeur estimée.',nav('Finances','finances','sliders-horizontal',''))+
 (a.share!=null&&b.share!=null?card('<p>Écart de valeur indicative</p><strong class="price">'+euro(Math.abs(a.price-b.price))+'</strong><p>'+(a.price>b.price?a.ref:b.ref)+' présente la valeur la plus élevée.</p>','dark'):callout('Comparaison partielle · au moins un moteur sans estimation chiffrée.'))+
 '<div class="columns">'+[a,b].map((e,i)=>stack(card('<label>Moteur '+(i?'B':'A')+'<select data-comparison="'+i+'">'+fleet().map(x=>'<option value="'+x.key+'" '+(x.key===e.key?'selected':x.key===compare[1-i]?'disabled':'')+'>'+headingMotor(x)+' · '+x.ref+'</option>').join('')+'</select></label>'+spread(keyLink(e),status(e))+entries({'Prix d’achat':euro(e.purchase),'Prix de référence':euro(e.basePrice),'Vols effectués':e.n,'Capacité restante':cap(e),'Valeur indicative':amount(e)}),'stack')+dispersion(e))).join('')+'</div>'+callout('Une valeur proportionnelle à la capacité restante permet de comparer les moteurs. Une expertise de marché doit aussi examiner les pièces et l’historique d’entretien.');
}
function planesView(){
 const title=heading('Mes avions','Chaque avion vole avec deux moteurs compatibles. Associez-les ici.',btn('Ajouter un avion','modal:addplane','plus','primary'));
 const free=fleet().filter(e=>e.craft<0);
 const planes=S.aircraft.map((a,i)=>{
  const left=get(a.left),right=get(a.right);
  const position=e=>card('<h3>'+e.side+' · '+e.model+'</h3>'+spread(keyLink(e),status(e))+'<p>N° '+e.sn+' · '+e.n+' vols · '+cap(e)+' de capacité restante'+(e.grounded?' · fin de vie':'')+'</p>','stack');
  return card(spread('<div class="pair-banner">'+glyph('plane')+'<div><h2>'+esc(a.registration)+'</h2><p>'+esc(a.type)+' · '+left.model+'</p></div></div>',flex((left.grounded||right.grounded?badge('Immobilisé','warn','triangle-alert'):'')+btn('Modifier la paire','assign:'+i,'pencil')))+
  '<div class="columns">'+position(left)+position(right)+'</div>'+spread('<p>Les deux moteurs suivent le régime du moteur gauche.</p>',flex(btn('Contrôler','paircheck:'+i,'activity','',left.n&&right.n?'':'disabled title="Aucun relevé reçu"')+btn('Vol supplémentaire','fly:'+a.left,'play','',left.grounded||right.grounded?'disabled title="Fin de vie : révision requise"':'title="Ajoute un vol au jour courant, en plus des deux vols quotidiens de l’horloge"'))),'stack');
 }).join('');
 return title+(planes||callout('<b>Aucun avion enregistré</b><p>Ajoutez deux moteurs du même modèle, puis indiquez leur position sur l’appareil.</p>',addButton()))+
 spread('<h2>Moteurs sans avion · '+free.length+'</h2>',addButton(''))+(free.length?engineTable(free):'<p>Aucun moteur disponible.</p>');
}
function pairOptions(model,a,regime){
 const free=fleet().filter(e=>e.model===model&&e.ds%2===regime&&(e.craft<0||a?.registration===e.jet));
 return grid(['left','right'].map((side,i)=>'<label>Moteur '+(i?'droit':'gauche')+'<select name="'+side+'">'+free.map((e,j)=>'<option value="'+e.key+'" '+((a?e.key===a[side]:i===j)?'selected':'')+'>'+e.ref+' · '+e.model+' · N° '+e.sn+'</option>').join('')+'</select></label>').join(''));
}
function pairDialog(edit){
 const a=edit?S.aircraft[plane]:null;
 const choices=stock.flatMap(p=>[0,1].map(regime=>({...p,regime}))).filter(p=>a?p.aircraft===a.type&&get(a.left).ds%2===p.regime:fleet().filter(e=>e.craft<0&&e.model===p.model&&e.ds%2===p.regime).length>=2);
 const label=edit?'Modifier la paire':'Ajouter un avion';
 if(!choices.length)return [label,callout('<b>Deux moteurs libres requis</b><p>Ajoutez deux exemplaires du même modèle, tous deux à régime fixe (jeux 1 ou 3) ou variable (jeux 2 ou 4).</p>')+addButton()];
 return [label,submit(edit?'assign':'addplane',(a?'<h3>'+esc(a.registration)+' · '+esc(a.type)+'</h3>':field('Immatriculation','registration','','placeholder="F-AP01" minlength="2" maxlength="32"')+
 '<label>Appareil compatible<select name="type">'+choices.map(p=>'<option value="'+p.aircraft+'" data-regime="'+p.regime+'">'+p.aircraft+' · '+p.model+' · régime '+(p.regime?'fixe':'variable')+'</option>').join('')+'</select></label>')+
 '<div id="pairOptions">'+pairOptions(choices[0].model,a,choices[0].regime)+'</div><p>Choisissez deux moteurs distincts de même régime. Inversez leurs positions ou remplacez-les par des moteurs libres et compatibles.</p>',edit?'Enregistrer la paire':'Créer l’avion')];
}
function alertsScreen(){
 const list=alerts();
 return heading('Centre d’alertes',list.length+' alerte'+(list.length===1?'':'s')+' · '+S.keys.length+' moteurs suivis',btn('Règles d’alerte','modal:rules','info'))+
 (list.length?list.map(e=>card(spread('<h2>'+e.ref+' · '+cap(e)+' de capacité restante</h2>',flex((e.n&&e.m>0?btn('Envoyer en révision','revision:'+e.key,'wrench',e.grounded?'primary':''):'')+nav('Ouvrir la fiche','moteur/'+e.key,'arrow-right','')))+
 pair(stack(curve(e,true)+'<p>Dernières estimations · '+threshold(e)+'</p>'),stack('<h3>'+signalNote(e).trim()+'</h3><p>Un signal à vérifier, sans preuve de panne.</p>'+entries({'Alerte ouverte':'Vol '+at(e),'Dernière mesure':'Vol '+e.n,'Appareil':e.jet})+nav('Examiner les capteurs','diagnostic/'+e.key,'activity','')+(isScenario()&&e.key===master?nav('Examiner l’intervention','maintenance','wrench','primary'):''))),'stack')).join(''):callout('<b>Aucune alerte à ce vol</b><p>Une alerte s’ouvre à 30 vols restants ou moins, soit environ 30/(30 + vols depuis la dernière révision) en capacité.</p>',nav('Voir la flotte','flotte','arrow-right'),'ok'))+
 '<p>Les signaux SHAP expliquent XGBoost. La validation d’un créneau d’inspection ne clôture pas l’alerte et ne vaut pas autorisation de vol.</p>';
}
const activeInspection=()=>isScenario()&&engineAt(master).state===0;
const stage=()=>activeInspection()?ticketStages[ticket]:'En veille';
const provision=()=>activeInspection()?7000:0;
const spent=()=>S.interventions.filter(t=>t.status==='closed').reduce((n,t)=>n+t.cost,0);
const reserves=()=>provision()+S.interventions.filter(t=>t.status!=='closed').reduce((n,t)=>n+t.cost,0);
const cost=()=>spent()+reserves();
function scenarioMaintenance(){
 const e=get(master),open=activeInspection();
 const title=heading('Maintenance','SkyWay Airlines · Décembre 2026',nav('Historique','historique','history',''));
 if(!open)return title+callout('<b>Aucune intervention proposée sur '+e.jet+'</b><p>Le moteur '+e.ref+' se situe au-dessus du seuil d’alerte à cette étape de la relecture.</p>',nav('Revoir la flotte','flotte','arrow-right'),'ok');
 const message=['Créneau à examiner','Demande envoyée · en attente de validation','Créneau validé','Révision de la demande à préparer'][ticket];
 return title+
 callout('<b>'+message+' · '+e.ref+'</b><p>'+cap(e)+' de capacité restante. Le plan de démonstration prévoit '+legs(0)+' vols pour cet avion. L’alerte reste active.</p>',nav('Fiche moteur','moteur/'+master,'arrow-right'),ticket===2?'ok':'warn')+
 pair(card(spread('<h2>Paris CDG · Atelier 2</h2>',badge(stage(),ticket===2?'ok':'info'))+
 entries({'Créneau proposé':longDay(addDays(S.clock,1)),'Inspection':'03 h 00 – 09 h 00','Départ prévu de SW 401':'10 h 30','Provision fictive':euro(7000)})+
 '<div class="line"></div>'+btn(['Préparer la demande','Examiner la demande','Voir la validation','Réviser la demande'][ticket],'modal:'+(ticket===1||ticket===2?'review':'request'),'arrow-right','primary'),'stack'),
 card('<h2>Inspection au sol</h2><p>Le créneau proposé précède le départ de Paris. Le programme reste à réexaminer.</p>','stack'))+
 card(spread('<h2>Suivi du dossier INT-103</h2>',nav('Budget d’entretien','budget','wallet'))+
 '<div class="track">'+['Alerte ouverte','Créneau proposé','Demande envoyée',ticket===3?'Révision demandée':'Créneau validé'].map((l,i)=>'<div class="'+(i<2||i===2&&ticket||i===3&&ticket>=2?'done':'')+'">'+l+'</div>').join('')+'</div>'+
 (review?'<p>Responsable maintenance · '+esc(review)+'</p>':'')+'<p>Démonstration locale. Aucun message envoyé, aucune réservation effectuée. La navigabilité relève du personnel habilité.</p>','stack');
}
const interventionLabel={pending:'En attente',approved:'Validée',closed:'Clôturée'};
function register(){
 const first=activeInspection()?[tr([dayMonth(addDays(S.clock,1)),nav('INT-103','maintenance'),keyLink(get(master)),'Inspection technique',stage(),euro(7000),''])]:[];
 const rows=S.interventions.map((t,i)=>tr([esc(t.date),esc(t.id),keyLink(get(t.key)),esc(t.title),interventionLabel[t.status],euro(t.cost),btn('Détails','ticket:'+i,'chevron-right','link')]));
 return first.length+rows.length?card(table(['Date','Dossier','Moteur','Opération','Statut','Coût',''],[...first,...rows].join('')),'flush'):callout('Aucune intervention enregistrée.');
}
function maintenance(){
 const title=isScenario()?scenarioMaintenance():heading('Maintenance','Suivez les interventions et validez les créneaux d’inspection.',nav('Historique','historique','history','')+nav('Budget','budget','wallet',''));
 return title+spread('<h2>Interventions</h2>',S.keys.length?btn('Nouvelle intervention','modal:intervention','plus',''):addButton())+register();
}
function historyView(){
 return heading('Historique des interventions','Dossiers de '+companies[company],nav('Suivi','maintenance','arrow-left','')+nav('Budget','budget','wallet','primary'))+register()+
 card('<h2>Activité du compte</h2>'+S.events.map(t=>spread('<span>'+esc(t.message)+'</span>','<span class="sub">'+esc(t.created)+'</span>')).join(''),'stack');
}
function budgetView(){
 return heading('Budget d’entretien','Hypothèses budgétaires',nav('Finances','finances','arrow-left','')+download('budget','Coûts CSV')+btn('Hypothèses','modal:costs','sliders-horizontal','primary'))+
 card(stat('Budget d’entretien',euro(budget),budget?fmt(cost()/budget*100,1)+' % après provision':'')+stat('Coûts réalisés',euro(spent()))+stat('Provision',euro(reserves()))+stat('Solde disponible',euro(budget-cost()),'Après provision'),'stats dark')+
 spread('<h2>Interventions</h2>',nav('Historique','historique','history'))+register()+
 '<h2>Plan de vols de démonstration</h2><p>Plan fictif, indépendant de l’horloge de la flotte : il sert seulement au calcul du budget.</p>'+
 card(table(['Appareil','Vols du plan de démonstration','Coût par vol','Coût des vols','Inspection prévue','Total prévisionnel'],jets.map((jet,i)=>tr([jet,legs(i),euro(perLeg),euro(perLeg*legs(i)),i===0?euro(provision()):'—',euro(perLeg*legs(i)+(i===0?provision():0))])).join('')),'flush')+
 callout('<b>'+euro(perLeg*totalLegs()+reserves())+' pour les '+totalLegs()+' vols du plan de démonstration et les inspections proposées</b><p>Le coût par vol est fictif. Seuls les frais d’entretien sont déduits du budget de maintenance.</p>');
}
function finances(){
 const v=valued(),sum=v.reduce((n,e)=>n+e.price,0),unvalued=fleet().filter(e=>e.price===null);
 const buttons=nav('Budget d’entretien','budget','wallet','');
 const bars=v.map(e=>'<div class="barline">'+spread(flex(keyLink(e)+'<span class="sub">'+cap(e)+'</span>'),'<b>'+amount(e)+'</b>')+'<div class="bar"><i style="width:'+100*e.share+'%"></i></div><p>Prix d’achat · '+euro(e.purchase)+' &nbsp; Prix de référence · '+euro(e.basePrice)+'</p></div>').join('');
 return heading(company?'Valorisation des moteurs':'Finances de la flotte','Combien valent vos moteurs aujourd’hui ? La valeur suit la capacité restante.',buttons+download('finances','Valeurs CSV'))+
 card(stat('Valeur cumulée',(v.some(x=>x.bound)?'≥ ':'')+euro(sum),v.length+' moteurs chiffrés sur '+S.keys.length)+stat('Achats',euro(fleet().reduce((s,e)=>s+e.purchase,0)),'Ensemble des moteurs')+stat('Plan de vols fictif',euro(perLeg*totalLegs()),totalLegs()+' vols de démonstration'),'stats dark')+
 pair(card('<h2>Valeur estimée par moteur</h2>'+(bars||'<p>Aucune valeur chiffrée pour le moment.</p>'),'stack'),stack(
 card('<h2>Règle de calcul</h2><p>Valeur estimée = capacité restante × prix de référence du modèle ('+stock.map(p=>p.model+' '+euro(p.price)).join(' · ')+'). Un moteur au plafond de 125 vols n’a qu’une valeur minimale. Le prix d’achat saisi reste affiché mais n’entre pas dans la valeur.</p>'+btn('Méthode de valorisation','out:marche','arrow-up-right','link'),'stack')+
 nav('Comparer les moteurs','comparateur','columns-2','primary')))+
 (unvalued.length?callout('<b>'+unvalued.map(e=>e.ref).join(' · ')+'</b><p>Moteurs neufs ou tout juste révisés : ils entrent dans la valeur dès leur premier vol.</p>',btn('Règles','modal:rules','info','link')):'')+
 '<p>Ces montants sont indicatifs. Une expertise du moteur reste nécessaire pour estimer sa valeur de marché.</p>';
}
function settings(){
 return heading('Mon compte',companies[company],btn('Changer de compte','modal:client','chevrons-up-down')+btn('Déconnexion','logout','log-out'))+
 '<div class="columns">'+card('<h2>Profil</h2>'+entries({'Entreprise':companies[company],'Nom':esc(user.name),'E-mail':esc(user.email),'Compte':user.kind==='private'?'Privé':'Démo partagée'})+btn('À propos des données','modal:info','info','link'),'stack')+
 card('<h2>Seuils et coûts</h2>'+entries({'Seuil d’alerte':'30 vols restants','Plafond':'125 vols','Coût par vol':euro(perLeg)})+flex(btn('Modifier les coûts','modal:costs','wallet')+btn('Comprendre les statuts','modal:rules','info','link')),'stack')+'</div>'+
 card(spread('<div><h2>Données enregistrées</h2><p>'+S.keys.length+' moteurs · '+jets.length+' avions · '+S.imports.length+' imports. Le serveur conserve vos données après déconnexion.</p></div>',user.kind==='private'?nav('Mes moteurs','moteurs','fan'):btn('Réinitialiser la démo','modal:restore','rotate-ccw')))+archive();
}
const field=(label,name,value,attrs='')=>'<label>'+label+'<input name="'+name+'" value="'+esc(value)+'" '+attrs+' required></label>';
const submit=(cmd,body,label,alt='')=>'<form class="stack" data-form="'+cmd+'">'+body+'<p class="formerror" role="alert"></p>'+spread(alt||btn('Annuler','dismiss'),'<button type="submit" class="primary">'+label+'</button>')+'</form>';
const memo=(label,value)=>'<label>'+label+'<textarea name="note" maxlength="700">'+esc(value)+'</textarea></label>';
function dialogBody(key){
 const e=get(id);
 switch(key){
  case 'client':return ['Changer de compte','<p>Vos modifications restent enregistrées dans le compte actuel. Les deux démonstrations sont partagées.</p>'+demoButtons()+btn('Se connecter à un autre compte','logout','log-out')];
  case 'info':return ['À propos des données','<p>Le serveur enregistre les moteurs, leurs relevés, les fichiers importés et les opérations du compte. Les démonstrations sont partagées. Utilisez un compte privé pour vos propres données.</p><p>'+PROV+'. Les relevés sont ceux de moteurs d’entraînement NASA : les estimations y sont plus précises que sur des moteurs réels inconnus. Les modèles commerciaux, trajets et prix sont illustratifs. Aucune opération ne vaut autorisation de vol.</p>'];
  case 'edit':return ['Modifier la fiche',submit('edit',grid(refField(e)+priceField(e.purchase))+'<p>'+refHelp+'</p><p>L’historique enregistré est conservé.</p>','Enregistrer')];
  case 'reset':return ['Retirer les vols reçus ?',submit('reset','<p>Retirer les vols reçus '+(e.craft<0?'de '+e.ref:'des deux moteurs de '+e.jet)+' et retrouver l’historique initial. Les révisions postérieures sont retirées aussi. Les mesures d’origine et les fichiers importés seront conservés.</p>','Réinitialiser')];
  case 'paircheck':{
   const a=S.aircraft[plane];
   return ['Contrôle de '+a.registration,[get(a.left),get(a.right)].map(m=>card(spread('<b>'+m.side+' · '+m.model+'</b>',status(m))+spread(keyLink(m),'<b>'+cap(m)+' de capacité restante</b>')+'<p>'+signalNote(m)+'</p>'+nav('Diagnostic','diagnostic/'+m.key,'activity','link'),'stack')).join('')+'<p>Estimations recalculées sur le serveur. Toute décision nécessite une validation humaine.</p>'];
  }
  case 'addplane':case 'assign':return pairDialog(key==='assign');
  case 'intervention':return ['Nouvelle intervention',submit('intervention','<label>Moteur<select name="key">'+fleet().map(x=>'<option value="'+x.key+'">'+x.ref+' · '+x.model+'</option>').join('')+'</select></label>'+field('Opération','title','','maxlength="100"')+grid(field('Date','date','2026-12-14','type="date"')+field('Coût prévu (€)','cost',0,'type="number" min="0" step="0.01"'))+memo('Note',''),'Créer la demande')];
  case 'ticket':{
   const t=S.interventions[selection];
   const header=entries({'Dossier':esc(t.id),'Moteur':get(t.key).ref,'Date':esc(t.date),'Opération':esc(t.title),'Statut':interventionLabel[t.status]});
   return ['Intervention',header+(t.status==='closed'?entries({'Montant':euro(t.cost),'Note':esc(t.note||'—')}):submit('ticket',field('Montant (€)','cost',t.cost,'type="number" step="0.01" min="0"')+memo('Note',t.note||''),t.status==='pending'?'Valider':'Clôturer'))];
  }
  case 'rules':return ['Comprendre les statuts','<p>La capacité restante est la part de vie : r / (r + n), où r est le nombre de vols restants estimés (moyenne des 5 LSTM, retenue à son plus bas depuis la dernière révision : la capacité ne remonte qu’après une révision) et n le nombre de vols effectués depuis cette révision.</p>'+badge('Alerte','warn','triangle-alert')+'<p>30 vols restants ou moins (équivalent 30 / (30 + n) en capacité). L’équipe examine la trajectoire et les créneaux disponibles. En fin de vie estimée sans révision, le moteur reste à 0 vol restant et son avion est immobilisé.</p>'+badge('Sous suivi','info','activity')+'<p>Plus de 30 et moins de 125 vols restants estimés. La valeur est proportionnelle à la capacité restante.</p>'+badge('Moteur sain','ok','shield-check')+'<p>À partir de 125 vols restants, le plafond d’entraînement empêche de donner une durée précise : la capacité s’affiche comme un minimum (« ≥ X % ») et la valeur aussi. Ce libellé ne certifie ni l’état réel du moteur ni sa navigabilité.</p>'+badge('Neuf','info','sparkles')+'<p>Aucun relevé depuis l’ajout ou la dernière révision.</p>'+btn('Explication technique','out:technique/limites','arrow-up-right','link')];
  case 'repair':return ['Envoyer '+e.ref+' en révision ?',submit('repair','<p>La révision remet le moteur en bon état : ses capteurs repartent d’un début de vie et les modèles recalculent l’estimation à partir de ces seuls nouveaux relevés. L’événement sera tracé sur la courbe au vol '+(e.total+1)+', le '+longDay(S.clock)+'.</p>'+(e.grounded?'<p>L’avion '+e.jet+' pourra de nouveau voler.</p>':'')+'<p>La capacité repart d’un moteur neuf : elle remonte, puis décroît de nouveau.</p>','Envoyer en révision')];
  case 'live':return liveDialog();
  case 'request':return ['Demande d’inspection · INT-103',submit('request',
   entries({'Moteur':get(master).ref+' · F-SKYA','Atelier':'Paris CDG · 2',[longDay(addDays(S.clock,1))]:'03 h 00 – 09 h 00','Provision fictive':euro(7000)})+
   (review?callout('Révision demandée<p>'+esc(review)+'</p>','','warn'):'')+
   memo('Note à l’équipe technique',note||'Alerte moteur gauche avant le vol SW 401. Le signal S11 reste à examiner. Départ en attente.')+'<p>Démonstration locale, sans envoi ni réservation.</p>','Envoyer la demande')];
  case 'review':{
   const summary=badge(ticket===2?'Créneau validé':'En attente de validation',ticket===2?'ok':'info')+'<p>Paris CDG · Atelier 2 · '+longDay(addDays(S.clock,1))+' de 03 h à 09 h</p><p>'+esc(note)+'</p>';
   return ['Dossier INT-103 · Maintenance',ticket===2?summary+'<p>'+esc(review)+'</p>'+nav('Voir la provision','budget','wallet','primary'):summary+submit('review',
    ['Atelier et équipe disponibles','Dossier technique examiné','Programme de vols réévalué'].map(x=>'<label class="check"><input type="checkbox" required>'+x+'</label>').join('')+
    memo('Commentaire du responsable',review)+'<p>Cette validation porte sur le créneau uniquement.</p>','Valider le créneau',btn('Demander une révision','revise'))];
  }
  case 'costs':return ['Hypothèses budgétaires',submit('costs',field('Budget d’entretien de décembre (€)','budget',budget,'type="number" min="1" max="999999999"')+field('Coût par vol (€, hypothèse)','perLeg',perLeg,'type="number" min="0" max="9999999"')+'<p>Les dépenses réalisées et la provision d’inspection restent celles du scénario.</p>','Mettre à jour')];
  case 'addmodel':return addDialog();
  case 'rewind':{
   const undone=revisionsAfter(pendingRewind);
   return ['Revenir au '+shortDay(pendingRewind)+' ?',submit('rewind','<p>La flotte retrouve son état de ce jour-là : les vols reçus après cette date sont retirés. «\u00a0Jour suivant\u00a0» rejouera les mêmes relevés.</p>'+
    '<p><b>Ces révisions seront annulées :</b></p><ul class="list">'+undone.map(x=>'<li>'+x.ref+' · vol '+x.cycle+' · '+shortDay(x.day)+'</li>').join('')+'</ul>','Revenir au '+dayMonth(pendingRewind))];
  }
  case 'restore':return ['Réinitialiser '+companies[company]+' ?',submit('restore','<p>Les moteurs ajoutés, imports et modifications de cette démo partagée seront supprimés pour tous ses utilisateurs. Les données de l’autre entreprise seront conservées.</p>','Réinitialiser')];
 }
}
function openDialog(key){
 const wasPlaying=playing||replaying||flying;pause();
 if(!modal){lastFocus=document.activeElement;if(wasPlaying)render()}
 modal=key;
 const [title,contents]=dialogBody(key),dialog=root.querySelector('dialog');
 dialog.innerHTML=stack(spread('<h2 id="ae-title">'+title+'</h2>',square('x','dismiss','Fermer'))+contents);
 if(!dialog.open)dialog.showModal();
 dialog.querySelector('input,textarea,select,button')?.focus();
}
function dismiss(){
 root.querySelector('dialog')?.close();modal='';
 const clockInput=root.querySelector('[data-clock]');if(clockInput)clockInput.value=S.clock;
 lastFocus?.focus?.({preventScroll:true});
}
function toast(text){
 const element=root.querySelector('.toast');if(!element)return;
 element.textContent=text;element.hidden=false;
 setTimeout(()=>element.hidden=true,3200);
}
const demoButtons=()=>'<div class="demo-entry">'+btn('SkyWay Airlines','demo:skyway','plane-takeoff')+btn('AeroLease','demo:aerolease','building-2')+'</div>';
function screen(content){
 dispose();dispose=()=>{};dropGlobe();modal='';
 root.innerHTML='<div class="ae access">'+content+'<div class="toast" role="status" hidden></div></div>';
 window.AeroEngine?.refresh();
}
function gate(register=false){
 const kind=register?'register':'login';
 const form='<form class="stack" data-form="'+kind+'">'+
 (register?grid(field('Entreprise','company','','autocomplete="organization" maxlength="100"')+field('Nom complet','name','','autocomplete="name" maxlength="100"')):'')+
 field('Adresse e-mail','email','','type="email" autocomplete="username" maxlength="254"')+
 field('Mot de passe'+(register?' · 8 caractères minimum':''),'password','','type="password" minlength="8" maxlength="128" autocomplete="'+(register?'new':'current')+'-password"')+
 '<p class="formerror" role="alert"></p><button class="primary" type="submit">'+(register?'Créer mon compte':'Se connecter')+'</button></form>';
 screen('<div class="gate"><section class="identity-panel">'+btn('Aero Predict','out:mission','fan','brand')+'<div class="intro-engine" data-engine3d="mini" aria-label="Moteur 3D"></div><div><h2>Votre flotte, vol après vol.</h2><p>Retrouvez vos moteurs, leurs historiques et vos opérations dans votre espace privé.</p></div></section>'+
 '<section class="stack"><div class="tabs">'+btn('Connexion','gate:login','',register?'':'selected')+btn('Créer un compte','gate:register','',register?'selected':'')+'</div><h1>'+(register?'Créer un compte':'Espace client')+'</h1>'+form+
 '<div class="line"></div><div><h3>Essayer un compte de démo</h3><p>Accès direct, données partagées. Utilisez des données fictives.</p></div>'+demoButtons()+'</section></div>');
}
function loadingPage(label){
 screen(card('<h2>Aero Predict</h2><p role="status">'+label+'</p><progress aria-label="Chargement"></progress>','stack'));
}
function failure(err){
 screen(card('<h2>Connexion au service interrompue</h2><p role="alert">'+esc(err.message)+'</p>'+flex(btn('Réessayer','retry','refresh-cw','primary')+btn('Retour au site','out:mission','arrow-left','link')),'stack'));
}
// Arrêt immédiat (navigation, fenêtre ouverte, erreur) : le vol en cours est annulé et le jour n'est pas enregistré.
// L'arrêt doux de la lecture (bouton Pause) laisse au contraire l'avion atterrir : voir `click('run')`.
function pause(){clearInterval(replaying);playing=replaying=0;runToken++;globeCtl?.cancel();flatCancel();flying=false}
function replayHistory(){
 const on=!!replaying;pause();
 if(!on){
  const n=S.engines[id].n;
  if(cursor===null)cursor=Math.max(1,n-20);
  replaying=setInterval(()=>{
   cursor++;
   if(cursor>=n){cursor=null;pause()}
   hasMotion=true;render();hasMotion=false;
  },1000);
 }
 render();
}
function route(target){pause();go('app/'+target)}
async function transition(task,button=null){
 if(busy)return;
 const token=revision;
 busy=true;
 const line=document.createElement('span');line.className='activity-line';line.role='progressbar';line.setAttribute('aria-label','Requête en cours');
 (root.querySelector('dialog[open]')||root.querySelector('.ae'))?.append(line);
 const old=button?.innerHTML;
 if(button){button.disabled=true;button.innerHTML=glyph('loader-circle')+'En cours…'}
 try{await task()}
 catch(err){
  if(token!==revision||!active)return;
  if(playing){pause();render()}
  const error=root.querySelector('dialog[open] .formerror')||root.querySelector('form .formerror');
  if(err.status===401&&S){S=user=null;importFilter=null;gate();toast('Session expirée. Reconnectez-vous.')}
  else if(error)error.textContent=err.message;
  else if(root.querySelector('dialog[open]'))root.querySelector('dialog .stack').insertAdjacentHTML('beforeend','<p role="alert" class="formerror">'+esc(err.message)+'</p>');
  else toast(err.message);
 }finally{
  busy=false;line.remove();
  if(button?.isConnected){button.disabled=false;button.innerHTML=old}
 }
}
async function mutate(promise,message='',target=''){
 const token=revision,data=await promise;
 if(!active||token!==revision)return;
 hydrate(data);cursor=null;
 if(target==='created'){
  filter=-1;search='';importFilter=null;
  target=data.created?.length===1?'moteur/'+data.created[0]:'moteurs';
 }
 if(target){route(target);return}
 render();if(message)toast(message);
}
async function authenticate(kind,data,target){
 const token=revision;
 await api('auth/'+kind,data);
 if(!active||token!==revision)return;
 S=user=null;importFilter=null;
 if(kind==='logout'){pendingTarget='';route('accueil');return}
 route(target||'accueil');
}
function submitForm(ev){
 ev.preventDefault();
 const f=ev.target,form=new FormData(f),d=Object.fromEntries(form),cmd=f.dataset.form;
 transition(async()=>{
  switch(cmd){
   case 'login':case 'register':return authenticate(cmd,d);
   case 'addmodel':return mutate(d.state==='used'?api('engines/manual',{model:pendingModel,n:+d.n}):api('engines/purchase',{model:pendingModel}),'','created');
   case 'csv':return mutate(api('imports',form),'','created');
   case 'measures':
    try{await mutate(api('engines/measures',{model:manual.model,rows:manual.rows}),'','created')}
    catch(err){markCell(err.message);throw err}
    return;
   case 'edit':return mutate(api('engines/'+id,{ref:d.ref,...(+d.price===get(id).purchase?{}:{price:+d.price})},'PATCH'),'Fiche enregistrée');
   case 'reset':return mutate(api('engines/'+id+'/reset',{}),'Historique initial restauré');
   case 'repair':return mutate(api('engines/'+id+'/repair',{}),'Révision enregistrée · le moteur repart en bon état');
   case 'addplane':case 'assign':
    if(d.left===d.right)throw Error('Choisissez deux moteurs distincts.');
    return mutate(cmd==='assign'?api('aircraft/'+jets[plane],d,'PUT'):api('aircraft',d),'Paire enregistrée');
   case 'costs':return mutate(api('settings',Object.fromEntries(Object.entries(d).map(([k,v])=>[k,+v])),'PATCH'),'Hypothèses enregistrées');
   case 'request':return mutate(saveOps({ticket:1,note:d.note},{},'Créneau soumis pour validation'),'Demande en attente de validation');
   case 'review':return mutate(saveOps({ticket:2,review:d.note},{},'Créneau validé'),'Créneau validé');
   case 'rewind':return mutate(api('fleet/rewind',{until:pendingRewind}),'Flotte ramenée au '+longDay(pendingRewind));
   case 'restore':importFilter=null;filter=-1;search='';return mutate(api('reset',{}),'','accueil');
   case 'intervention':return mutate(api('interventions',{...d,cost:+d.cost}),'Intervention créée');
   case 'ticket':{
    const t=S.interventions[selection];
    return mutate(api('interventions/'+t.id,{status:t.status==='pending'?'approved':'closed',cost:+d.cost,note:d.note},'PATCH'),'Dossier enregistré');
   }
  }
 },ev.submitter);
}
function advance(count,key=id){
 return transition(async()=>{
  hasMotion=true;
  try{await mutate(api('engines/'+key+'/simulate',{count}))}finally{hasMotion=false}
 });
}
const revisionsAfter=until=>S.keys.flatMap(k=>(S.engines[k].events||[]).filter(x=>x.day>until).map(x=>({...x,ref:S.engines[k].ref})));
// Retour dans le temps : si des révisions seraient annulées, on demande d'abord confirmation.
function rewindTo(until){
 pendingRewind=until;
 if(revisionsAfter(until).length)return openDialog('rewind');
 return transition(()=>mutate(api('fleet/rewind',{until}),'Flotte ramenée au '+longDay(until)));
}
// Horloge de la flotte : un jour (ou jusqu'à une date) pour tous les avions.
function advanceFleet(body){
 return transition(()=>mutate(api('fleet/advance',body)));
}
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
// Un jour joué : chaque avion en état de voler fait son aller-retour (départ CDG, destination, retour CDG),
// puis le jour est enregistré côté serveur : la date et les valeurs changent à l'atterrissage, sans saut.
// En mouvement réduit ou sans avion apte, le jour avance sans animation.
async function playDay(){
 if(flying)return;
 if(!reduced()&&active&&page==='flotte'&&globePlanes().some(p=>p.status!=='sol')){
  const token=runToken;
  flying=true;
  const landed=flyTrip(TRIP_MS,tripsPerDay());
  render();
  const ok=await landed;
  flying=false;
  // Vol annulé (navigation, fenêtre ouverte) : le jour n'est pas enregistré.
  if(!ok||token!==runToken||!active||page!=='flotte'){if(active&&page==='flotte'&&!modal)render();return}
 }
 await advanceFleet({days:1});
}
// Lecture : un jour après l'autre, tant que le bouton n'a pas été pressé ; l'onglet masqué la met en pause.
async function playLoop(token){
 for(let first=true;;first=false){
  await sleep(first?300:reduced()?1500:600);
  if(!playing||token!==runToken||!active||page!=='flotte')return;
  if(document.hidden){pause();render();return}
  await playDay();
 }
}
function focusPlane(reg){
 focusReg=focusReg===reg?'':reg;
 if(globeCtl)globeCtl.focus(focusReg||null);
 else{
  const p=globePlanes().find(x=>x.registration===reg);
  if(focusReg&&p)Object.assign(geo,{lng:(p.at[0]+p.route[1][0])/2,lat:(p.at[1]+p.route[1][1])/2,zoom:2.2});
  else fitGeo();
  return render();
 }
 root.querySelectorAll('.fleetrow').forEach(r=>{const on=r.querySelector('.fleethead').dataset.ae==='focus:'+focusReg;r.classList.toggle('on',on);r.querySelector('.fleethead').setAttribute('aria-pressed',on)});
}
function click(ev){
 const control=ev.target.closest('[data-ae]');
 if(!control||control.disabled)return;
 const [action,arg]=control.dataset.ae.split(':');
 if(busy)return;
 // Pendant un aller-retour, seuls l'arrêt de la lecture, le globe et la navigation répondent.
 if(flying&&!['run','focus','zoom','center','to','out','menu','modal','dismiss'].includes(action))return;
 switch(action){
  case 'retry':return routePage();
  case 'gate':return gate(arg==='register');
  case 'demo':return transition(()=>authenticate('demo',{account:arg},pendingTarget||(arg==='aerolease'?'moteurs':'flotte')),control);
  case 'logout':return transition(()=>authenticate('logout',{}),control);
  case 'export':return exportFile(arg,control);
  case 'example':return exportFile('',control,{path:'example.csv',name:'Moteurs-Aero-Predict.csv'});
  case 'readings':return exportFile('',control,{path:'engines/'+id+'/readings.csv',name:'Mesures-'+get(id).ref+'.csv'});
  case 'original':{
   const f=S.imports[+arg];return exportFile('',control,{path:'imports/'+f.id+'/file',name:f.filename});
  }
  case 'findimport':filter=-1;search='';importFilter=+arg;return route('moteurs');
  case 'to':return route(arg);
  case 'out':
   if(arg==='recherche/compresseur'){
    const back=document.getElementById('inspectionBack'),diagnostic=page==='diagnostic';
    back.href=diagnostic?'#app/diagnostic/'+id:'#app/moteur/'+id;
    back.lastChild.textContent=diagnostic?' Retour au diagnostic':' Retour à la fiche moteur';
   }
   pause();return go(arg);
  case 'menu':root.querySelector('.ae').classList.toggle('open');return;
  case 'modal':return openDialog(arg);
  case 'dismiss':return dismiss();
  case 'ticket':selection=+arg;return openDialog('ticket');
  case 'assign':plane=+arg;return openDialog('assign');
  case 'revise':return transition(()=>mutate(saveOps({review:root.querySelector('textarea').value.trim()||'Vérifier la disponibilité de l’équipe.',ticket:3},{},'Révision du créneau demandée')),control);
  case 'revision':id=arg;return openDialog('repair');
  case 'day':{pause();
   const done=+arg<0?rewindTo(addDays(S.clock,+arg)):playDay();
   // Le rendu remplace le bouton : on rend le focus clavier à « Jour suivant/précédent ».
   return Promise.resolve(done).then(()=>{if(!modal&&active&&(!document.activeElement||!root.contains(document.activeElement)||document.activeElement===document.body))root.querySelector('[data-ae="day:'+arg+'"]:not([disabled])')?.focus({preventScroll:true})})}
  case 'back':pause();return rewindTo(firstDay());
  case 'focus':return focusPlane(arg);
  case 'predict':return transition(async()=>{pause();await mutate(api('engines/'+id+'/predict',{}));if(active&&page==='moteur')openDialog('live')},control);
  case 'effects':allShap=!allShap;break;
  case 'chart':recent=!!+arg;if(recent&&cursor!=null&&cursor<get(id).total-20)cursor=null;break;
  case 'filter':filter=+arg;break;
  case 'mode':addMode=arg;break;
  case 'madd':if(manual.rows.length>=maxManual){toast('Limite de '+maxManual+' vols.');return}manual.rows.push(blankRow());refreshManual();root.querySelector('#mtable tbody tr:last-child input')?.focus();return;
  case 'mdel':manual.rows.splice(+arg,1);if(!manual.rows.length)manual.rows=[blankRow()];refreshManual();return;
  case 'mclear':manual.rows=[blankRow()];refreshManual();return;
  case 'mexample':return transition(async()=>{
   const data=await api('example-measures?model='+encodeURIComponent(manual.model));
   if(!active||page!=='ajouter')return;
   manual.rows=data.rows.map(r=>r.map(v=>String(+v.toFixed(4))));refreshManual();toast('Exemple rempli : '+manual.rows.length+' vols du jeu NASA.');
  },control);
  case 'mpaste':{
   const box=root.querySelector('[data-paste]'),err=root.querySelector('#mpasteerr'),rows=parseGrid(box.value);
   err.textContent=rows.length?insertGrid(rows,manual.rows.every(r=>r.every(v=>v===''))?0:manual.rows.length,0,true):'Rien à insérer. Collez d’abord des lignes.';
   if(!err.textContent){box.value='';refreshManual()}
   return;
  }
  case 'pick':pendingModel=arg;return openDialog('addmodel');
  case 'clearstock':root.querySelector('[data-find=stock]').value='';filterProducts('');return;
  case 'clear':filter=-1;search='';importFilter=null;break;
  case 'replay':return replayHistory();
  case 'run':
   // Arrêt doux : l'avion en vol atterrit et le jour est enregistré, puis la lecture s'arrête.
   if(playing){if(flying)playing=0;else pause()}
   else{playing=1;const token=++runToken;setTimeout(()=>playLoop(token),0)}
   break;
  case 'paircheck':plane=+arg;return transition(async()=>{await mutate(api('preflight',{registration:jets[plane]}));if(active&&page==='avions')openDialog('paircheck')},control);
  case 'fly':return advance(1,arg);
  case 'latest':pause();cursor=null;break;
  case 'zoom':if(globeCtl){globeCtl.zoom(+arg>0?1.25:.8);return}geo.zoom=Math.max(.22,Math.min(4,geo.zoom*(+arg>0?1.26:1/1.26)));break;
  case 'center':focusReg='';root.querySelectorAll('.fleetrow.on').forEach(r=>r.classList.remove('on'));if(globeCtl){globeCtl.reset();return}fitGeo();break;
 }
 render();
 root.querySelector('button[data-ae="'+control.dataset.ae+'"]')?.focus({preventScroll:true});
}
function input(ev){
 if(ev.target.dataset.cell!=null){const [r,c]=ev.target.dataset.cell.split(':');manual.rows[+r][+c]=ev.target.value;ev.target.removeAttribute('aria-invalid');return}
 if(ev.target.name==='n'&&ev.target.type==='range')root.querySelector('#nout').textContent=ev.target.value;
 if(ev.target.dataset.find==='stock')filterProducts(ev.target.value);
 if(ev.target.dataset.find==='fleet'){search=ev.target.value;root.querySelector('#ae-results').innerHTML=engineResults()}
 if(ev.target.matches('[data-history]'))ev.target.previousElementSibling.textContent='Vol '+ev.target.value;
}
// Saisie clavier de la date : rien n'est appliqué à chaque chiffre ou flèche, seulement à Entrée ou en quittant le champ.
let dateTyping=false;
// focusout n'existe pas en propriété « on… » : écouteurs posés à l'ouverture, retirés à la fermeture.
const blurClock=ev=>{if(dateTyping&&ev.target.dataset?.clock!=null){const el=ev.target;dateTyping=false;if(el.value!==S.clock)commitClock(el)}};
const pointClock=ev=>{if(ev.target.dataset?.clock!=null)dateTyping=false};
function commitClock(el){
 const v=el.value;dateTyping=false;
 pause();
 if(v>S.clock)advanceFleet({until:v});
 else if(v&&v<firstDay()){render();toast('La flotte commence le '+shortDay(firstDay())+'.')}
 else if(v&&v<S.clock)rewindTo(v);
 else render();
}
function change(ev){
 const el=ev.target,f=el.form,v=el.value;
 if(el.dataset.clock!=null){if(!dateTyping)commitClock(el);return}
 if(['altitude','power','mach'].includes(el.name)){f.elements.profile.value='custom';return}
 if(el.hasAttribute('data-history')){selectVol(+v);root.querySelector('[data-history]')?.focus({preventScroll:true});return}
 if(el.dataset.comparison!=null){compare[+el.dataset.comparison]=v;render();return}
 if(!f)return;
 switch(el.name){
  case 'type':root.querySelector('#pairOptions').innerHTML=pairOptions(stock.find(x=>x.aircraft===v).model,null,+el.selectedOptions[0].dataset.regime);break;
  case 'left':case 'right':{
   const other=f.elements[el.name==='left'?'right':'left'];
   if(other.value===v)other.value=[...other.options].find(o=>o.value!==v)?.value||'';
   break;
  }
  case 'state':root.querySelector('#usedbox').hidden=v!=='used';break;
  case 'model':manual.model=v;break;
  case 'profile':{
   if(v==='custom')return;
   const profile=profiles.find(x=>x.id===v);
   for(const k of ['altitude','mach','power'])f.elements[k].value=profile[k];
  }
 }
}
// Collage d'un bloc de tableur dans une case : il remplit le tableau à partir de cette case.
function pasteCell(ev){
 const el=ev.target,text=ev.clipboardData?.getData('text')||'';
 if(el.dataset?.cell==null||!/[\t\n;]/.test(text.trim())&&text.trim().split(',').length!==MAX_CELLS)return;
 ev.preventDefault();
 const [r,c]=el.dataset.cell.split(':').map(Number),rows=text.replace(/\r/g,'').split('\n').filter(x=>x.trim()).map(splitLine),err=insertGrid(rows,r,c);
 if(err)toast(err);else refreshManual();
}
function keydown(ev){
 if(ev.target.dataset?.clock!=null){
  if(ev.key==='Enter'){ev.preventDefault();commitClock(ev.target)}
  else if(ev.key!=='Tab'&&!ev.metaKey&&!ev.ctrlKey)dateTyping=true;
  return;
 }
 if(ev.key==='Escape'&&!modal)root.querySelector('.ae')?.classList.remove('open');
}
const views={avions:planesView,flotte:dashboard,moteurs:catalogue,moteur:engineDetail,ajouter:addEngine,finances,maintenance,alertes:alertsScreen,diagnostic,reglages:settings,comparateur:compareView,budget:budgetView,historique:historyView};
function render(){
 const previous=root.querySelector('[data-engine-stage]');dispose();dispose=()=>{};modal='';
 root.innerHTML='<div class="ae">'+rail()+'<button type="button" class="scrim" data-ae="menu" aria-label="Fermer le menu"></button><div class="workspace">'+top()+'<div class="region stack">'+views[page]()+'</div></div><dialog class="dialog" aria-labelledby="ae-title"></dialog><div class="toast" role="status" hidden></div></div>';
 const stage=root.querySelector('[data-engine-stage]');
 if(stage&&previous&&previous.querySelector('.rig').dataset.serial===get(id).sn){
  previous.querySelector('.readout').replaceWith(stage.querySelector('.readout'));stage.replaceWith(previous);
 }
 window.AeroEngine?.refresh();
 const dialog=root.querySelector('dialog');
 dialog.oncancel=ev=>{ev.preventDefault();dismiss()};
 dialog.onclick=ev=>{if(ev.target===dialog){const rect=dialog.getBoundingClientRect();if(ev.clientX<rect.left||ev.clientY<rect.top||ev.clientX>rect.right||ev.clientY>rect.bottom)dismiss()}};
 if(root.querySelector('.globebox')){if(!mountGlobe())globe()}
 else{dropGlobe();const stop=[...root.querySelectorAll('.chart')].map(graph);dispose=()=>stop.forEach(f=>f())}
}
async function open(path){
 const token=++revision,entering=!active;
 pause();active=true;
 root=document.getElementById('app');
 root.onclick=click;root.oninput=input;root.onchange=change;root.onsubmit=submitForm;root.onkeydown=keydown;root.addEventListener('focusout',blurClock);root.addEventListener('pointerdown',pointClock);root.onpaste=pasteCell;
 let [target,motor]=path.split('/');
 pendingTarget='';
 try{
  if(!S||entering){
   loadingPage('Ouverture de votre espace…');
   let [{user:session},catalog]=await Promise.all([api('session'),api('catalog')]);
   if(token!==revision)return;
   stock=catalog.products;profiles=catalog.profiles;measures=catalog.measures;maxManual=catalog.maxManualFlights;
   // « avant-vol » reste reconnu : la landing y renvoie encore et le routeur redirige ensuite vers l’accueil
   const demo=target==='loueur'?'aerolease':target==='compagnie'||motor==='skyway'||target==='avant-vol'||initial[0].includes(motor)?'skyway':'';
   if(demo&&session?.kind!==demo){
    if(session?.kind==='private'){
     pendingTarget=path;
     screen(card('<h2>Ouvrir la démo '+demoName(demo)+' ?</h2><p>Votre session '+esc(session.company)+' sera fermée. Vos données seront conservées.</p>'+flex(nav('Rester sur mon compte','accueil','','')+btn('Ouvrir '+demoName(demo),'demo:'+demo,'arrow-right','primary')),'stack'));
     return;
    }
    loadingPage('Préparation du compte de démonstration…');
    session=(await api('auth/demo',{account:demo})).user;
   }
   if(!session){gate();return}
   const state=await api('state');
   if(token!==revision)return;
   hydrate(state);
  }
  if(!Object.hasOwn(views,target))target=company?'moteurs':'flotte';
  if(['moteur','diagnostic'].includes(target)&&!S.keys.includes(motor))target='moteurs';
  if(id!==motor||!['moteur','diagnostic'].includes(target))cursor=null;
  id=S.keys.includes(motor)?motor:isScenario()?master:S.keys[0];
  page=target;allShap=false;recent=false;
  if(page==='ajouter'){addMode='catalog';manual={model:'',rows:[]}}
  render();
 }catch(err){
  if(token!==revision)return;
  if(err.status===401){S=user=null;gate()}else{failure(err)}
 }
}
function close(){
 if(!active)return;
 revision++;active=false;pause();dispose();dropGlobe();modal='';S=user=null;importFilter=null;
 root.onclick=root.oninput=root.onchange=root.onsubmit=root.onkeydown=root.onpaste=null;root.removeEventListener('focusout',blurClock);root.removeEventListener('pointerdown',pointClock);
 root.replaceChildren();window.AeroEngine?.refresh();
}
window.Enterprise={open,close};
})();
