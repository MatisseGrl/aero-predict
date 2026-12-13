(() => {
'use strict';
const pad = n => String(n).padStart(3,'0');
const fmt = (n,k=0) => n.toLocaleString('fr-FR',{minimumFractionDigits:k,maximumFractionDigits:k});
const euro = n => fmt(n)+' €';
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
const datasets = ['','Laboratoire · conditions constantes, dégradation du compresseur','Vols simulés · altitude, vitesse et poussée variables, dégradation du compresseur','Laboratoire · conditions constantes, dégradation du compresseur ou de la soufflante','Vols simulés · altitude, vitesse et poussée variables, dégradation du compresseur ou de la soufflante'];
const date = n => new Date(Date.UTC(2026,11,n)).toLocaleDateString('fr-FR',{timeZone:'UTC',weekday:'short',day:'numeric',month:'short'});
const time = t => t.replace(':',' h ');
const ticketStages=['Proposition','En attente','Validée','À revoir'];
const geo={lng:6,lat:48,zoom:1};
let routeSVG;let root,company=0,page='flotte',id=master,plane=0,playing=0,active=false,dispose=()=>{},modal='',lastFocus,filter=-1,search='',compare=[],selection,hasMotion=false;
let S,user,sky=false,stock=[],profiles=[],flights=[],jets=[],companies=[],ticket,note,review,budget,perLeg,ops,fromDemo=false;
let cursor=null,recent=false,allShap=false,addMode='purchase',revision=0,busy=false,pendingTarget='',replaying=0;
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
 S.keys=Object.keys(S.engines);S.price=S.settings.price;
 S.aircraft.sort((a,b)=>a.registration==='F-SKYA'?-1:b.registration==='F-SKYA'?1:a.registration.localeCompare(b.registration));
 jets=S.aircraft.map(a=>a.registration);
 flights=jets.map(k=>S.flights[k]||[]);
 ({ticket,note,review,ops}=S.operations);
 ({budget,perLeg}=S.settings);
 if(accountChanged){filter=-1;search='';plane=0;cursor=null;compare=[]}
 if(plane>=jets.length)plane=0;
 if(compare.length!==2||compare.some(k=>!S.keys.includes(k)))compare=company?[...initial[1]]:S.keys.slice(0,2);
}
const engineAt=(key,vol)=>{
 const data=S.engines[key];if(!data)return null;
 const n=vol??data.n,r=data.pred[n-1],state=!n?3:r<=30?0:r<125?1:2;
 const share=state>=2?null:r/(r+n),purchase=data.price,basePrice=data.valuationPrice??purchase;
 const craft=S.aircraft.findIndex(a=>a.left===key||a.right===key);
 return {...data,key,craft,jet:jets[craft]||'Non affecté',side:craft<0?'—':S.aircraft[craft].left===key?'Gauche':'Droit',
 total:data.n,n,r,state,share,purchase,basePrice,price:share==null?null:share*basePrice};
};
const get=key=>engineAt(key,key===id?cursor:null);
const fleet=()=>S.keys.map(k=>engineAt(k));
const alerts=()=>fleet().filter(e=>e.state===0);
const valued=()=>fleet().filter(e=>e.price!==null).sort((a,b)=>b.price-a.price);
const amount=e=>e.price===null?'—':euro(e.price);
const percent=e=>e.share===null?'—':fmt(100*e.share,2)+' %';
const remaining=e=>e.state===3?'—':e.state===2?'Plafond':fmt(e.r,1);
const shapAt=(engine,n)=>Object.entries(engine.series?.[n]||{}).map(([s,v])=>({s:+s,v,name:AP.sensors[+s]||'Autre mesure'})).sort((a,b)=>Math.abs(b.v)-Math.abs(a.v));
// Each row below is one leg. Two legs in a rotation may fall on separate Paris dates.
const oneWay=i=>flights[i].flatMap(f=>[
 {day:f.day,num:f.num,from:'CDG',to:f.code,out:f.out,end:f.land},
 {day:f.day+Number(f.code==='ATL'),num:f.num+1,from:f.code,to:'CDG',out:f.back,end:f.end}
]);
const legs=i=>oneWay(i).length;
const itinerary=f=>f.from+' → '+f.to;
const totalLegs = ()=>flights.reduce((n,list)=>n+2*list.length,0);
const at = e => e.pred.slice(0,e.n).findLastIndex(v=>v>30)+2;
const keyLink = e => nav(e.ref,'moteur/'+e.key,'fan');
const headingMotor = e => e.model+' · N° '+e.sn;
const alertNote = e => 'Seuil de 30 vols franchi au vol '+at(e)+'.';
const sensorID=x=>'S'+String(x.s).padStart(2,'0');
const legState=(i,j)=>isScenario()&&!i?(j?'À réexaminer':departure()):fleet().some(e=>e.craft===i&&e.state===0)?'En attente':'Programmé';
const replayDate=()=>date(13)+' 2026';
const signal=e=>shapAt(e,e.n).filter(x=>x.s>0&&x.v<0).sort((a,b)=>a.v-b.v)[0];
const signalNote=e=>{
 const x=signal(e);
 return x?' '+sensorID(x)+' à vérifier · '+esc(x.name)+'.':' Aucun capteur négatif identifié.';
};
const locateS11=()=>btn('Situer S11 en 3D','out:recherche/compresseur','box','link','title="Zone générale du compresseur · illustration"');
const checked=()=>ops.step===4;
const departure=()=>ops.failed?'Départ en attente':checked()?'Départ en attente':ops.step?'Contrôle en cours':'Contrôle requis';
const inspectionStatus=()=>ops.inspection==='confirm'?'Anomalie confirmée':ops.inspection?'Vérification demandée':'Avis attendu';
const partStatus=()=>ops.part==='order'?'Commande préparée':ops.part==='repair'?'Réparation demandée':'Aucune demande';

const reduced=()=>matchMedia('(prefers-reduced-motion: reduce)').matches;
const liveMotor=k=>engineAt(k);
const saveOps=(patch={},changes={},log='')=>api('operations',{ticket,note,review,...patch,ops:{step:ops.step,part:ops.part,inspection:ops.inspection,...changes,log:log?[...ops.log,log]:ops.log}},'PUT');
function liveDialog(){
 const e=get(id);
 return ['Analyse Aero Predict · '+e.ref,card('<h2>'+(e.state===2?'Plafond':fmt(e.r,4))+(e.state===2?' atteint':' vols estimés')+'</h2><p>Moyenne des cinq réseaux au vol '+e.n+'</p>','dark')+
 entries(Object.fromEntries(e.members.map((v,j)=>['LSTM '+(j+1),v>=125?'Plafond atteint':fmt(v,4)+' vols'])))+
 '<p>Le serveur a recalculé cette estimation à partir des mesures enregistrées. Les résultats sont plafonnés à 125 vols à l’affichage.</p>'];
}
const priority=()=>!isScenario()?'':'<div class="ops-priority">'+flex(glyph('plane-takeoff',22)+'<div><b>SW 401 · Paris → Atlanta</b><p>14 déc. · 10 h 30 à Paris · '+(cursor!==null?'Dernier relevé disponible':departure())+'</p></div>')+nav(checked()?'Suivre le contrôle':'Contrôle avant vol','avant-vol','arrow-right','primary')+'</div>';
function atlanticMap(){
 if(routeSVG)return routeSVG;
 const projection=d3.geoAzimuthalEquidistant().rotate([40,-46]).scale(360).translate([267,132]).clipExtent([[0,0],[540,204]]);
 const path=d3.geoPath(projection).digits(1);
 const jfk=[-73.78,40.64],cdg=airports.CDG.slice(1),atl=airports.ATL.slice(1);
 const line=(a,b)=>'M'+projection(a)+' Q211,-26 '+projection(b);
 const pins=[[cdg,'CDG',0,-15],[atl,'ATL',0,27],[jfk,'Stock JFK',28,25]].map(([p,label,dx,dy])=>{
  const [x,y]=projection(p);
  return '<g transform="translate('+x+','+y+')"> ' + (p===jfk?'<rect x="-5" y="-5" width="10" height="10" fill="#86c5ff"/>':'<circle r="6"/>')+'<text x="'+dx+'" y="'+dy+'">'+label+'</text></g>';
 }).join('');
 routeSVG='<svg class="ops-map" role="img" aria-label="Paris CDG vers Atlanta ATL. New York JFK est le site du stock simulé." viewBox="0 0 540 204"><path fill="#86c5ff" fill-opacity=".19" stroke="#86c5ff" stroke-opacity=".4" d="'+path(AP.land)+'"/><path d="'+line(cdg,atl)+'" fill="none" stroke="#86c5ff" stroke-dasharray="6 5" stroke-width="2.4"/>'+pins+'</svg>';
 return routeSVG;
}
function preflight(){
 const left=liveMotor(master),right=liveMotor('4-55'),x=signal(left);
 const scenario=checked()&&left.state===0&&x?.s===11;
 const other=[left,right].filter(e=>checked()&&e.state===0&&(!scenario||e.key!==master));
 const extra=other.map(e=>callout('<b>Alerte · moteur '+e.side.toLowerCase()+' · '+fmt(e.r,1)+' vols</b><p>'+signalNote(e)+' Ce signal ne prouve pas une panne.</p>',nav('Diagnostic','diagnostic/'+e.key,'activity'))).join('');
 const title=heading('Contrôle avant vol','SW 401 · F-SKYA · Boeing 787-9',scenario?download('controle','Fiche de contrôle')+btn('Planning','plane:0','calendar-days'):btn('Planning','plane:0','calendar-days'));
 const routeCard='<div class="ops-route"><div><span>14 DÉCEMBRE 2026</span><h2>Paris → Atlanta</h2><p>CDG · 10 h 30 &nbsp; / &nbsp; ATL · 20 h 00</p><p>Vol direct · heures de Paris</p></div>'+atlanticMap()+'</div>';
 const motor=e=>card(spread('<b>Moteur '+e.side.toLowerCase()+'</b>',keyLink(e))+'<p>'+e.model+' · N° '+e.sn+' · Vol '+e.n+'</p>'+
 (checked()?'<strong>'+(e.state===2?'Signal plafonné':fmt(e.r,1)+' vols')+'</strong><p>'+(e.state===2?'125 vols ou plus · durée non chiffrée':'LSTM5 recalculé · seuil de 30 vols')+'</p>'+nav('Diagnostic SHAP','diagnostic/'+e.key,'activity','link'):ops.failed?'<strong>Recalcul indisponible</strong>':'<strong>Prêt à analyser</strong>'),'ops-motor');
 const progress=['','Calcul sur le serveur · cinq LSTM par moteur','Comparaison au seuil de 30 vols','Lecture des contributions SHAP'];
 const launch=ops.failed?spread('<div role="alert"><h2>Calcul indisponible · départ en attente</h2><p>Dernière alerte connue · moteur gauche, '+fmt(left.r,1)+' vols estimés. S11 reste à vérifier.</p></div>',btn('Réessayer','check','rotate-ccw','primary')):ops.step?'<div class="ops-progress" role="status"><b>'+progress[ops.step]+'</b><progress value="'+ops.step+'" max="4"></progress></div>':spread('<div><h2>Deux moteurs à contrôler</h2><p>Derniers relevés · seuil de 30 vols restants</p></div>',btn('Lancer le contrôle','check','activity','primary'));
 const inline=fromDemo&&!ops.inspection;
 const action=inline?'<div class="ops-summary"><strong>'+fmt(left.r,1)+' vols estimés</strong><p>Seuil de 30 vols</p></div>':ops.inspection==='confirm'?nav(ops.part?'Suivre la demande':'Voir le stock S11','pieces','package','primary'):btn(ops.inspection?'Reprendre l’inspection':'Simuler l’inspection','modal:inspect','wrench','primary');
 const result=scenario?'<section class="ops-alert" role="status" tabindex="-1">'+spread('<div><span class="ops-kicker">'+glyph('triangle-alert')+' ALERTE · MOTEUR GAUCHE</span><h2>Départ en attente</h2><p><b>'+sensorID(x)+(ops.inspection==='confirm'?'':' à vérifier')+'</b> · '+esc(x.name)+'</p><p>'+(ops.inspection?inspectionStatus()+' · '+partStatus():'Validation humaine obligatoire avant toute décision.')+'</p></div>',action)+(inline?'<div class="ops-choice">'+spread('<div><b>Avis du mécanicien</b><p>Inspection simulée</p></div>',flex(btn('Confirmer l’anomalie','mechanic:confirm','check','primary')+btn('Demander une vérification','mechanic:review','activity')))+'</div>' :'')+'</section>':card('<h2>Départ en attente</h2><p>Validation humaine requise. Aucune autorisation de vol.</p>');
 return title+routeCard+(checked()?result+extra:card(launch))+'<div class="columns">'+motor(left)+motor(right)+'</div>'+
 (scenario?card(spread('<div><h2>Pourquoi '+sensorID(x)+' ?</h2><p>Sa contribution à XGBoost est la plus négative parmi les capteurs ('+fmt(x.v,2)+' vols). Ce signal ne prouve pas une panne.</p></div>',locateS11()))+flex(nav('Dossier INT-103','maintenance','wrench')+nav('Historique','historique','history')+nav('Budget','budget','wallet')):'')+
 '<p>Simulation locale. Les données NASA C-MAPSS ne proviennent pas du GEnx-1B. Affectations et trajet fictifs. Aucune autorisation de vol.</p>';
}
async function startCheck(){
 if(ops.step||page!=='avant-vol'||busy)return;
 ops.failed=false;ops.step=1;render();
 const checking=ops;
 const timer=setInterval(()=>{if(active&&ops===checking&&ops.step<3&&page==='avant-vol'&&!modal){ops.step++;render()}},reduced()?120:500);
 try{
  const [state]=await Promise.all([api('preflight',{registration:'F-SKYA'}),new Promise(resolve=>setTimeout(resolve,reduced()?0:1550))]);
  if(!active||ops!==checking||state.user.id!==user?.id)return;
  hydrate(state);
 }catch{checking.step=0;checking.failed=true}
 finally{clearInterval(timer)}
 if(active&&page==='avant-vol'&&!modal){render();root.querySelector('.ops-alert')?.focus({preventScroll:true})}
}
function inspectDialog(){
 const x=shapAt(get(master),get(master).n).find(x=>x.s===11)||{s:11,name:AP.sensors[11],v:0};
 return ['Avis du mécanicien',badge('Inspection simulée')+
 '<h3>'+sensorID(x)+' · '+esc(x.name)+'</h3><p>Le modèle signale une mesure à vérifier. Seule une inspection humaine peut confirmer l’anomalie.</p>'+
 '<p>Choisissez le résultat fictif de l’inspection. Le départ reste en attente dans les deux cas.</p>'+
 btn('Confirmer l’anomalie','mechanic:confirm','check','primary')+btn('Demander une vérification','mechanic:review','activity')];
}
function parts(){
 const allowed=ops.inspection==='confirm',x=shapAt(get(master),get(master).n).find(x=>x.s===11)||{s:11,name:AP.sensors[11],v:0};
 const site=(code,city,label)=>'<div class="ops-depot"><strong>'+code+'</strong><p>'+city+'</p><b>'+label+'</b></div>';
 return heading('Stock et réparation','INT-103 · Moteur gauche · '+get(master).ref,nav('Retour au contrôle','avant-vol','arrow-left',''))+
 card(spread('<h2>Capteur '+sensorID(x)+' · '+esc(x.name)+'</h2>',badge('Stock fictif'))+
 '<div class="columns">'+site('CDG','Paris · départ','Indisponible')+site('JFK','New York · dépôt','Disponible')+site('ATL','Atlanta','Destination du vol')+'</div>','stack')+
 (!allowed?callout('<b>Avis du mécanicien requis</b><p>'+(checked()?inspectionStatus():'Le contrôle avant vol reste à lancer.')+'</p>',nav('Contrôle avant vol','avant-vol','arrow-right','primary')):
 ops.part?card(spread('<div><h2>'+partStatus()+' · S11</h2><p>'+(ops.part==='order'?'New York JFK → Paris CDG':'Atelier de Paris CDG')+' · Validation humaine en attente</p></div>',download('demande','Dossier de demande'))+entries({'Référence':'INT-103 / S11','Coût complémentaire':'Non chiffré','Vol SW 401':'Départ en attente'})+flex(nav('Historique','historique','history')+nav('Budget','budget','wallet')),'stack'):
 card('<h2>Anomalie confirmée dans la simulation</h2><p>Choisissez une seule option pour S11. Le départ reste en attente.</p>'+flex(btn('Demander une réparation','modal:repair','wrench')+btn('Préparer la commande','modal:order','package','primary')),'stack'))+
 '<p>S11 identifie un signal du jeu NASA, sans référence commerciale. Aucun envoi, achat ou transfert réel.</p>';
}
function partDialog(type){
 const order=type==='order';
 return [order?'Préparer la commande':'Demander une réparation',submit(type,
 entries({'Dossier':'INT-103 / S11','Site':order?'New York JFK → Paris CDG':'Atelier de Paris CDG','Montant':'Non chiffré','Vol SW 401':'Départ en attente'})+
 '<p>Cette demande reste dans la simulation. Aucune réservation ni transmission. Validation humaine obligatoire.</p>',order?'Créer le brouillon':'Enregistrer la demande')];
}
function journal(){
 return card('<h2>Journal de SW 401</h2>'+(ops.log.length?'<ol class="ops-log">'+ops.log.map(l=>'<li>'+esc(l)+'</li>').join('')+'</ol>':'<p>Aucune action enregistrée.</p>')+
 flex(nav('Contrôle avant vol','avant-vol','plane-takeoff')+nav('Suivi de S11','pieces','package')+download('inspection','Dossier INT-103')),'stack');
}
const download=(type,label)=>btn(label,'export:'+type,'download','ops-download');
function csvRows(type){
 const values=e=>[companies[company],e.ref,e.key,e.model,e.sn,e.jet,e.n0,e.total-e.n0,e.n,e.purchase,e.state===3?'':e.state===2?'Plafond atteint':fmt(e.r,4),statuses[e.state]];
 const motorFields=['Entreprise','Référence','Identifiant','Modèle','Série','Appareil','Historique initial','Vols simulés','Vols connus','Prix d’achat (€)','Vols restants LSTM5','État'];
 switch(type){
  case 'catalogue':{
   if(!results().length)throw Error('Aucun moteur à exporter. Effacez les filtres.');
   return [[...motorFields,'Signal à vérifier (SHAP XGBoost)','Contribution en vols'],...results().map(e=>{
    const x=e.state===0&&signal(e);return [...values(e),x?sensorID(x):'',x?fmt(x.v,6):''];
   })];
  }
  case 'finances':return [[...motorFields,'Base fictive (€)','Vie restante (%)','Valeur indicative (€)'],...fleet().map(e=>[...values(e),e.basePrice,e.share===null?'':fmt(100*e.share,4),e.price===null?'':fmt(e.price,2)])];
  case 'shap':{
   const e=get(id);
   return [['Identifiant','Référence','Vol observé','Variable','Libellé','Contribution SHAP XGBoost (vols)','Base XGBoost (vols)'],...shapAt(e,e.n).map(x=>[e.key,e.ref,e.n,x.s?sensorID(x):'Âge',x.name,fmt(x.v,6),fmt(e.base,6)])];
  }
  case 'planning':return [['Projection fictive','Vol','Date (Paris)','Origine','Destination','Départ (Paris)','Arrivée (Paris)','Statut','Hypothèse (€)'],...jets.flatMap((jet,i)=>oneWay(i).map((f,j)=>[jet,'SW '+f.num,'2026-12-'+f.day,f.from,f.to,f.out,f.end,legState(i,j),perLeg]))];
  case 'budget':return [['Simulation de décembre 2026','Poste','Quantité','Montant unitaire (€)','Montant (€)','Statut'],
   ['Entretien','Budget',1,budget,budget,'Hypothèse'],...S.interventions.map(t=>[t.id,t.title,1,t.cost,t.cost,interventionLabel[t.status]]),
   ...(isScenario()?[['INT-103','Inspection',1,provision(),provision(),stage()],['INT-103','S11','','','',partStatus()+' · non chiffré']]:[]),['Entretien','Solde après provision','','',budget-cost(),'Simulation'],
   ...jets.map((jet,i)=>[jet,'Vols prévus',legs(i),perLeg,legs(i)*perLeg,i||!isScenario()?'Projection':departure()]),
   ['Programme','Vols et inspection',totalLegs(),'',perLeg*totalLegs()+reserves(),'Projection']];
 }
}
function printable(type){
 const heading={controle:'Contrôle avant vol',inspection:'Dossier d’inspection',demande:partStatus()}[type];
 const rows=entries({'SW 401 · Paris CDG → Atlanta ATL':'14 décembre 2026 · 10 h 30 (Paris)','Appareil':'F-SKYA · Boeing 787-9','Statut du départ':departure()});
 const motors=[master,'4-55'].map(liveMotor).map(e=>'<article><b>'+e.side+' · '+esc(e.ref)+'</b><p>'+esc(e.model)+' · N° '+esc(e.sn)+'<br>NASA '+e.key+' · Vol '+e.n+'</p><strong>'+(e.state===2?'Signal plafonné':fmt(e.r,4)+' vols')+'</strong></article>').join('');
 const x=shapAt(get(master),get(master).n).find(x=>x.s===11)||{s:11,name:AP.sensors[11],v:0};
 const dossier=entries({'Créneau proposé à Paris':'14 décembre · 03 h 00 – 09 h 00','Validation du créneau':stage(),'Avis du mécanicien':inspectionStatus(),'Provision fictive':euro(provision()),'Capteur S11':partStatus(),'Site':ops.part==='order'?'New York JFK → Paris CDG':'Paris CDG','Montant additionnel':'Non chiffré'});
 return '<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Aero Predict · '+heading+'</title>'+
 '<style>@page{size:A4;margin:16mm}body{font:15px/1.45 system-ui;color:#050506;margin:5% auto;padding:0 20px;max-width:740px}header,.spread,section{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}header{font-weight:650;color:#0066cc}h1{font-size:35px;letter-spacing:-.04em;margin:28px 0 15px}h2{font-size:20px;margin-top:24px}.spread{padding:7px 0;border-bottom:1px solid #ddd}section{margin:18px 0}article{flex:1 1 190px;background:#f5f5f7;border-radius:16px;padding:18px}strong{font-size:25px}p,footer{color:#535356;overflow-wrap:anywhere;white-space:pre-wrap}footer{margin-top:24px;border-top:1px solid #050506;padding-top:12px;font-size:12px}button{padding:10px 18px;background:#0066cc;color:white;border:0;border-radius:99px;cursor:pointer}@media print{body{margin:0;padding:0;font-size:11pt}button{display:none}article,.spread,footer{break-inside:avoid}}</style>'+
 '<header><span>Aero Predict / SkyWay Airlines</span><span>SIMULATION · INT-103</span></header><h1>'+heading+'</h1>'+rows+
 '<section>'+motors+'</section><p>Dernières estimations LSTM5 · seuil de 30 vols · plafond de 125 vols.</p><h2>S11 · '+esc(x.name)+'</h2><p>Contribution SHAP à XGBoost de '+fmt(x.v,2)+' vols. Ce signal ne prouve pas une défaillance.</p>'+dossier+
 (type==='demande'?'<p>Stock fictif indisponible à Paris, disponible à New York JFK. Brouillon en attente de validation humaine.</p>':'')+
 (type==='inspection'?[note,review,...ops.log].filter(Boolean).map(l=>'<p>'+esc(l)+'</p>').join(''):'')+
 '<footer>Scénario fictif sur données NASA C-MAPSS. Aucun envoi, aucune réservation, aucune autorisation de vol. S11 désigne une mesure du jeu de données et ne constitue pas une référence de pièce.</footer><p><button onclick="window.print()">Imprimer ou enregistrer en PDF</button></p></html>';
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
  const html=['controle','inspection','demande'].includes(type);
  const quote=v=>'"'+(typeof v==='string'&&/^[=+@\-]/.test(v)&&!/^[-+]?[0-9,]+$/.test(v)?"'":"")+String(v).replace(/[\u00a0\u202f]/g,' ').replaceAll('"','""')+'"';
  const content=html?printable(type):'\ufeff'+(custom?custom.rows:csvRows(type)).map(row=>row.map(quote).join(';')).join('\r\n')+'\r\n';
  const name=custom?custom.name:'Aero-Predict-'+type+(type==='shap'?'-'+id+'-vol-'+get(id).n:html?'-SW401':'')+(html?'.html':'.csv');
  file={blob:new Blob([content],{type:html?'text/html;charset=utf-8':'text/csv;charset=utf-8'}),name};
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
 const links=[['flotte','Vue d’ensemble','layout-dashboard'],...(isScenario()?[['avant-vol','Avant le vol','plane-takeoff']]:[]),['moteurs','Moteurs','fan'],['avions','Avions','plane'],['vols','Vols','calendar-days'],['maintenance','Maintenance','wrench'],...(isScenario()?[['pieces','Pièces','package']]:[]),['finances','Finances','wallet'],['comparateur','Comparateur','columns-2']];
 const anchor=['moteur','diagnostic','ajouter'].includes(page)?'moteurs':page==='budget'?'finances':page==='historique'?'maintenance':page;
 const item=([target,text,ic])=>nav(text+(target==='alertes'&&alerts().length?'<span class="count">'+alerts().length+'</span>':''),target,ic,target===anchor?'on':'');
 return '<aside class="rail">'+btn('Aero Predict','out:mission','fan','brand')+btn('<span>'+companies[company]+'<small>'+esc(user.name)+'</small></span>'+glyph('chevrons-up-down'),'modal:client','building-2','identity')+
 links.map(item).join('')+item(['alertes','Alertes','bell'])+item(['reglages','Mon compte','user-round'])+
 '<div style="flex:1"></div><hr>'+btn('Guide de démo','out:guide','book-open')+btn('Déconnexion','logout','log-out')+'</aside>';
}
const pages={avions:'Avions','avant-vol':'Avant le vol',pieces:'Pièces',flotte:'Vue d’ensemble',moteurs:'Catalogue',moteur:'Fiche moteur',vols:'Vols',finances:'Finances',maintenance:'Maintenance',alertes:'Alertes',diagnostic:'Diagnostic',reglages:'Paramètres',comparateur:'Comparateur',ajouter:'Ajouter un moteur',budget:'Budget',historique:'Historique'};
function top(){
 const crumbs=(['moteur','diagnostic','ajouter'].includes(page)?nav('Moteurs','moteurs')+glyph('chevron-right'):'')+(page==='diagnostic'?nav(get(id).ref,'moteur/'+id)+glyph('chevron-right'):'');
 return '<div class="topline spread">'+flex(btn('','menu','menu','sq menubtn','aria-label="Ouvrir le menu"')+'<span class="crumb">'+companies[company]+glyph('chevron-right')+crumbs+'</span><b>'+(page==='moteur'?get(id).ref:page==='finances'&&company?'Valorisation':pages[page])+'</b>')+flex(badge(cursor!=null?'Relecture':user.kind==='private'?'Espace privé':'Démonstration','info','monitor')+btn('','modal:info','info','link','aria-label="Informations sur la simulation"'))+'</div>';
}
function toolbar(e){
 const replay=cursor!==null;
 const pairLabel=e.craft<0?'Moteur seul':e.jet+' · les deux moteurs avancent ensemble';
 const actions=replay?btn(replaying?'Pause':'Continuer','replay',replaying?'pause':'play')+btn('Dernier vol','latest','skip-forward','primary'):
 btn(playing?'Pause':'Lecture continue','play',playing?'pause':'play','primary')+btn('+1 vol','step:1')+btn('+1 jour','step:2','','','title="Simuler deux vols"')+
 (e.total>1?btn('Relire','replay','history','','title="Relire les vingt derniers vols enregistrés"'):'')+btn('Réinitialiser','modal:reset','rotate-ccw','','title="Retirer les vols simulés" '+(e.total<=e.n0&&!fleet().some(m=>e.craft>=0&&m.craft===e.craft&&m.total>m.n0)?'disabled':''));
 return '<div class="strip spread">'+flex(actions)+'<div><b>'+(replay?'Relecture · vol '+e.n+' · '+e.total+' relevés':'Simulation · '+e.ref)+'</b><p>'+(replay?'Lecture seule des mesures enregistrées':pairLabel+' · 2 vols par jour')+'</p></div></div>';
}
const addButton=()=>nav('Ajouter un moteur','ajouter','plus','primary');
const emptyFleet=()=>card('<h2>Votre premier moteur</h2><p>Achetez un moteur neuf, reprenez un moteur en service ou importez les mesures de plusieurs moteurs. Chaque fiche conserve ses vols et ses estimations.</p>'+flex(addButton()+btn('Voir un exemple','modal:client','play')),'stack');
function dashboard(){
 const list=fleet(),e=get(id),av=alerts(),v=valued();
 const title=heading('Vue d’ensemble',companies[company]+' · '+jets.length+' avions et '+list.length+' moteurs suivis',addButton());

 if(!list.length)return title+emptyFleet()+card('<h2>Associer deux moteurs à un avion</h2><p>Une fois deux moteurs du même modèle ajoutés, choisissez leur position gauche ou droite pour simuler leurs vols ensemble.</p>'+nav('Voir les avions','avions','plane','link'),'stack');
 const stats=card(stat('Moteurs suivis',list.length,jets.length+' avions')+stat('Vols programmés',totalLegs(),'Planning de décembre')+stat('Alertes actives',av.length,av.map(x=>x.ref).slice(0,3).join(' · ')||'Aucune alerte')+stat('Valeur indicative',euro(v.reduce((a,x)=>a+x.price,0)),v.length+' moteurs chiffrés'),'stats');
 const overview=spread('<h2>État de la flotte</h2>',nav('Tous les moteurs','moteurs','arrow-right'))+engineTable(list);
 if(!isScenario())return title+stats+(jets.length?'':callout('<b>Simuler des vols en paire</b><p>Affectez deux moteurs compatibles à un avion.</p>',nav('Gérer les avions','avions','plane','')))+overview;
 return title+priority()+
 card('<div class="world"><canvas tabindex="0" aria-label="Globe des vols simulés. Utilisez les flèches pour pivoter et les touches plus et moins pour zoomer."></canvas><div class="overlay"><span class="eyebrow"><i></i> Trajets passés · simulation</span><h2>'+headingMotor(e)+'</h2><p>'+e.jet+' · '+aircraft(e.craft)+' · '+e.side.toLowerCase()+'</p><div class="big">'+remaining(e)+'</div><p>vols restants estimés</p>'+status(e)+nav('Ouvrir la fiche','moteur/'+master,'arrow-up-right','maplink')+'</div><div class="tools">'+square('plus','zoom:1','Zoom avant')+square('minus','zoom:-1','Zoom arrière')+square('locate-fixed','center','Recentrer la carte')+'</div><span class="credit">Natural Earth · '+replayDate()+'</span></div>'+toolbar(e),'flush')+
 statusStrip(e)+stats+overview;
}
function statusStrip(e){
 if(e.state===1&&e.craft>=0&&e.r-legs(e.craft)<=30)return callout('<b>À surveiller · '+headingMotor(e)+' · '+remaining(e)+' vols restants estimés</b><p>Le programme de '+legs(e.craft)+' vols pourrait mener au seuil de 30 vols. La prochaine mesure précisera l’estimation.</p>',nav('Voir la courbe','moteur/'+e.key,'activity',''),'watch');
 return e.state===0?callout('<b>'+headingMotor(e)+' · '+remaining(e)+' vols restants estimés'+(e.craft>=0?' pour '+legs(e.craft)+' programmés':'')+'</b><p>'+alertNote(e)+signalNote(e)+'</p>',isScenario()&&e.craft===0?nav('Avant le vol','avant-vol','plane-takeoff',''):nav('Diagnostic','diagnostic/'+e.key,'activity',''),'warn'):callout('<b>'+headingMotor(e)+' · '+(e.state===2?'Moteur sain':remaining(e)+' vols restants estimés')+'</b><p>Une alerte s’ouvre à 30 vols restants ou moins.</p>',nav('Voir le moteur','moteur/'+e.key,'arrow-right'));
}
function globe(){
 const c=root.querySelector('canvas'),ctx=c.getContext('2d'),base=document.createElement('canvas'),g=base.getContext('2d');
 const sphere={type:'Sphere'},grid=d3.geoGraticule().step([10,10])(),projection=d3.geoOrthographic().precision(.35),path=d3.geoPath(projection,g);
 const offset=Math.abs(get(master).n0-get(master).n),day=Math.floor(offset/2),back=offset%2===0;
 const routes=[['LIS','AGP','OPO'],['ARN','OSL','HEL'],['ATH','BUD','WAW']].map((xs,i)=>xs[(day*(i+1)+Math.floor(day/3))%3]);
 const flightsNow=routes.map(code=>d3.geoInterpolate(airports.CDG.slice(1),airports[code].slice(1)));
 const visible=pt=>d3.geoDistance(pt,[geo.lng,geo.lat-53])<1.564;
 const shown=new Path2D('M0,-12 Q2,-11 2,-8 L2,-3 11,3 11,5 2,2 1.5,8 5,11 5,12 0,10 -5,12 -5,11 -1.5,8 -2,2 -11,5 -11,3 -2,-3 -2,-8 Q-2,-11 0,-12Z');
 let W,H,R,center,raf,drag=false,ratio,markers=[],progress=hasMotion&&!matchMedia('(prefers-reduced-motion: reduce)').matches?0:.62;
 const start=performance.now();
 function paint(){
  W=c.clientWidth;H=c.clientHeight;if(!W||!H)return;
  ratio=Math.min(2,devicePixelRatio);base.width=c.width=Math.round(W*ratio);base.height=c.height=Math.round(H*ratio);
  ctx.setTransform(ratio,0,0,ratio,0,0);g.setTransform(ratio,0,0,ratio,0,0);
  R=Math.min(H*2.35,W*(W<640?1.18:.86))*geo.zoom;
  center=[W*(W<640?.47:.65),H*(W<640?.49:.51)+.8*R];
  projection.scale(R).translate(center).rotate([-geo.lng,53-geo.lat]);
  function shape(obj,fill,stroke,width=1){g.beginPath();path(obj);if(fill){g.fillStyle=fill;g.fill()}if(stroke){g.lineWidth=width;g.strokeStyle=stroke;g.stroke()}}
  for(let i=1;i<170;i++){g.fillStyle='rgba(134,197,255,'+(.08+(i%7)*.055)+')';g.fillRect(W*((i*107.32)%113)/113,H*((i*43.497)%97)/97,i%4===0?1.4:.8,.9)}
  const ocean=g.createRadialGradient(...center,0,...center,R);
  for(const [x,color] of [[0,'#050506'],[.47,'#050506'],[.84,'#050506'],[.969,'#86c5ff14'],[.997,'#86c5ff55'],[1,'#86c5ff']])ocean.addColorStop(x,color);
  g.shadowColor='#86c5ff';g.shadowBlur=ratio*22;shape(sphere,ocean,'#86c5ff',1.8);g.shadowBlur=0;
  shape(grid,null,'rgba(134,197,255,.19)',.65);
  const fill=g.createLinearGradient(0,0,W,H);fill.addColorStop(0,'#86c5ff33');fill.addColorStop(.64,'#86c5ff55');fill.addColorStop(1,'#86c5ff33');
  shape(AP.land,fill,'rgba(134,197,255,.52)',.72);
  for(const f of flightsNow){g.setLineDash([3,5]);shape({type:'LineString',coordinates:Array.from({length:51},(_,j)=>f(j/50))},null,'#86c5ff',1.4);g.setLineDash([])}
  for(const code of ['CDG',...routes]){
   const pt=airports[code].slice(1);if(!visible(pt))continue;
   const [x,y]=projection(pt),main=code==='CDG';
   g.beginPath();g.arc(x,y,main?8:6,0,Math.PI*2);g.fillStyle='#86c5ff66';g.fill();
   g.beginPath();g.arc(x,y,main?4:3,0,Math.PI*2);g.fillStyle='#fff';g.fill();
   g.font='600 12px Inter, sans-serif';g.textAlign=x<center[0]?'right':'left';g.shadowBlur=5;g.shadowColor='#050506';g.fillText(W<640?code:airports[code][0],x+(x<center[0]?-12:12),y+(main?-6:4));g.shadowBlur=0;
  }
  draw()
 }
 function draw(){
  ctx.clearRect(0,0,W,H);ctx.drawImage(base,0,0,W,H);markers=[];
  flightsNow.forEach((f,i)=>{
   const p=(back?1-progress:progress),pt=f(p);
   if(!visible(pt))return;
   const [x,y]=projection(pt),[nx,ny]=projection(f(p+(back?-.005:.005)));
   const color=i===0?'#86c5ff':'#fff';
   ctx.save();ctx.translate(x,y);ctx.rotate(Math.atan2(ny-y,nx-x)+Math.PI/2);ctx.shadowBlur=7;ctx.shadowColor='#050506';ctx.fillStyle=color;ctx.fill(shown);ctx.restore();
   markers.push([x,y,i]);if(W<640||geo.zoom<.7)return;ctx.font='600 11px Inter,sans-serif';ctx.fillStyle='rgba(5,5,6,.92)';
   const lx=x+(i===0?-69:14),ly=y+(i===2?10:-28);
   ctx.beginPath();ctx.roundRect(lx,ly,58,21,5);ctx.fill();ctx.fillStyle=color;ctx.fillText(jets[i],lx+7,ly+14)
  });
 }
 function animate(now){
  if(!active||!c.isConnected)return;
  progress=.04+.58*Math.min(1,(now-start)/930);
  draw();if(progress<.6199)raf=requestAnimationFrame(animate)
 }
 function shift(dx,dy){geo.lng=(geo.lng-dx*66/R+540)%360-180;geo.lat=Math.max(-36,Math.min(142,geo.lat+dy*66/R));paint()}
 function zoom(factor){geo.zoom=Math.max(.22,Math.min(4,geo.zoom*factor));paint()}
 c.onpointerdown=x=>{c.setPointerCapture(x.pointerId);drag={x:x.clientX,y:x.clientY,moved:false}};
 c.onpointermove=x=>{if(!drag)return;const dx=x.clientX-drag.x,dy=x.clientY-drag.y;drag.x=x.clientX;drag.y=x.clientY;drag.moved=drag.moved||Math.abs(dx)+Math.abs(dy)>3;shift(dx,dy)};
 c.onpointerup=x=>{if(drag&&!drag.moved){const hit=markers.find(([a,b])=>Math.hypot(a-x.offsetX,b-x.offsetY)<20);if(hit){plane=hit[2];route('vols')}}drag=false};
 c.onpointercancel=()=>{drag=false};
 c.onwheel=x=>{x.preventDefault();zoom(x.deltaY>0?.9:1.1)};
 c.onkeydown=x=>{const moves={ArrowLeft:[-32,0],ArrowRight:[32,0],ArrowUp:[0,-32],ArrowDown:[0,32]};if(moves[x.key]){x.preventDefault();shift(...moves[x.key])}else if(['+','=','-'].includes(x.key))zoom(x.key==='-'?.8:1.25)};
 const ro=new ResizeObserver(paint);ro.observe(c);paint();if(progress===0)raf=requestAnimationFrame(animate);
 dispose=()=>{ro.disconnect();cancelAnimationFrame(raf)};
}
function engineTable(list){
 if(!list.length)return card('<div class="blank">Aucun moteur ne correspond à la recherche.<br>'+btn('Effacer les filtres','clear','','link')+'</div>');
 const item=e=>btn(spread('<span class="name">'+glyph('fan')+e.model+'</span>',status(e))+
 '<span class="ref">'+e.maker+' · N° '+e.sn+'<br>Réf. interne '+e.ref+' · '+e.jet+(e.craft<0?'':' · '+e.side)+'</span>'+
 '<span class="pairline"><span>Vols effectués<b>'+e.n+'</b></span><span>Restants estimés<b>'+remaining(e)+'</b></span></span>'+
 '<span class="pairline"><span>Prix d’achat<b>'+euro(e.purchase)+'</b></span><span>Valeur estimée<b>'+amount(e)+'</b></span></span>'+
 '<span class="spread more">Ouvrir la fiche '+glyph('arrow-up-right')+'</span>','to:moteur/'+e.key,'','engine-tile');
 return '<div class="fleetgrid">'+list.sort((a,b)=>company?0:a.state-b.state||a.r-b.r).map(item).join('')+'</div>';
}
function matches(e,q){return [e.ref,e.sn,e.maker,e.model,e.jet,'dataset '+e.ds,String(e.id),pad(e.id),e.key].some(x=>String(x).toLowerCase().includes(q.toLowerCase().trim()))}
const results=()=>fleet().filter(e=>(importFilter==null||e.import_id===S.imports[importFilter]?.id)&&(filter<0||filter===e.state)&&matches(e,search));
const engineResults=()=>engineTable(results());
const searchBox=(value,what,label)=>'<label class="search">'+glyph('search')+'<input autocomplete="off" type="search" data-find="'+what+'" value="'+esc(value)+'" placeholder="'+label+'" aria-label="'+label+'"></label>';
const refHelp='La référence interne est le code unique que votre entreprise donne au moteur. Le numéro de série est celui du fabricant.';
function archive(){
 if(!S.imports.length)return '';
 return card('<h2>Fichiers importés</h2>'+S.imports.map((f,i)=>spread('<div class="archive"><b>'+esc(f.filename)+'</b><p>'+f.count+' moteurs · '+esc(f.created_at.slice(0,10))+'</p></div>',flex(btn('Retrouver les moteurs','findimport:'+i,'folder-open','link')+btn('CSV original','original:'+i,'download','ops-download')))).join(''),'stack');
}
let importFilter=null;
function catalogue(){
 const list=fleet();
 const banner=company&&get('1-82').price!=null&&get('2-232').price!=null?card(spread('<div><p>Écart de valeur entre '+get('1-82').ref+' et '+get('2-232').ref+'</p><h1>'+euro(Math.abs(get('1-82').price-get('2-232').price))+'</h1></div>',nav('Comparer les moteurs','comparateur','columns-2','')),'dark'):'';
 return heading(company?'Catalogue AeroLease':'Mes moteurs',list.length+' moteurs · '+jets.length+' avions',(list.length?download('catalogue','Catalogue CSV'):'')+addButton())+banner+
 (list.length?spread(searchBox(search,'fleet','Modèle, référence ou série'),'<div class="tabs">'+['Tous','Alerte','Sous suivi','Sains','Neufs'].map((s,i)=>btn(s+' '+list.filter(e=>i===0||e.state===i-1).length,'filter:'+(i-1),'',filter===i-1?'selected':'')).join('')+'</div>')+
 (importFilter!=null?callout('Fichier · '+esc(S.imports[importFilter].filename),btn('Tout afficher','clear','x','link')):'')+
 '<div id="ae-results">'+engineResults()+'</div><p>'+refHelp+'</p>'+spread(btn('Comprendre les statuts','modal:rules','info','link'),nav('Finances de la flotte','finances','arrow-right')):emptyFleet())+archive();
}
const choice=(value,label,hint,ic)=>btn('<strong>'+label+'</strong><small>'+hint+'</small>','mode:'+value,ic,'','aria-pressed="'+(value===addMode)+'"');
const optionalField=(label,name,placeholder)=>'<label>'+label+'<input autocomplete="off" name="'+name+'" placeholder="'+placeholder+'" minlength="2" maxlength="32" pattern="[a-zA-Z0-9\\-]{2,32}"></label>';
function productGrid(){
 return '<div class="stack">'+spread('<h2>Catalogue neuf</h2>',searchBox('','stock','Constructeur, modèle ou avion'))+
 '<div class="product-list">'+stock.map((p,i)=>'<label class="product"><input type="radio" name="model" value="'+p.model+'" '+(i===0?'checked':'')+' required><b>'+p.model+'</b><small>'+p.maker+'</small><small>'+p.aircraft+'</small><strong>'+euro(p.price)+'</strong></label>').join('')+'</div>'+
 '<div id="no-product" role="status" hidden>Aucun modèle trouvé. '+btn('Effacer la recherche','clearstock','x','link')+'</div></div>';
}
function filterProducts(value){
 const normalized=s=>s.toLowerCase().replace(/[^a-z0-9]/g,'');
 const choices=Array.from(root.querySelectorAll('.product'));
 choices.forEach(item=>{item.hidden=!normalized(item.textContent).includes(normalized(value))});
 const found=choices.filter(x=>!x.hidden);
 root.querySelector('#no-product').hidden=found.length>0;
 root.querySelector('[data-form="purchase"] button[type=submit]').disabled=!found.length;
 if(found.length&&!found.some(x=>x.querySelector('input').checked))found[0].querySelector('input').checked=true;
}
const modelSelector=()=>'<label>Modèle<select name="model">'+stock.map(p=>'<option>'+p.model+'</option>').join('')+'</select></label>';
const grid=s=>'<div class="formgrid">'+s+'</div>';
const refField=e=>field('Réf. interne','ref',e?.ref||'','placeholder="Ex. FL-102" minlength="2" maxlength="32"');
const priceField=price=>field('Prix d’achat (€)','price',price,'type="number" min="0.01" step="0.01" max="1000000000"');
function conditions(ds,selected){
 const options=profiles.filter(x=>x.ds===ds);
 const p=selected||options[0],locked=options.length===1;
 return '<label>Régime de vol<select name="profile">'+(!locked?'<option value="custom" '+(p.id==='custom'?'selected':'')+'>Personnalisé</option>':'')+options.map(x=>'<option value="'+esc(x.id)+'" '+(x.id===p.id?'selected':'')+'>'+esc(x.label)+'</option>').join('')+'</select></label>'+
 grid([['altitude','Altitude (pieds)',0,42000,1],['mach','Vitesse (Mach)',0,.84,.001],['power','Position de la manette (TRA)',60,100,.01]].map(([k,label,min,max,step])=>field(label,k,p[k],'type="number" min="'+min+'" max="'+max+'" step="'+step+'" '+(locked?'readonly':''))).join(''))+
 '<p>'+(locked?'Conditions fixes pour ce jeu de données. Les jeux 2 et 4 permettent de les modifier.':'Ajustez les conditions de vol. TRA correspond à la position de la manette de poussée. La simulation utilise le profil NASA le plus proche.')+'</p>';
}
function productInfo(p){return spread('<div><h2>'+p.maker+' · '+p.model+'</h2><p>Compatible avec '+p.aircraft+'</p></div>','<div><p>Prix catalogue</p><h2>'+euro(p.price)+'</h2></div>')}
function addEngine(){
 const p=stock[0],back=nav('Mes moteurs','moteurs','arrow-left');
 const steps='<div class="choices">'+choice('purchase','Moteur neuf','Choisir un modèle à zéro vol.','shopping-bag')+choice('manual','Moteur en service','Définir son historique et ses conditions.','sliders-horizontal')+choice('csv','Importer un CSV','Charger les mesures de plusieurs moteurs.','file-up')+'</div>';
 const title=heading('Ajouter un moteur','Choisissez comment commencer.',back)+steps;
 const cancel=nav('Annuler','moteurs','','');
 if(addMode==='csv')return title+card(submit('csv',spread('<h2>Mesures par vol</h2>',btn('Télécharger l’exemple','example','download','ops-download'))+
 '<p>Une ligne par vol et par moteur. Le fichier contient la référence, le modèle, la série, le prix d’achat, le numéro de vol, les conditions et les 21 capteurs. Conservez les en-têtes de l’exemple.</p><label>Fichier CSV · 10 Mo maximum<input type="file" name="file" accept=".csv,text/csv" required></label><p>Les moteurs sont analysés ensemble. Vous pourrez récupérer le fichier original depuis votre compte.</p>','Importer et analyser',cancel))+archive();
 const manual=addMode==='manual';
 const identity=manual?grid(refField()+field('N° de série','sn','','placeholder="Ex. 744210" maxlength="32"')+priceField(p.price)+field('Vols effectués','n',100,'min="1" max="1000" type="number"')):
 grid(optionalField('Réf. interne','ref','Attribuée automatiquement')+optionalField('N° de série','sn','Attribué automatiquement'));
 const details=manual?'<div class="line"></div><h2>Historique simulé</h2><label>Jeu de données<select name="ds">'+datasets.map((d,i)=>i?'<option value="'+i+'" '+(p.ds===i?'selected':'')+'>Jeu '+i+' · '+d+'</option>':'').join('')+'</select></label><div class="stack" id="conditions">'+conditions(p.ds)+'</div>':callout('<b>0 vol · non affecté</b><p>La première simulation produira une estimation. L’achat est fictif et ne déclenche aucun paiement.</p>');
 return title+card(submit(addMode,(manual?modelSelector()+'<div class="panel" id="product">'+productInfo(p)+'</div>':productGrid())+identity+'<p>'+refHelp+' Utilisez de 2 à 32 lettres, chiffres ou tirets.</p>'+details,manual?'Créer et analyser':'Acheter ce moteur',cancel));
}
const curve = (e,short=false)=>'<div class="chart" data-key="'+e.key+'" data-short="'+Number(short)+'"></div>';
function graph(node){
 const e=engineAt(node.dataset.key),latest=+node.dataset.short;
 if(!e.n){node.innerHTML='<div class="blank">Simulez le premier vol pour afficher la courbe.</div>';return ()=>{}}
 function draw(){
  const w=node.clientWidth,h=235;if(!w)return;
  const from=latest?Math.max(1,e.total-20):1;
  const lineData=e.pred.map((v,i)=>[i+1,v]).slice(from-1,e.n);
  const x=d3.scaleLinear().domain([from,e.total]).range([34,w-21]),max=Math.max(40,Math.ceil(Math.max(...e.pred.slice(from-1,e.n))/10)*10);
  const y=d3.scaleLinear().domain([0,max]).range([h-28,15]),line=d3.line().x(d=>x(d[0])).y(d=>y(d[1]));
  const area=d3.area().x(d=>x(d[0])).y0(y(0)).y1(d=>y(d[1]));
  const pathEnd=lineData.at(-1),cx=x(pathEnd[0]),cy=y(pathEnd[1]);
  const labels=[...new Set([0,1,2,3,4].map(i=>Math.round(from+(e.total-from)*i/4)))];
  node.innerHTML='<svg role="img" aria-label="Estimation des vols restants pour '+e.ref+', du vol '+from+' au vol '+e.n+'"><defs><linearGradient id="ae-fill-'+e.key+'" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#0066cc" stop-opacity=".24"/><stop offset="1" stop-color="#0066cc" stop-opacity=".015"/></linearGradient></defs>'+
   [0,max/2,max].filter(v=>v!==30).map(v=>'<path stroke="#dedee2" d="M34 '+y(v)+' H'+(w-20)+'"/><text x="25" y="'+(y(v)+4)+'" text-anchor="end">'+v+'</text>').join('')+
   labels.map(v=>'<text x="'+x(v)+'" y="'+(h-5)+'" text-anchor="middle">'+v+'</text>').join('')+
   '<path d="'+area(lineData)+'" fill="url(#ae-fill-'+e.key+')"/><path d="M34 '+y(30)+' H'+(w-20)+'" stroke="#050506" stroke-dasharray="4 4"/><text class="risk" x="25" y="'+(y(30)+4)+'" text-anchor="end">30</text>'+
   '<path d="'+line(lineData)+'" fill="none" stroke="#0066cc" stroke-width="2.5" stroke-linejoin="round"/><circle cx="'+cx+'" cy="'+cy+'" r="5" stroke="white" stroke-width="2" fill="'+(e.state===0?'#050506':'#0066cc')+'"/><path class="cursor" stroke="#656569" stroke-dasharray="3 3"/></svg><div class="tip" hidden></div>';
  const tip=node.querySelector('.tip'),cursor=node.querySelector('.cursor');
  node.onpointermove=ev=>{
   const n=Math.max(from,Math.min(e.n,Math.round(x.invert(ev.clientX-node.getBoundingClientRect().left))));
   tip.hidden=false;tip.textContent='Vol '+n+' · '+(e.pred[n-1]>=125?'Plafond atteint':fmt(e.pred[n-1],1)+' vols restants');
   tip.style.left=Math.max(0,Math.min(w-tip.offsetWidth,x(n)-tip.offsetWidth/2))+'px';cursor.setAttribute('d','M'+x(n)+' 15 V'+y(0));
  };
  if(e.key===id&&cursor!==null&&cursor>=from)node.querySelector('svg').insertAdjacentHTML('beforeend','<circle r="6" fill="#101015" stroke="white" stroke-width="2" cx="'+x(cursor)+'" cy="'+y(e.pred[cursor-1])+'"/>');
  node.onclick=ev=>{if(page==='moteur'||page==='diagnostic')selectVol(Math.max(from,Math.min(e.n,Math.round(x.invert(ev.clientX-node.getBoundingClientRect().left)))))};
  node.onpointerleave=()=>{tip.hidden=true;cursor.removeAttribute('d')};
 }
 const ro=new ResizeObserver(draw);ro.observe(node);draw();return ()=>ro.disconnect();
}
function selectVol(n){
 pause();cursor=n===S.engines[id].n?null:n;render();
}
function chartCard(e){
 return card(spread('<div><span class="heading-mini">Aero Predict · Courbe</span><h2>Vols restants estimés</h2></div>','<div class="tabs">'+btn('Historique','chart:0','',recent?'':'selected')+btn('Derniers vols','chart:1','',recent?'selected':'')+'</div>')+curve(e,recent)+
 (e.n?'<div class="history"><span>Vol '+e.n+(e.n>e.n0?' · simulé':' · historique')+'</span><input aria-label="Relire le vol" type="range" min="1" max="'+e.total+'" value="'+e.n+'" data-history><span>Seuil · 30 vols</span></div>':''),'stack');
}
const priceFor=(e,r)=>e.basePrice*r/(e.n+r);
function dispersion(e){
 if(!e.n)return callout('La valorisation sera disponible après la première estimation interprétable.');
 if(e.share===null)return callout('<b>Valeur non chiffrée</b><p>Le modèle atteint son plafond de 125 vols. La valeur de marché reste inconnue.</p>',btn('Règles','modal:rules','info','link'));
 const members=e.members||[];
 if(!members.length||e.n!==e.total)return callout('Valeur indicative · '+amount(e)+'<p>La dispersion est disponible au dernier relevé.</p>');
 const low=priceFor(e,Math.min(...members)),high=priceFor(e,Math.max(...members));
 return card('<h2>Fourchette de valeur</h2>'+spread('<div><p>Basse</p><b>'+euro(low)+'</b></div>','<div style="text-align:right"><p>Haute</p><b>'+euro(high)+'</b></div>')+'<div class="bar" style="overflow:visible"><i style="position:absolute;background:var(--blue);height:22px;width:5px;top:-6px;left:'+100*(e.price-low)/Math.max(1,high-low)+'%"></i></div><div style="text-align:center"><strong class="price blue">'+amount(e)+'</strong><p>Estimation Aero Predict</p></div><p>Les bornes indiquent la dispersion des cinq prédictions LSTM. La valeur centrale repose sur leur moyenne, avec un prix de référence de '+euro(e.basePrice)+'.</p>','stack');
}
function engineHero(e){
 const tool=(cmd,ic,title)=>'<button type="button" class="sq" data-engine-action="'+cmd+'" title="'+title+'" aria-label="'+title+'">'+glyph(ic)+'</button>';
 return '<div class="card hero" data-engine-stage><div class="rig" data-engine3d="fiche" data-model="'+e.model+'" data-serial="'+e.sn+'" aria-label="Illustration 3D du moteur '+e.model+'"></div>'+
 '<div class="hint">'+glyph('rotate-3d')+'3D · Glisser pour pivoter</div>'+
 '<div class="readout"><span class="eyebrow">'+e.model+' · '+e.jet+(e.craft<0?'':' · '+e.side)+'</span><strong class="'+(e.state>=2?'word':'')+'">'+(!e.n?'Neuf':remaining(e))+'</strong><p>'+(!e.n?'0 vol effectué':e.state===2?'Plafond de 125 vols atteint':'vols restants estimés')+'</p></div>'+
 '<div class="tools">'+tool('spin','fan','Animer ou arrêter la soufflante')+tool('in','plus','Agrandir')+tool('out','minus','Réduire')+tool('reset','rotate-ccw','Recadrer')+'</div></div>';
}
const origin={seed:'Historique de démonstration',manual:'Historique simulé à la création',purchase:'Achat neuf',csv:'Relevés importés'};
function engineDetail(){
 const e=get(id),a=S.aircraft[e.craft],other=a&&engineAt(a.left===id?a.right:a.left),x=signal(e);
 const imp=S.imports.findIndex(f=>f.id===e.import_id);
 const details=heading(headingMotor(e)+' '+status(e),e.maker+' · Réf. interne '+e.ref+' · '+(cursor!==null?'Relecture du vol '+e.n:e.n?'Vol '+e.n+' · dernier relevé reçu':'En attente du premier vol'),
 (e.n&&!cursor?btn('Recalculer','predict','refresh-cw'):'')+btn('Modifier la fiche','modal:edit','pencil')+(e.n?nav('Diagnostic SHAP','diagnostic/'+id,'activity','primary'):''));
 return details+'<div class="motorhero">'+engineHero(e)+chartCard(e)+'</div>'+card(toolbar(e),'flush')+
 card(stat('Historique initial',e.n0,origin[e.source])+stat('Vols simulés',e.total-e.n0,'Depuis l’ajout')+stat('Prix d’achat',euro(e.purchase),'Montant enregistré')+stat('Valeur estimée',amount(e),e.share==null?'Non chiffrée':percent(e)+' de la base'),'stats')+
 (a?callout('<b>'+a.type+' · '+a.registration+'</b><p>Autre moteur · '+other.side.toLowerCase()+' · '+other.model+' · '+other.n+' vols</p>',flex(keyLink(other)+btn('Planning','plane:'+e.craft,'calendar-days'))):callout('<b>Non affecté</b><p>Associez deux moteurs '+e.model+' à un '+product(e.model).aircraft+'.</p>',nav('Gérer les avions','avions','plane','')))+
 (e.n?card(spread('<div><h2>Diagnostic du vol '+e.n+'</h2><p>'+(x?sensorID(x)+' · '+esc(x.name)+' · '+fmt(x.v,2)+' vols dans l’estimation XGBoost.':'Aucune contribution négative disponible.')+'</p></div>',nav('Voir les contributions','diagnostic/'+id,'activity','link'))):'')+
 (e.craft===0?priority():'')+
 pair(card('<h2>Fiche technique</h2>'+entries({'Réf. interne':e.ref,'Moteur':e.maker+' · '+e.model,'N° de série':e.sn,'Jeu de données':e.ds,'Conditions':fmt(e.profile.altitude)+' pieds · Mach '+fmt(e.profile.mach,2)+' · TRA '+fmt(e.profile.power,1)})+
 '<p>'+refHelp+' Les modèles 3D illustrent des familles de moteurs. Les mesures proviennent de simulations.</p>'+flex((e.n?btn('Mesures CSV','readings','download'):'')+(imp>=0?btn('CSV original','original:'+imp,'download'):'')+btn('Conditions de vol','modal:edit','sliders-horizontal','link')),'stack'),dispersion(e))+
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
 card('<h2>Prévision de la flotte</h2><strong class="price">'+(e.share===null?'Moteur sain':remaining(e)+' vols')+'</strong>'+(e.share===null?'<p>Plafond de 125 vols atteint. Durée non chiffrée.</p>':'')+'<p>Aero Predict utilise la moyenne de cinq réseaux LSTM pour le suivi. Les contributions SHAP expliquent uniquement le modèle XGBoost.</p>'+btn('Solution technique','out:technique','arrow-up-right',''),'dark stack')))+card(toolbar(e),'flush');
}
function compareView(){
 if(S.keys.length<2)return heading('Comparateur')+callout('Ajoutez au moins deux moteurs pour les comparer.',addButton());const [a,b]=compare.map(get);
 return heading('Comparateur','Valeur estimée de deux moteurs',nav('Finances','finances','sliders-horizontal',''))+
 (a.share!=null&&b.share!=null?card('<p>Écart de valeur indicative</p><strong class="price">'+euro(Math.abs(a.price-b.price))+'</strong><p>'+(a.price>b.price?a.ref:b.ref)+' présente la valeur la plus élevée.</p>','dark'):callout('Comparaison partielle · au moins un moteur sans estimation chiffrée.'))+
 '<div class="columns">'+[a,b].map((e,i)=>stack(card('<label>Moteur '+(i?'B':'A')+'<select data-comparison="'+i+'">'+fleet().map(x=>'<option value="'+x.key+'" '+(x.key===e.key?'selected':x.key===compare[1-i]?'disabled':'')+'>'+headingMotor(x)+' · '+x.ref+'</option>').join('')+'</select></label>'+spread(keyLink(e),status(e))+entries({'Prix d’achat':euro(e.purchase),'Vols effectués':e.n,'Vols restants':remaining(e),'Vie restante':percent(e),'Valeur indicative':amount(e)}),'stack')+dispersion(e))).join('')+'</div>'+callout('Une estimation proportionnelle permet de comparer les moteurs. Une expertise de marché doit aussi examiner les pièces et l’historique d’entretien.');
}
function planesView(){
 const title=heading('Avions','Deux moteurs compatibles par appareil',btn('Ajouter un avion','modal:addplane','plus','primary'));
 const free=fleet().filter(e=>e.craft<0);
 const planes=S.aircraft.map((a,i)=>{
  const left=get(a.left),right=get(a.right);
  const position=e=>card('<h3>'+e.side+' · '+e.model+'</h3>'+spread(keyLink(e),status(e))+'<p>N° '+e.sn+' · '+e.n+' vols · '+remaining(e)+' restants estimés</p>','stack');
  return card(spread('<div class="pair-banner">'+glyph('plane')+'<div><h2>'+a.registration+'</h2><p>'+a.type+' · '+left.model+'</p></div></div>',flex(btn('Planning','plane:'+i,'calendar-days')+(isScenario()&&!i?nav('Contrôle avant vol','avant-vol','activity',''):btn('Modifier la paire','assign:'+i,'pencil'))))+
  '<div class="columns">'+position(left)+position(right)+'</div>'+spread('<p>Les deux moteurs suivent le régime du moteur gauche.</p>',flex((isScenario()&&!i?'':btn('Contrôler','paircheck:'+i,'activity','',left.n&&right.n?'':'disabled title="Simulez d’abord un vol"'))+btn('Simuler un vol','fly:'+a.left,'play','primary'))),'stack');
 }).join('');
 return title+(planes||callout('<b>Aucun avion enregistré</b><p>Ajoutez deux moteurs du même modèle, puis indiquez leur position sur l’appareil.</p>',addButton()))+
 spread('<h2>Moteurs libres · '+free.length+'</h2>',addButton())+(free.length?engineTable(free):'<p>Aucun moteur disponible.</p>');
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
 return [label,submit(edit?'assign':'addplane',(a?'<h3>'+a.registration+' · '+a.type+'</h3>':field('Immatriculation','registration','','placeholder="F-AP01" minlength="2" maxlength="32"')+
 '<label>Appareil compatible<select name="type">'+choices.map(p=>'<option value="'+p.aircraft+'" data-regime="'+p.regime+'">'+p.aircraft+' · '+p.model+' · régime '+(p.regime?'fixe':'variable')+'</option>').join('')+'</select></label>')+
 '<div id="pairOptions">'+pairOptions(choices[0].model,a,choices[0].regime)+'</div><p>Choisissez deux moteurs distincts de même régime. Inversez leurs positions ou remplacez-les par des moteurs libres et compatibles.</p>',edit?'Enregistrer la paire':'Créer l’avion')];
}
const flightButton = (i,j,label)=>btn(label,'flight:'+i+'-'+j,'arrow-up-right','link');
function schedule(){
 if(!jets.length)return heading('Planning des vols')+callout('Enregistrez un avion avec ses deux moteurs pour planifier les vols.',nav('Gérer les avions','avions','plane','primary'));
 const motors=fleet().filter(e=>e.craft===plane);
 const choices='<div class="tabs">'+jets.map((s,i)=>btn(s,'plane:'+i,'',i===plane?'selected':'')).join('')+'</div>';
 const rows=oneWay(plane).map((f,j)=>tr([date(f.day),itinerary(f),flightButton(plane,j,'SW '+f.num),time(f.out),time(f.end),j+1,badge(legState(plane,j),plane?'info':'warn')],'flight:'+plane+'-'+j)).join('');
 return heading('Planning des vols','Décembre 2026 · Heures de Paris · Projection',download('planning','Planning CSV')+btn('Ajouter une rotation','modal:addflight','plus','primary'))+
 spread(choices,nav('Coûts des vols','budget','wallet'))+
 card(stat(jets[plane],legs(plane)+' vols',aircraft(plane))+motors.map(e=>'<div><p>Moteur '+e.side.toLowerCase()+'</p>'+spread(keyLink(e),status(e))+'</div>').join(''),'stats')+
 (!plane?priority():'')+
 card(table(['Date','Itinéraire','Vol','Départ','Arrivée','Cumul','Statut'],rows),'flush')+
 callout('Chaque trajet compte pour un vol. La projection ne modifie ni les relevés ni la durée de vie estimée.',nav('Suivi financier','budget','wallet'));
}
function flightDialog(){
 const [i,j]=selection.split('-').map(Number),f=oneWay(i)[j];
 return ['SW '+f.num+' · '+itinerary(f),'<p>'+date(f.day)+' 2026 · '+jets[i]+' · Heures de Paris</p>'+
 card(entries({[airports[f.from][0]]:time(f.out),[airports[f.to][0]]:time(f.end),'Projection':legState(i,j)}),'stack')+
 '<h3>Moteurs associés</h3>'+fleet().filter(e=>e.craft===i).map(e=>spread(keyLink(e),status(e))).join('')+
 (isScenario()&&!i?nav('Contrôle de SW 401','avant-vol','plane-takeoff','primary'):'')+
 spread('<span class="sub">Coût fictif du trajet</span>',nav(euro(perLeg),'budget','wallet'))];
}
function alertsScreen(){
 const list=alerts();
 return heading('Centre d’alertes',list.length+' alerte'+(list.length===1?'':'s')+' · '+S.keys.length+' moteurs suivis',btn('Règles d’alerte','modal:rules','info'))+
 (list.length?list.map(e=>card(spread('<h2>'+e.ref+' · '+remaining(e)+' vols restants estimés</h2>',nav('Ouvrir la fiche','moteur/'+e.key,'arrow-right',''))+
 pair(stack(curve(e,true)+'<p>Dernières estimations · seuil de 30 vols</p>'),stack('<h3>'+signalNote(e).trim()+'</h3><p>Un signal à vérifier, sans preuve de panne.</p>'+entries({'Alerte ouverte':'Vol '+at(e),'Dernière mesure':'Vol '+e.n,'Appareil':e.jet})+nav('Examiner les capteurs','diagnostic/'+e.key,'activity','')+(isScenario()&&e.key===master?nav('Avant le vol','avant-vol','plane-takeoff','primary')+nav('Examiner l’intervention','maintenance','wrench',''):''))),'stack')).join(''):callout('<b>Aucune alerte à ce vol</b><p>Le seuil est fixé à 30 vols restants ou moins.</p>',nav('Voir la flotte','flotte','arrow-right'),'ok'))+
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
 const title=heading('Maintenance','SkyWay Airlines · Décembre 2026',nav('Historique','historique','history','')+btn('Voir les vols','plane:0','calendar-days','primary'));
 if(!open)return title+callout('<b>Aucune intervention proposée sur '+e.jet+'</b><p>Le moteur '+e.ref+' se situe au-dessus du seuil d’alerte à cette étape de la relecture.</p>',nav('Revoir la flotte','flotte','arrow-right'),'ok');
 const message=['Créneau à examiner','Demande simulée · en attente de validation','Créneau validé dans la simulation','Révision de la demande à préparer'][ticket];
 return title+
 callout('<b>'+message+' · '+e.ref+'</b><p>'+remaining(e)+' vols restants estimés pour '+legs(0)+' programmés. L’alerte reste active.</p>',nav('Fiche moteur','moteur/'+master,'arrow-right'),ticket===2?'ok':'warn')+
 priority()+
 pair(card(spread('<h2>Paris CDG · Atelier 2</h2>',badge(stage(),ticket===2?'ok':'info'))+
 entries({'Créneau proposé':'Lundi 14 décembre','Inspection':'03 h 00 – 09 h 00','Départ prévu de SW 401':'10 h 30','Provision fictive':euro(7000)})+
 '<div class="line"></div>'+spread(flightButton(0,0,'Détail du vol'),btn(['Préparer la demande','Examiner la demande','Voir la validation','Réviser la demande'][ticket],'modal:'+(ticket===1||ticket===2?'review':'request'),'arrow-right','primary')),'stack'),
 card('<h2>Inspection au sol</h2><p>Le créneau proposé précède le départ de Paris. Le programme reste à réexaminer.</p>'+entries({'Mécanicien':inspectionStatus(),'Pièce S11':partStatus()})+flex(nav('Voir les pièces','pieces','package')+download('inspection','Dossier INT-103')),'stack'))+
 card(spread('<h2>Suivi du dossier INT-103</h2>',nav('Budget d’entretien','budget','wallet'))+
 '<div class="track">'+['Alerte ouverte','Créneau proposé','Demande simulée',ticket===3?'Révision demandée':'Créneau validé'].map((l,i)=>'<div class="'+(i<2||i===2&&ticket||i===3&&ticket>=2?'done':'')+'">'+l+'</div>').join('')+'</div>'+
 (review?'<p>Responsable maintenance · '+esc(review)+'</p>':'')+'<p>Simulation locale. Aucun message envoyé, aucune réservation effectuée. La navigabilité relève du personnel habilité.</p>','stack');
}
const interventionLabel={pending:'En attente',approved:'Validée',closed:'Clôturée'};
function register(){
 const first=activeInspection()?[tr(['14 déc.',nav('INT-103','maintenance'),keyLink(get(master)),'Inspection technique',stage(),euro(7000),''])]:[];
 const rows=S.interventions.map((t,i)=>tr([esc(t.date),esc(t.id),keyLink(get(t.key)),esc(t.title),interventionLabel[t.status],euro(t.cost),btn('Détails','ticket:'+i,'chevron-right','link')]));
 return first.length+rows.length?card(table(['Date','Dossier','Moteur','Opération','Statut','Coût',''],[...first,...rows].join('')),'flush'):callout('Aucune intervention enregistrée.');
}
function maintenance(){
 const title=isScenario()?scenarioMaintenance():heading('Maintenance','Interventions et demandes de validation',nav('Historique','historique','history','')+nav('Budget','budget','wallet',''));
 return title+spread('<h2>Interventions</h2>',S.keys.length?btn('Nouvelle intervention','modal:intervention','plus','primary'):addButton())+register();
}
function historyView(){
 return heading('Historique des interventions','Dossiers de '+companies[company],nav('Suivi','maintenance','arrow-left','')+nav('Budget','budget','wallet','primary'))+register()+(isScenario()?journal():'')+
 card('<h2>Activité du compte</h2>'+S.events.map(t=>spread('<span>'+esc(t.message)+'</span>','<span class="sub">'+esc(t.created)+'</span>')).join(''),'stack');
}
function budgetView(){
 return heading('Budget d’entretien','Hypothèses de simulation',nav('Finances','finances','arrow-left','')+download('budget','Coûts CSV')+btn('Hypothèses','modal:costs','sliders-horizontal','primary'))+
 card(stat('Budget d’entretien',euro(budget),budget?fmt(cost()/budget*100,1)+' % après provision':'')+stat('Coûts réalisés',euro(spent()))+stat('Provision',euro(reserves()))+stat('Solde disponible',euro(budget-cost()),'Après provision'),'stats dark')+
 (isScenario()?card(spread('<div><h2>S11 · '+partStatus()+'</h2><p>Pièce et réparation non chiffrées.</p></div>',nav('Voir les pièces','pieces','package'))):'')+spread('<h2>Interventions</h2>',nav('Historique','historique','history'))+register()+
 spread('<h2>Programme de vols</h2>',nav('Voir le planning','vols','arrow-right'))+
 card(table(['Appareil','Vols prévus','Coût par vol','Coût des vols','Inspection prévue','Total prévisionnel'],jets.map((jet,i)=>tr([btn(jet,'plane:'+i,'plane','link'),legs(i),euro(perLeg),euro(perLeg*legs(i)),i===0?euro(provision()):'—',euro(perLeg*legs(i)+(i===0?provision():0))])).join('')),'flush')+
 callout('<b>'+euro(perLeg*totalLegs()+reserves())+' pour les '+totalLegs()+' vols prévus et les inspections proposées</b><p>Le coût par vol est fictif. Seuls les frais d’entretien sont déduits du budget de maintenance.</p>');
}
function finances(){
 const v=valued(),sum=v.reduce((n,e)=>n+e.price,0),unvalued=fleet().filter(e=>e.price===null);
 const buttons=(company?'<div class="tabs">'+[5,4].map(n=>btn('Base de '+n+' M€','price:'+n,'',S.price===n*1e6?'selected':'')).join('')+'</div>':'')+nav('Budget d’entretien','budget','wallet','');
 const bars=v.map(e=>'<div class="barline">'+spread(flex(keyLink(e)+'<span class="sub">'+percent(e)+'</span>'),'<b>'+amount(e)+'</b>')+'<div class="bar"><i style="width:'+100*e.share+'%"></i></div><p>Prix d’achat · '+euro(e.purchase)+' &nbsp; Base · '+euro(e.basePrice)+'</p></div>').join('');
 return heading(company?'Valorisation des moteurs':'Finances de la flotte',companies[company]+' · Simulation proportionnelle',buttons+download('finances','Valeurs CSV')+(user.kind==='private'?'':btn('Hypothèses','modal:price','sliders-horizontal')))+
 card(stat('Valeur cumulée',euro(sum),v.length+' moteurs chiffrés sur '+S.keys.length)+stat('Achats',euro(fleet().reduce((s,e)=>s+e.purchase,0)),'Ensemble des moteurs')+stat('Vols programmés',euro(perLeg*totalLegs()),totalLegs()+' vols'),'stats dark')+
 pair(card('<h2>Valeur estimée par moteur</h2>'+(bars||'<p>Aucune valeur chiffrée pour le moment.</p>'),'stack'),stack(
 card('<h2>Règle de calcul</h2><p>La valeur estimée est proportionnelle à la part de vie restante estimée. Le prix d’achat sert de base, sauf hypothèse personnalisée sur les moteurs de démonstration.</p>'+btn('Méthode de valorisation','out:marche','arrow-up-right','link'),'stack')+
 nav('Comparer les moteurs','comparateur','columns-2','primary')))+
 (unvalued.length?callout('<b>'+unvalued.map(e=>e.ref).join(' · ')+'</b><p>Moteurs neufs ou au plafond de prédiction, exclus de la valeur estimée.</p>',btn('Règles','modal:rules','info','link')):'')+
 '<p>Ces montants servent à la simulation. Une expertise du moteur reste nécessaire pour estimer sa valeur de marché.</p>';
}
function settings(){
 return heading('Mon compte',companies[company],btn('Changer de compte','modal:client','chevrons-up-down')+btn('Déconnexion','logout','log-out','primary'))+
 '<div class="columns">'+card('<h2>Profil</h2>'+entries({'Entreprise':companies[company],'Nom':esc(user.name),'E-mail':esc(user.email),'Compte':user.kind==='private'?'Privé':'Démo partagée'})+btn('À propos des données','modal:info','info','link'),'stack')+
 card('<h2>Simulation</h2>'+entries({'Seuil d’alerte':'30 vols','Plafond':'125 vols','Coût par vol':euro(perLeg)})+flex(btn('Modifier les coûts','modal:costs','wallet')+btn('Comprendre les statuts','modal:rules','info','link')),'stack')+'</div>'+
 card(spread('<div><h2>Données enregistrées</h2><p>'+S.keys.length+' moteurs · '+jets.length+' avions · '+S.imports.length+' imports. Le serveur conserve vos données après déconnexion.</p></div>',user.kind==='private'?nav('Mes moteurs','moteurs','fan'):btn('Réinitialiser la démo','modal:restore','rotate-ccw')))+archive();
}
const field=(label,name,value,attrs='')=>'<label>'+label+'<input name="'+name+'" value="'+esc(value)+'" '+attrs+' required></label>';
const submit=(cmd,body,label,alt='')=>'<form class="stack" data-form="'+cmd+'">'+body+'<p class="formerror" role="alert"></p>'+spread(alt||btn('Annuler','dismiss'),'<button type="submit" class="primary">'+label+'</button>')+'</form>';
const memo=(label,value)=>'<label>'+label+'<textarea name="note" maxlength="700">'+esc(value)+'</textarea></label>';
function dialogBody(key){
 const e=get(id);
 switch(key){
  case 'client':return ['Changer de compte','<p>Vos modifications restent enregistrées dans le compte actuel. Les deux démonstrations sont partagées.</p>'+demoButtons()+btn('Se connecter à un autre compte','logout','log-out')];
  case 'info':return ['Simulation Aero Predict','<p>Le serveur enregistre les moteurs, leurs relevés, les fichiers importés et les opérations du compte. Les démonstrations sont partagées. Utilisez un compte privé pour vos propres données.</p><p>Les données NASA C-MAPSS décrivent un moteur simulé. Les modèles commerciaux, trajets et prix sont illustratifs. Aucune opération ne vaut autorisation de vol.</p>'];
  case 'edit':return ['Modifier la fiche',submit('edit',grid(refField(e)+priceField(e.purchase))+'<p>'+refHelp+'</p><h3>Conditions des prochains vols</h3><div id="conditions" class="stack">'+conditions(e.ds,e.profile)+'</div><p>L’historique enregistré est conservé.</p>','Enregistrer')];
  case 'reset':return ['Réinitialiser la simulation ?',submit('reset','<p>Retirer les vols simulés '+(e.craft<0?'de '+e.ref:'des deux moteurs de '+e.jet)+' et retrouver l’historique initial. Les mesures d’origine et les fichiers importés seront conservés.</p>','Réinitialiser')];
  case 'paircheck':{
   const a=S.aircraft[plane];
   return ['Contrôle de '+a.registration,[get(a.left),get(a.right)].map(m=>card(spread('<b>'+m.side+' · '+m.model+'</b>',status(m))+spread(keyLink(m),'<b>'+remaining(m)+' vols estimés</b>')+'<p>'+signalNote(m)+'</p>'+nav('Diagnostic','diagnostic/'+m.key,'activity','link'),'stack')).join('')+'<p>Estimations recalculées sur le serveur. Toute décision nécessite une validation humaine.</p>'];
  }
  case 'addplane':case 'assign':return pairDialog(key==='assign');
  case 'intervention':return ['Nouvelle intervention',submit('intervention','<label>Moteur<select name="key">'+fleet().map(x=>'<option value="'+x.key+'">'+x.ref+' · '+x.model+'</option>').join('')+'</select></label>'+field('Opération','title','','maxlength="100"')+grid(field('Date','date','2026-12-14','type="date"')+field('Coût prévu (€)','cost',0,'type="number" min="0" step="0.01"'))+memo('Note',''),'Créer la demande')];
  case 'ticket':{
   const t=S.interventions[selection];
   const header=entries({'Dossier':esc(t.id),'Moteur':get(t.key).ref,'Date':esc(t.date),'Opération':esc(t.title),'Statut':interventionLabel[t.status]});
   return ['Intervention',header+(t.status==='closed'?entries({'Montant':euro(t.cost),'Note':esc(t.note||'—')}):submit('ticket',field('Montant (€)','cost',t.cost,'type="number" step="0.01" min="0"')+memo('Note',t.note||''),t.status==='pending'?'Valider':'Clôturer'))];
  }
  case 'rules':return ['Comprendre les statuts',badge('Alerte','warn','triangle-alert')+'<p>30 vols restants ou moins. L’équipe examine la trajectoire et les créneaux disponibles.</p>'+badge('Sous suivi','info','activity')+'<p>Plus de 30 et moins de 125 vols restants estimés. La valeur est proportionnelle à la part de vie restante.</p>'+badge('Moteur sain','ok','shield-check')+'<p>À partir de 125 vols, le plafond d’entraînement empêche de donner une durée précise. La vie restante et la valeur ne sont pas chiffrées. Ce libellé ne certifie ni l’état réel du moteur ni sa navigabilité.</p>'+btn('Explication technique','out:technique/limites','arrow-up-right','link')];
  case 'flight':return flightDialog();
  case 'addflight':{
   const next=(oneWay(plane).at(-1)?.day??13)+1;
   const num=Math.max(813,...flights.flat().map(f=>f.num))+2;
   return ['Ajouter une rotation',next>31?'<p>La fin du mois de décembre est atteinte pour cet appareil.</p>':submit('addflight',
    '<p>'+jets[plane]+' · Départ et retour à Paris CDG, heures de Paris.</p><div class="fieldrow">'+
    field('Date','day','2026-12-'+next,'type="date" min="2026-12-'+next+'" max="2026-12-31"')+
    field('N° aller SW','num',num,'type="number" min="1" max="9998"')+'</div><label>Destination<select name="code">'+Object.entries(airports).slice(1).filter(([code])=>code!=='ATL').map(([k,a])=>'<option value="'+k+'">'+a[0]+' · '+k+'</option>').join('')+'</select></label>'+
    '<div class="fieldrow">'+field('Départ CDG','out','08:30','type="time"')+field('Arrivée à destination','land','09:40','type="time"')+'</div><div class="fieldrow">'+field('Départ retour','back','10:40','type="time"')+field('Retour CDG','end','11:50','type="time"')+'</div>'+
    callout('Deux vols supplémentaires pour chaque moteur de '+jets[plane]+'. Coût simulé de '+euro(2*perLeg)+'.<p>Le numéro du retour suit celui de l’aller.</p>'),'Ajouter les deux vols')];
  }
  case 'live':return liveDialog();
  case 'inspect':return inspectDialog();
  case 'order':case 'repair':return partDialog(key);
  case 'request':return ['Demande d’inspection · INT-103',submit('request',
   entries({'Moteur':get(master).ref+' · F-SKYA','Atelier':'Paris CDG · 2','Lundi 14 décembre':'03 h 00 – 09 h 00','Provision fictive':euro(7000)})+
   (review?callout('Révision demandée<p>'+esc(review)+'</p>','','warn'):'')+
   memo('Note à l’équipe technique',note||'Alerte moteur gauche avant le vol SW 401. Le signal S11 reste à examiner. Départ en attente.')+'<p>Simulation locale, sans envoi ni réservation.</p>','Simuler la demande')];
  case 'review':{
   const summary=badge(ticket===2?'Créneau validé':'En attente de validation',ticket===2?'ok':'info')+'<p>Paris CDG · Atelier 2 · 14 décembre de 03 h à 09 h</p><p>'+esc(note)+'</p>';
   return ['Dossier INT-103 · Maintenance',ticket===2?summary+'<p>'+esc(review)+'</p>'+nav('Voir la provision','budget','wallet','primary'):summary+submit('review',
    ['Atelier et équipe disponibles','Dossier technique examiné','Programme de vols réévalué'].map(x=>'<label class="check"><input type="checkbox" required>'+x+'</label>').join('')+
    memo('Commentaire du responsable',review)+'<p>Cette validation simulée porte sur le créneau uniquement.</p>','Valider le créneau',btn('Demander une révision','revise'))];
  }
  case 'price':return ['Hypothèse de valorisation',submit('price',field('Prix de référence par moteur (€)','price',S.price,'type="number" min="1" max="999999999"')+'<p>La base s’applique aux moteurs de démonstration sans prix personnalisé de '+companies[company]+'. Les moteurs au plafond restent exclus de la valorisation.</p>','Appliquer')];
  case 'costs':return ['Hypothèses budgétaires',submit('costs',field('Budget d’entretien de décembre (€)','budget',budget,'type="number" min="1" max="999999999"')+field('Coût simulé par vol (€)','perLeg',perLeg,'type="number" min="0" max="9999999"')+'<p>Les dépenses réalisées et la provision d’inspection restent celles du scénario.</p>','Mettre à jour')];
  case 'restore':return ['Réinitialiser '+companies[company]+' ?',submit('restore','<p>Les moteurs ajoutés, imports et modifications de cette démo partagée seront supprimés pour tous ses utilisateurs. Les données de l’autre entreprise seront conservées.</p>','Réinitialiser')];
 }
}
function openDialog(key){
 const wasPlaying=playing||replaying;pause();
 if(!modal){lastFocus=document.activeElement;if(wasPlaying)render()}
 modal=key;
 const [title,contents]=dialogBody(key),dialog=root.querySelector('dialog');
 dialog.innerHTML=stack(spread('<h2 id="ae-title">'+title+'</h2>',square('x','dismiss','Fermer'))+contents);
 if(!dialog.open)dialog.showModal();
 dialog.querySelector('input,textarea,select,button')?.focus();
}
function dismiss(){
 root.querySelector('dialog')?.close();modal='';
 if(page==='avant-vol'&&root.querySelector('.ops-progress')&&(ops.failed||checked()))render();
 lastFocus?.focus?.({preventScroll:true});
}
function toast(text){
 const element=root.querySelector('.toast');if(!element)return;
 element.textContent=text;element.hidden=false;
 setTimeout(()=>element.hidden=true,3200);
}
const demoButtons=()=>'<div class="demo-entry">'+btn('SkyWay Airlines','demo:skyway','plane-takeoff')+btn('AeroLease','demo:aerolease','building-2')+'</div>';
function screen(content){
 dispose();dispose=()=>{};modal='';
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
function pause(){clearTimeout(playing);clearInterval(replaying);playing=replaying=0}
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
const profileData=d=>({id:d.profile,altitude:+d.altitude,mach:+d.mach,power:+d.power});
function submitForm(ev){
 ev.preventDefault();
 const f=ev.target,form=new FormData(f),d=Object.fromEntries(form),cmd=f.dataset.form;
 transition(async()=>{
  switch(cmd){
   case 'login':case 'register':return authenticate(cmd,d);
   case 'purchase':return mutate(api('engines/purchase',Object.fromEntries(Object.entries(d).filter(([,v])=>v.trim()))),'','created');
   case 'manual':return mutate(api('engines/manual',{model:d.model,ref:d.ref,sn:d.sn,price:+d.price,n:+d.n,ds:+d.ds,profile:profileData(d)}),'','created');
   case 'csv':return mutate(api('imports',form),'','created');
   case 'edit':return mutate(api('engines/'+id,{ref:d.ref,...(+d.price===get(id).purchase?{}:{price:+d.price}),profile:profileData(d)},'PATCH'),'Fiche enregistrée');
   case 'reset':return mutate(api('engines/'+id+'/reset',{}),'Historique initial restauré');
   case 'addplane':case 'assign':
    if(d.left===d.right)throw Error('Choisissez deux moteurs distincts.');
    return mutate(cmd==='assign'?api('aircraft/'+jets[plane],d,'PUT'):api('aircraft',d),'Paire enregistrée');
   case 'addflight':return mutate(api('flights',{...d,day:+d.day.slice(-2),num:+d.num,registration:jets[plane]}),'Deux vols ajoutés au planning de '+jets[plane]);
   case 'price':case 'costs':return mutate(api('settings',Object.fromEntries(Object.entries(d).map(([k,v])=>[k,+v])),'PATCH'),'Hypothèses enregistrées');
   case 'order':case 'repair':return mutate(saveOps({},{part:cmd},cmd==='order'?'Commande préparée · S11':'Réparation demandée · S11'),'Demande enregistrée · aucun envoi');
   case 'request':return mutate(saveOps({ticket:1,note:d.note},{},'Créneau soumis pour validation'),'Demande en attente de validation');
   case 'review':return mutate(saveOps({ticket:2,review:d.note},{},'Créneau validé dans la simulation'),'Créneau validé');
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
  if(playing)playing=setTimeout(()=>advance(1),1350);
 });
}
function click(ev){
 const control=ev.target.closest('[data-ae]');
 if(!control||control.disabled)return;
 const [action,arg]=control.dataset.ae.split(':');
 if(busy&&action!=='play')return;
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
  case 'check':return startCheck();
  case 'mechanic':return transition(()=>mutate(saveOps({},{inspection:arg},arg==='confirm'?'Anomalie confirmée':'Vérification demandée'),'Avis enregistré · SW 401 en attente'),control);
  case 'to':return route(arg);
  case 'out':
   if(arg==='recherche/compresseur'){
    const back=document.getElementById('inspectionBack'),diagnostic=page==='diagnostic';
    back.href=diagnostic?'#app/diagnostic/'+id:'#app/avant-vol';
    back.lastChild.textContent=diagnostic?' Retour au diagnostic':' Retour au contrôle';
   }
   pause();return go(arg);
  case 'menu':root.querySelector('.ae').classList.toggle('open');return;
  case 'modal':return openDialog(arg);
  case 'dismiss':return dismiss();
  case 'flight':selection=arg;return openDialog('flight');
  case 'ticket':selection=+arg;return openDialog('ticket');
  case 'assign':plane=+arg;return openDialog('assign');
  case 'revise':return transition(()=>mutate(saveOps({review:root.querySelector('textarea').value.trim()||'Vérifier la disponibilité de l’équipe.',ticket:3},{},'Révision du créneau demandée')),control);
  case 'plane':plane=+arg;if(page!=='vols'||modal)return route('vols');break;
  case 'price':return transition(()=>mutate(api('settings',{price:Number(arg)*1e6},'PATCH'),'Base mise à jour'));
  case 'predict':return transition(async()=>{pause();await mutate(api('engines/'+id+'/predict',{}));if(active&&page==='moteur')openDialog('live')},control);
  case 'effects':allShap=!allShap;break;
  case 'chart':recent=!!+arg;if(recent&&cursor!=null&&cursor<get(id).total-20)cursor=null;break;
  case 'filter':filter=+arg;break;
  case 'mode':addMode=arg;break;
  case 'clearstock':root.querySelector('[data-find=stock]').value='';filterProducts('');return;
  case 'clear':filter=-1;search='';importFilter=null;break;
  case 'replay':return replayHistory();
  case 'play':if(playing)pause();else if(!busy)playing=setTimeout(()=>advance(1),500);break;
  case 'step':pause();return advance(+arg);
  case 'paircheck':plane=+arg;return transition(async()=>{await mutate(api('preflight',{registration:jets[plane]}));if(active&&page==='avions')openDialog('paircheck')},control);
  case 'fly':return advance(1,arg);
  case 'latest':pause();cursor=null;break;
  case 'zoom':geo.zoom=Math.max(.22,Math.min(4,geo.zoom*(+arg>0?1.26:1/1.26)));break;
  case 'center':Object.assign(geo,{lng:6,lat:48,zoom:1});break;
 }
 render();
 root.querySelector('button[data-ae="'+control.dataset.ae+'"]')?.focus({preventScroll:true});
}
function input(ev){
 if(ev.target.dataset.find==='stock')filterProducts(ev.target.value);
 if(ev.target.dataset.find==='fleet'){search=ev.target.value;root.querySelector('#ae-results').innerHTML=engineResults()}
 if(ev.target.matches('[data-history]'))ev.target.previousElementSibling.textContent='Vol '+ev.target.value;
}
function change(ev){
 const el=ev.target,f=el.form,v=el.value;
 if(['altitude','power','mach'].includes(el.name)){f.elements.profile.value='custom';return}
 if(el.hasAttribute('data-history')){selectVol(+v);root.querySelector('[data-history]')?.focus({preventScroll:true});return}
 if(el.dataset.comparison!=null){compare[+el.dataset.comparison]=v;render();return}
 if(!f)return;
 switch(el.name){
  case 'model':{
   if(f.dataset.form==='purchase')return;
   const p=product(v);root.querySelector('#product').innerHTML=productInfo(p);
   if(f.elements.ds){f.elements.price.value=p.price;f.elements.ds.value=p.ds;root.querySelector('#conditions').innerHTML=conditions(p.ds)}
   break;
  }
  case 'type':root.querySelector('#pairOptions').innerHTML=pairOptions(stock.find(x=>x.aircraft===v).model,null,+el.selectedOptions[0].dataset.regime);break;
  case 'left':case 'right':{
   const other=f.elements[el.name==='left'?'right':'left'];
   if(other.value===v)other.value=[...other.options].find(o=>o.value!==v)?.value||'';
   break;
  }
  case 'ds':root.querySelector('#conditions').innerHTML=conditions(+v);break;
  case 'profile':{
   if(v==='custom')return;
   const profile=profiles.find(x=>x.id===v);
   for(const k of ['altitude','mach','power'])f.elements[k].value=profile[k];
  }
 }
}
function keydown(ev){
 if(ev.key==='Escape'&&!modal)root.querySelector('.ae')?.classList.remove('open');
}
const views={avions:planesView,'avant-vol':preflight,pieces:parts,flotte:dashboard,moteurs:catalogue,moteur:engineDetail,ajouter:addEngine,vols:schedule,finances,maintenance,alertes:alertsScreen,diagnostic,reglages:settings,comparateur:compareView,budget:budgetView,historique:historyView};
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
 if(root.querySelector('.world'))globe();
 else{const stop=[...root.querySelectorAll('.chart')].map(graph);dispose=()=>stop.forEach(f=>f())}
}
async function open(path){
 const token=++revision,entering=!active;
 pause();active=true;
 root=document.getElementById('app');
 root.onclick=click;root.oninput=input;root.onchange=change;root.onsubmit=submitForm;root.onkeydown=keydown;
 let [target,motor]=path.split('/');
 fromDemo=target==='avant-vol'&&motor==='demonstration';
 pendingTarget='';
 try{
  if(!S||entering){
   loadingPage('Ouverture de votre espace…');
   let [{user:session},catalog]=await Promise.all([api('session'),api('catalog')]);
   if(token!==revision)return;
   stock=catalog.products;profiles=catalog.profiles;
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
  if(!Object.hasOwn(views,target)||(['avant-vol','pieces'].includes(target)&&!isScenario()))target=company?'moteurs':'flotte';
  if(['moteur','diagnostic'].includes(target)&&!S.keys.includes(motor))target='moteurs';
  if(id!==motor||!['moteur','diagnostic'].includes(target))cursor=null;
  id=S.keys.includes(motor)?motor:isScenario()?master:S.keys[0];
  page=target;allShap=false;recent=false;
  if(page==='ajouter')addMode='purchase';
  render();
  if(fromDemo&&!ops.step&&!ops.failed)startCheck();
 }catch(err){
  if(token!==revision)return;
  if(err.status===401){S=user=null;gate()}else{failure(err)}
 }
}
function close(){
 if(!active)return;
 revision++;active=false;pause();dispose();modal='';S=user=null;importFilter=null;
 root.onclick=root.oninput=root.onchange=root.onsubmit=root.onkeydown=null;
 root.replaceChildren();window.AeroEngine?.refresh();
}
window.Enterprise={open,close};
})();
