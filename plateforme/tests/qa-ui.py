"""Parcours navigateur sur serveur de recette, jamais sur la base de livraison."""
import sys,time,secrets,re
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
BASE='http://127.0.0.1:8766/'
TMP=Path(__file__).resolve().parents[1]/'web'/'.qa'
TMP.mkdir(exist_ok=True)
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-unsafe-swiftshader'])
 ctx=b.new_context(viewport={'width':1440,'height':920},accept_downloads=True,reduced_motion='reduce')
 p=ctx.new_page();p.set_default_timeout(5000);expect.set_options(timeout=12000)
 errors=[]
 p.on('pageerror',lambda e: (errors.append(str(e)),print('PAGEERROR',e)))
 p.on('console',lambda msg:(print('CONSOLE',msg.text[:250]),errors.append('console: '+msg.text[:120])) if (msg.type=='error' and 'status of 4' not in msg.text) or 'Too many active WebGL contexts' in msg.text else None)
 p.on('response',lambda r:print('HTTP',r.status,r.url) if r.status>=400 else None)
 def snap(name):
  p.wait_for_timeout(280);p.screenshot(path=str(TMP/(name+'.png')))
 def wait():
  p.wait_for_timeout(80)
  p.locator('.activity-line').first.wait_for(state='detached',timeout=25000)
  assert not errors,errors
  assert p.evaluate("document.documentElement.scrollWidth-window.innerWidth")<=1,p.url
 def route(h):
  print(h);p.evaluate("r=>go(r)",h);wait()
 def click(action):
  print(action)
  p.locator('[data-ae="'+action+'"]:visible').first.click(); wait()
 def fill(name,s):
  p.locator('[name="'+name+'"]:visible').first.fill(str(s))
 def check(t):
  expect(p.locator('#app')).to_contain_text(t)
 def submit():
  p.locator('button[type=submit]:visible').last.click();wait()
 def download(k):
  with p.expect_download(timeout=12000) as info:click(k)
  return info.value.path().read_bytes()
 def sim(count):
  # Moteur affiché : ajoute des vols par l'API (les anciens boutons par moteur n'existent plus).
  p.evaluate("c=>api('engines/'+location.hash.split('/').pop()+'/simulate',{count:c})",count);p.reload();p.locator('#app .region').wait_for();wait()
 def visit(url):
  p.goto(BASE+'#'+url);wait()
 try:
  visit('app/accueil');check('Se connecter');snap('login')
  if 'public' in sys.argv:
   for name in ['entretien','valeur']:
    route('demo/'+name);p.locator('[data-reveal]:visible').first.click()
    expect(p.locator('[data-scene]:visible')).to_have_class(re.compile('revealed'));snap(name)
   route('app/accueil')
  if 'private' in sys.argv:
   click('gate:register')
   email='check'+secrets.token_hex(4)+'@example.test'
   for k,v in dict(company='Test Aviation',name='Pilote test',email=email,password='aero-test-123').items():fill(k,v)
   submit();check('Votre premier moteur');snap('empty')
   click('to:ajouter');check('Catalogue des moteurs');snap('catalogue')
   search=p.locator('[data-find=stock]');search.fill('LEAP 1A');assert p.locator('.prodcard:visible').count()==1
   search.fill('Boeing');assert p.locator('.prodcard:visible').count()==3
   search.fill('aucun');check('Aucun modèle trouvé');click('clearstock');assert p.locator('.prodcard:visible').count()==5
   # Plus de saisie de référence, de série, de prix, de jeu ni de régime : tout est déduit du modèle.
   assert not p.locator('#app [name=ref],#app [name=sn],#app [name=price],#app [name=ds],#app [name=profile]').count()
   click('pick:GEnx-1B');check('Attribuée automatiquement');check('Prix catalogue');snap('add-panel')
   assert not p.locator('dialog [name=ref],dialog [name=sn],dialog [name=price],dialog [name=profile]').count()
   assert not p.locator('#usedbox').is_visible();submit();check('En attente du premier vol');snap('new')
   ref1=re.search(r'Réf\. interne (\S+)',p.locator('#app').inner_text()).group(1);assert re.fullmatch(r'[A-Za-z0-9\-]{2,32}',ref1),ref1
   sim(1);check('Vol 1 · dernier relevé reçu');click('modal:edit');fill('price','12345678');submit();check('12 345 678')
   assert download('readings')
   route('demo/entretien');route('app/avant-vol/demonstration');check('Rester sur mon compte');click('to:accueil');check(ref1)
   click('to:moteurs');click('to:ajouter');click('pick:GEnx-1B');p.locator('[name=state][value=used]').check()
   assert p.locator('#usedbox').is_visible() and int(p.locator('[name=n]').get_attribute('max'))>=100
   p.locator('[name=n]').evaluate("e=>{e.value=100;e.dispatchEvent(new Event('input',{bubbles:true}))}");check('Vols déjà effectués');expect(p.locator('#nout')).to_have_text('100');snap('used');submit()
   check('Vol 100 · dernier relevé reçu');click('to:avions');click('modal:addplane');fill('registration','F-AP01');submit();check('F-AP01')
   click('assign:0');p.select_option('select[name=left]',index=1);submit()
   p.locator('[data-ae^="fly:"]').first.click();wait();check('101 vols');check('2 vols');snap('plane')
   click('paircheck:0');check('Contrôle de F-AP01');click('dismiss')
   click('to:maintenance');click('modal:intervention');fill('title','Contrôle');submit();check('Contrôle');click('ticket:0');submit();check('Validée')
   click('to:moteurs');click('to:ajouter');click('mode:csv');data=download('example')
   p.locator('input[type=file]').set_input_files({'name':'test.csv','mimeType':'text/csv','buffer':data});submit();check('test.csv')
   assert download('original:0')==data
   click('findimport:0');p.locator('.engine-tile').first.click();wait();sim(2);click('modal:reset');submit();assert download('original:0')==data
   # Saisie manuelle : exemple NASA, erreur citant le vol et la colonne, puis moteur créé et analysé.
   route('app/ajouter');click('mode:manual');check('Saisir les mesures d’un moteur');snap('manual-empty')
   assert p.locator('[data-cell]').count()==24 and not p.locator('#app [name=ref],#app [name=sn],#app [name=price]').count()
   click('mexample');check('200 vols');assert p.locator('[data-cell]').count()==200*24;snap('manual-example')
   click('madd');check('Limite de 200 vols');click('mdel:199');check('199 vols · ')
   p.locator('[data-cell="2:4"]').fill('abc');submit();check('Vol 3 · T24 · température sortie compresseur BP (°R) : saisissez un nombre.')
   assert p.locator('[data-cell="2:4"][aria-invalid=true]').count()==1;snap('manual-error')
   p.locator('.paste summary').click();p.locator('[data-paste]').fill('1\t2\t3');click('mpaste');check('Ligne 1 : 24 valeurs attendues')
   click('mexample');click('mdel:199');p.locator('[data-paste]').fill(','.join(['35000','0.84','100']+['1']*21));click('mpaste');assert p.locator('[data-cell="199:0"]').input_value()=='35000';p.locator('[data-cell="199:0"]').fill('99999');submit();check('entre ');click('mdel:199');assert not p.locator('[aria-invalid=true]').count();submit();check('Vol 199 · dernier relevé reçu');check('Mesures saisies à la main');snap('manual-engine')
   click('logout');check('Se connecter');fill('email',email);fill('password','aero-test-123');submit();check('F-AP01');click('to:moteurs');check('test.csv');click('logout');check('Se connecter')
  click('demo:skyway');check('Vue d’ensemble');snap('dashboard')
  click('to:reglages');click('modal:restore');submit();check('Vue d’ensemble')
  click('to:moteurs');snap('motors');click('to:moteur/4-103');check('6 %');check('capacité restante');check('Capacité restante (%)');check('Vols effectués');check('Seuil d’alerte (30 vols restants)');check('Alerte à 30 vols restants (≈ 17 %)')
  assert 'Vols restants estimés' not in p.locator('#app').inner_text();snap('engine')
  p.locator('[data-engine3d=fiche] canvas').wait_for()
  click('predict');check('9,3318');click('dismiss');click('replay');check('Relecture du vol 125');click('latest')
  p.locator('[data-history]').press('ArrowLeft');check('Relecture du vol 144');click('to:diagnostic/4-103');check('Vol 144');click('latest');check('Vol 145');click('to:moteur/4-103')
  p.locator('[data-engine3d=fiche] canvas').press('ArrowLeft')
  p.locator('#app [data-engine-action=in]').click();p.locator('#app [data-engine-action=reset]').click()
  # Horloge de la flotte : le jour avance, le moteur 4-103 arrive en fin de vie, puis on l'envoie en révision.
  click('to:flotte');check('dimanche 13 décembre 2026');check('Relevés capteurs rejoués depuis le jeu NASA C-MAPSS');snap('dashboard-clock')
  # Globe posé sur la page (fond transparent, pas de boîte noire), grand, avec le panneau Ma flotte à côté.
  assert p.locator('.globebox').evaluate("e=>getComputedStyle(e).backgroundColor")=='rgba(0, 0, 0, 0)'
  assert p.locator('.globebox').evaluate("e=>e.getBoundingClientRect().height")>=0.55*920
  check('Ma flotte');check('F-SKYA');check('À surveiller en priorité');assert not p.locator('.world,.overlay').count()
  # Routes fixes (Paris ⇄ destination propre à chaque avion), lecture en pause : tous les avions posés à CDG.
  routes=p.locator('.fleetrow .reg small').all_inner_texts();assert len(routes)==3 and len({r.split('Paris ⇄ ')[1] for r in routes})==3,routes
  check('Lecture en pause : tous les avions sont posés à Paris CDG.');assert 'En vol' not in p.locator('.fleetpanel').inner_text()
  box=p.locator('.globebox').bounding_box();panel=p.locator('.fleetpanel').bounding_box();assert panel['x']>=box['x']+box['width']-1,'le panneau ne doit pas recouvrir le globe'
  # Rien de délavé : aucune carte ni aucun moteur n'a d'opacité réduite.
  assert p.evaluate("[...document.querySelectorAll('#app .card,#app .engine-tile,#app .callout,#app .fleetpanel')].every(e=>{for(;e&&e.id!=='app';e=e.parentElement)if(getComputedStyle(e).opacity!=='1')return false;return true})")
  # Le globe est créé une seule fois : le même canvas survit à l'avance du temps.
  p.evaluate("window.__globe=document.querySelector('.globebox canvas')");assert p.locator('.globebox canvas').count()==1
  assert p.locator('[data-ae="day:-1"]').is_disabled() and not p.locator('[data-ae="back"]').count()
  click('focus:F-SKYB');assert p.locator('.fleetrow.on').count()==1;click('focus:F-SKYB');assert p.locator('.fleetrow.on').count()==0
  click('zoom:1');click('zoom:-1');click('center')
  click('day:1');check('lundi 14 décembre 2026')
  assert p.evaluate("window.__globe===document.querySelector('.globebox canvas')"),'le globe a été recréé'
  # Retour dans le temps : « Jour précédent » ramène la flotte au premier jour, sans révision à annuler.
  click('day:-1');check('dimanche 13 décembre 2026');assert not p.locator('[data-ae="back"]').count()
  click('day:1')
  p.locator('[data-clock]').fill('2026-12-19');wait();check('samedi 19 décembre 2026')
  click('to:moteur/4-103');check('Fin de vie estimée atteinte');check('immobilisé jusqu’à la révision')
  click('modal:repair');check('Envoyer SW-103 en révision');submit();check(re.compile('Révision · vol \\d+'));check('Révisions ·');snap('engine-revision')
  assert 'Fin de vie estimée atteinte' not in p.locator('#app').inner_text()
  click('to:flotte');before=p.locator('.timebar h2').inner_text();click('run');p.wait_for_timeout(2600)
  # Mouvement réduit : pendant la lecture les avions sont figés à mi-route, avec une indication.
  check('Mouvement réduit');assert 'En vol' in p.locator('.fleetpanel').inner_text()
  click('run')
  assert p.locator('.timebar h2').inner_text()!=before,'la lecture continue doit faire avancer le jour'
  check('Lecture en pause');assert 'En vol' not in p.locator('.fleetpanel').inner_text()
  assert sorted(p.locator('.fleetrow .reg small').all_inner_texts())==sorted(routes),'les routes doivent rester fixes'
  # Retour avant la révision du jour 19 : confirmation, puis la flotte retrouve son état du 16 décembre.
  p.locator('[data-clock]').fill('2026-12-16');check('Ces révisions seront annulées');check('SW-103');snap('rewind-confirm')
  submit();check('mercredi 16 décembre 2026');check('Revenir au 13 déc.');snap('rewound')
  click('to:moteur/4-103');assert 'Fin de vie estimée atteinte' not in p.locator('#app').inner_text() and 'Révisions ·' not in p.locator('#app').inner_text()
  click('to:flotte');click('day:1');check('jeudi 17 décembre 2026');click('back');check('dimanche 13 décembre 2026');assert not p.locator('[data-ae="back"]').count()
  # Après 10 jours d'avance sans révision : la capacité affichée ne remonte jamais, une seule zone plafonnée.
  p.locator('[data-clock]').fill('2026-12-23');wait();check('mercredi 23 décembre 2026')
  for key in ['4-2','4-55','4-10']:
   route('app/moteur/'+key)
   ys=p.evaluate(r"""()=>[...document.querySelectorAll('.chart svg path[stroke-width="2.5"]')].map(e=>[...e.getAttribute('d').matchAll(/[ML]([-\d.e]+),([-\d.e]+)/g)].map(m=>+m[2]))""")
   flat=[y for run in ys for y in run];assert len(flat)>20,(key,len(flat))
   assert all(b>=a-1e-6 for a,b in zip(flat,flat[1:])),(key,'la capacité affichée remonte sans révision')
   assert p.locator('.chart svg path[fill^="url(#ae-hatch"]').count()<=1,(key,'zone plafonnée en plusieurs blocs')
   assert p.locator('.chart svg path.raw').count()>=1
   check('Estimation brute des 5 LSTM');check('La capacité ne remonte qu’après une révision')
   p.locator('.chart').hover();expect(p.locator('.chart .tip')).to_contain_text('estimation brute')
  click('to:flotte');click('back');check('dimanche 13 décembre 2026')
  click('to:moteur/4-103');check('Vol 145')
  click('to:diagnostic/4-103');check('S11');snap('shap');assert b'S11' in download('export:shap')
  for old in ['avant-vol','avant-vol/demonstration','vols','vols/skyway','pieces']:
   route('app/'+old);check('Vue d’ensemble');assert not p.locator('[data-ae^="to:avant-vol"],[data-ae^="to:vols"],[data-ae^="to:pieces"],[data-ae^="plane:"]').count()
  q=b.new_context().new_page();qerr=[];q.on('pageerror',lambda e:qerr.append(str(e)))
  for old in ['avant-vol','avant-vol/demonstration','vols','pieces']:q.goto(BASE+'#app/'+old);q.wait_for_timeout(800);assert not qerr and q.locator('#app').inner_text().strip(),(old,qerr)
  q.context.close()
  click('to:maintenance');click('modal:request');submit();click('modal:review');click('revise');click('modal:request');submit();click('modal:review')
  for box in p.locator('dialog input[type=checkbox]').all():box.check()
  submit();check('Créneau validé');click('to:budget');download('export:budget');click('to:finances');download('export:finances')
  p.reload();check('Valeur cumulée')
  for width in [390,820,1024]:
   p.set_viewport_size(dict(width=width,height=844))
   for name in ['flotte','moteurs','moteur/4-103','diagnostic/4-103','ajouter','avant-vol','reglages','maintenance','vols','avions','pieces','finances','comparateur','historique','budget','alertes']:
    route('app/'+name)
    if width==390 and name in ['moteur/4-103','moteurs','flotte','ajouter']:snap('mobile-'+name.replace('/','-'))
  p.set_viewport_size(dict(width=1440,height=920));route('app/reglages');click('modal:client');click('demo:aerolease');check('Catalogue AeroLease');snap('lease');click('to:comparateur');check('Écart de valeur');click('to:finances');check('Prix de référence');assert not p.locator('[data-ae^="price:"]').count()
  # Globe en mouvement normal : jamais de rotation seule, avions au sol en pause, un aller-retour par jour joué.
  g=b.new_context(viewport={'width':1440,'height':920}).new_page();gerr=[]
  g.on('pageerror',lambda e:gerr.append(str(e)))
  g.goto(BASE+'#app/accueil');g.locator('[data-ae="demo:skyway"]:visible').first.click()
  g.locator('.globebox canvas').wait_for();g.wait_for_timeout(2500)
  shot=lambda:g.locator('.globebox').screenshot();panel=lambda:g.locator('.fleetpanel').inner_text()
  rest=shot();g.wait_for_timeout(2000);assert shot()==rest,'le globe ne doit pas tourner seul'
  assert 'En vol' not in panel() and 'posés à Paris CDG' in g.locator('.prov').first.inner_text()
  dist=g.evaluate('''()=>AeroPlanes().map(p=>Math.hypot((p.at[0]-p.route[0][0])*Math.cos(49*Math.PI/180),p.at[1]-p.route[0][1])*111)''')
  assert dist and max(dist)<50,'les avions posés doivent rester à moins de 50 km de CDG : %s'%dist
  day=g.locator('.timebar h2').inner_text()
  g.locator('[data-ae="day:1"]').click();g.wait_for_timeout(1500)
  g.locator('[data-ae="modal:info"]').first.click();g.wait_for_timeout(1000);assert g.locator('dialog[open]').count()==1,'une fenêtre ouverte pendant le vol doit rester ouverte'
  g.keyboard.press('Escape');g.wait_for_timeout(300)
  g.locator('[data-ae="day:1"]').click();g.wait_for_timeout(1500)
  assert 'En vol' in panel() and g.locator('.timebar h2').inner_text()==day and g.locator('[data-ae="day:1"]').is_disabled()
  g.wait_for_timeout(1500);assert shot()!=rest,'les avions doivent voler'
  expect(g.locator('.timebar h2')).not_to_have_text(day.lower(),timeout=15000);g.wait_for_timeout(500)
  assert 'En vol' not in panel(),'les avions doivent être reposés après l’aller-retour'
  # Lecture : les avions volent ; Pause laisse atterrir puis tout s'arrête.
  g.locator('[data-ae="run"]').click();g.wait_for_timeout(2000);assert 'En vol' in panel()
  g.locator('[data-ae="run"]').click();expect(g.locator('[data-ae="run"]')).to_have_text('Atterrissage…')
  expect(g.locator('[data-ae="run"]')).to_have_text('Lecture',timeout=15000);assert 'En vol' not in panel()
  end=shot();g.wait_for_timeout(2000);assert shot()==end,'plus aucun mouvement après la pause'
  assert not gerr,gerr
  g.context.close()
  assert not errors,errors
  print('All checks passed')
 except:
  print(p.locator('#app').inner_text()[:2500]);snap('error');raise
 finally:b.close()
