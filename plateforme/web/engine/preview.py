from pathlib import Path
import sys
from playwright.sync_api import sync_playwright
base=Path('.').resolve()
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-unsafe-swiftshader'])
 page=b.new_page(device_scale_factor=1,viewport={'width':920,'height':800},reduced_motion='reduce')
 errors=[]
 page.on('pageerror',lambda e: errors.append(str(e)))
 page.on('console',lambda msg:print(msg.type,msg.text[:1200]))
 page.set_default_timeout(5000)
 def snap(name):
  page.wait_for_timeout(300)
  page.screenshot(path=name+'.png')
  print(name)
 def act(who,cmd):
  page.evaluate(f'AeroEngine.action("{who}","{cmd}")')
 page.goto((base/'test.html').as_uri()+'#hero')
 page.wait_for_selector('#hero [data-engine-ready]')
 if len(sys.argv)>1:exec(Path(sys.argv[1]).read_text())
 else:
  snap('hero')
  page.set_viewport_size(dict(width=1100,height=710))
  page.evaluate('location.hash="inspect"')
  page.wait_for_selector('#inspect [data-engine-ready]')
  snap('inspect')
  act('inspect','02')
  snap('explode')
 assert not errors,errors
 b.close()
