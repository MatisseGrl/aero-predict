from pathlib import Path
from playwright.sync_api import sync_playwright
import json
base=Path('.').resolve()
posters={}
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-unsafe-swiftshader'])
 page=b.new_page(device_scale_factor=1,viewport={'width':920,'height':800},reduced_motion='reduce')
 errors=[]
 page.add_init_script('''const get=HTMLCanvasElement.prototype.getContext
 HTMLCanvasElement.prototype.getContext=function(name,opts,...args){
  if(name==="webgl2")opts={...opts,preserveDrawingBuffer:true}
  return get.call(this,name,opts,...args)
 }''')
 page.on('pageerror',lambda e: errors.append(str(e)))
 page.on('console',lambda msg:print(msg.type,msg.text[:1200]))
 page.set_default_timeout(10000)
 def capture(name):
  page.wait_for_timeout(150)
  data=page.locator('canvas:visible').first.evaluate('c=>c.toDataURL("image/webp",.90)')
  assert data.startswith('data:image/webp') and len(data)>20000
  posters[name]=data
  print(name,len(data))
 page.goto((base/'test.html').as_uri()+'#hero')
 page.wait_for_selector('#hero [data-engine-ready]')
 capture('hero')
 page.set_viewport_size(dict(width=960,height=620))
 page.evaluate('location.hash="inspect"')
 page.wait_for_selector('#inspect [data-engine-ready]')
 capture('inspect')
 for i in range(1,5):
  page.evaluate(f'AeroEngine.action("inspect","0{i}")')
  capture(str(i))
 assert not errors,errors
 assert len(set(posters.values()))==6
 b.close()
(base/'posters.js').write_text('export default '+json.dumps(posters))
