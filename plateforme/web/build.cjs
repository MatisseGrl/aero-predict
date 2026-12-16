'use strict';
const fs=require('node:fs');
process.chdir(__dirname);
const read=file=>fs.readFileSync(file,'utf8');
const dep='node_modules/';
if(!fs.existsSync(dep+'lucide-static'))throw Error('Dépendances absentes. Exécutez npm ci avant node build.cjs.');
const required=['public.html','public.css','enterprise.css','operations.css','common.js','actions.js','present.js','enterprise.js','assets.json','land.json','engine/engine.bundle.js'];
for(const name of required){
 if(!fs.existsSync(name)||fs.statSync(name).size===0)throw Error('Composant manquant ou vide : '+name);
}
const data=require('./assets.json');
data.land=require('./land.json');
// Original turbine mark, shared by the public and professional views.
data.icons={fan:'<g stroke="none" fill="currentColor">'+Array.from({length:14},(_,i)=>'<path transform="rotate('+i*360/14+' 12 12)" d="M12.25 8.6Q13.7 4.1 16.9 1.65Q15 .82 13 .61Q11.4 4.6 11.6 8.6Z"/>').join('')+'<circle cx="12" cy="12" r="2.55"/></g>'};
const enterprise=read('enterprise.js');
function useIcon(name){
 const path=dep+'lucide-static/icons/'+name+'.svg';
 if(!fs.existsSync(path))return;
 return data.icons[name]??=read(path).match(/<svg[^>]*>([\s\S]*)<\/svg>/)[1].trim();
}
for(const [_,name] of enterprise.matchAll(/['"]([a-z0-9-]+)['"]/g))useIcon(name);
const body=read('public.html').replace(/\{\{([\w-]+)\|(\d+)\}\}/g,(_,name,size)=>{
 const shape=useIcon(name);
 if(!shape)throw Error('Missing icon '+name);
 return '<svg aria-hidden="true" width="'+size+'" height="'+size+'" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'+shape+'</svg>';
});
function font(name,file,weight){
 return '@font-face{font-family:"'+name+'";font-weight:'+weight+';font-style:normal;font-display:swap;src:url(data:font/woff2;base64,'+fs.readFileSync(dep+file).toString('base64')+') format("woff2")}';
}
const styles=[
 font('Inter','@fontsource-variable/inter/files/inter-latin-wght-normal.woff2','100 900'),
 font('IBM Plex Mono','@fontsource/ibm-plex-mono/files/ibm-plex-mono-latin-500-normal.woff2','500'),
 read('public.css'),read('enterprise.css'),read('operations.css')].join('\n');
const engine=read('engine/engine.bundle.js');
const scripts=['window.AP='+JSON.stringify(data)+';\ndocument.querySelectorAll("img[data-photo]").forEach(el=>el.src=AP.images[el.dataset.photo]);',
 read(dep+'d3/dist/d3.min.js'),read('common.js'),read('actions.js'),read('present.js'),enterprise,engine]
 .map(js=>'<script>\n'+js.replaceAll(/<\/script/gi,'<\\/script')+'\n</script>').join('\n');
const licences=['lucide-static','d3','@fontsource-variable/inter','@fontsource/ibm-plex-mono'].map(pkg=>pkg+'\n'+read(dep+pkg+'/LICENSE'));
licences.push(`Three.js\nThe MIT License

Copyright © 2010-2025 three.js authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
`);
const notice='<!--\n'+licences.join('\n').replaceAll('-->', '-- >')+'\n-->';
const file='index.html';
fs.writeFileSync(file,'<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"><meta name="color-scheme" content="light"><title>Aero Predict</title><link rel="icon" href="data:,"><style>\n'+styles+'</style></head><body>'+body+scripts+notice+'</body></html>');
console.log(file,fs.statSync(file).size,'bytes,','3D:',!!engine,'operations:',!!read('operations.css'));
