const fs=require('fs')
require('esbuild').buildSync({entryPoints:['main.js'],bundle:true,format:'iife',target:'es2020',outfile:'engine.bundle.js',minify:true,legalComments:'none',banner:{js:'/*!\n'+fs.readFileSync('node_modules/three/LICENSE','utf8')+'*/'}})
