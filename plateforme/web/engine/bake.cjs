const fs=require('fs'),exec=require('child_process').execFileSync
async function bake(){
 const model=await import('./model.js'),geometry=model.build()
 const list=[]
 let count=0
 for(const g of geometry){
  if(!g.attributes.position.array.every(Number.isFinite))throw Error("Nonfinite geometry")
  list.push(new Uint32Array([g.attributes.position.count,g.index.count/3]),g.attributes.position.array,g.attributes.normal.array,new Uint32Array(g.index.array))
  count+=g.attributes.position.count
 }
 fs.writeFileSync('model.bin',Buffer.concat(list.map(b=>Buffer.from(b.buffer))))
 exec('./bake',[process.argv[2]||'64'],{stdio:'inherit'})
 const result=fs.readFileSync('ao.bin')
 if(result.length!==count)throw new Error('incomplete bake')
 fs.writeFileSync('occlusion.js','export default "'+result.toString('base64')+'"')
}
bake()
