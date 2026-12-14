const assert=require('node:assert/strict')
const L=Function(require('node:fs').readFileSync(__dirname+'/index.html','utf8').split('<script>')[1].split('// VIEW')[0]+';return Loop')()
const {group,I,A,B,mul,inv,id,encode,product,measure}=L
assert.equal(group.length,24)
const audit=L.localAudit()
console.table(audit)
assert.deepEqual(audit.map(i=>i.best),[.5,.5,.5,.5,.5,.5,1])
let seed=132764
const rand=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296)
const gaussian=()=>Math.sqrt(-2*Math.log(1-rand()))*Math.cos(2*Math.PI*rand())
let hits={},minimum=1,early=0,mag=0
function score(label,z,word){
 const guess=z < -1e-10?'AB':'BA'
 hits[label]=(hits[label]||0)+Number(guess===word)
}
for(const p of group)for(const q of group){
 let traces=[]
 for(const word of ['AB','BA']){
   const state=encode(word,p,q)
   const z=measure(state)
   const h=product(state)
   assert.deepEqual(h,word==='AB'?mul(B,A):mul(A,B))
   minimum=Math.min(minimum,Math.abs(z))
   score('signed Z',z,word)
   score('all matrices',h[0]===-3?-1:1,word)
   const known=mul(state[0],inv(p))
   score('before + after gate 1',known[0]===-3?-1:1,word)
   score('commuting writes',measure(encode(word,p,q,true)),word)
   for(let cut=0;cut<3;cut++)score('cut '+(cut+1),measure(state,{cut}),word)
   for(const sigma of [.1,.5,1])score('noise '+sigma,measure(state,{},()=>sigma*gaussian()),word)
   const w=L.wave(state),a=[]
   for(let i=1;i<=200;i++){
     w.step()
     if(i<86)early=Math.max(early,Math.abs(w.x[2]))
     a.push(Math.hypot(...w.x.slice(0,3)))
   }
   traces.push(a)
 }
 traces[0].forEach((v,i)=>mag=Math.max(mag,Math.abs(v-traces[1][i])))
}
assert.equal(hits['signed Z'],1152)
assert.equal(hits['before + after gate 1'],1152)
for(let k of ['commuting writes','cut 1','cut 2','cut 3'])assert.equal(hits[k],576)
assert(mag<1e-10&&early<1e-10)
console.table(hits)
console.log({minimum,early,mag})
// Count all reciprocal readout signatures using three separate launches.
const signatures=new Set(),words=new Set(),balanced=new Set()
for(const h of group){
 const s=[I,I,h],r=[I,I,inv(h)]
 const out=[]
 for(let axis=0;axis<3;axis++){
   const w=L.wave(s,{axis}),rev=L.wave(r,{axis})
   for(let t=1;t<=260;t++){
     w.step();rev.step()
     for(let j=0;j<3;j++)assert(Math.abs(w.x[j]-rev.x[j])<1e-10)
     if(t===120)out.push(...Array.from(w.x.slice(0,3),v=>Math.round(10000*v)))
   }
 }
 signatures.add(out.join(','))
}
for(let n=0;n<4096;n++){
 const word=n.toString(2).padStart(12,'0').replaceAll('0','A').replaceAll('1','B')
 if(word.split('A').length!==7)continue
 const h=product(encode(word,I,I))
 words.add(id(h));balanced.add(Math.min(id(h),id(inv(h))))
}
console.log({signatures:signatures.size,balancedProducts:words.size,balancedReciprocal:balanced.size})
assert.equal(signatures.size,17)
const Lab=Function(require('node:fs').readFileSync(__dirname+'/index.html','utf8').split('<script>')[1].split('// VIEW')[0]+';return Lab')()
const bank=group.map(g=>[false,true].map(t=>Lab.scan([I,I,g],t).v))
const hashes=bank.map(pair=>pair.map(v=>v.map(x=>Math.round(x*1e8)).join('/')))
assert.equal(new Set(hashes.map(h=>h[0])).size,17)
assert.equal(new Set(hashes.map(h=>h.join(','))).size,24)
let margin=Infinity
for(let i=0;i<24;i++)for(let j=0;j<i;j++)
 margin=Math.min(margin,Lab.dist(bank[i].flat(),bank[j].flat()))
console.log('Two-probe minimum separation',margin)
for(const pair of [0,1])for(const twist of [false,true]){
 const refs=Lab.templates(pair,twist)
 console.log({pair,twist,refs})
 for(const [i,word] of Lab.words[pair].entries()){
   const state=encode(word,A,B),r=Lab.scan(state,twist)
   assert.equal(Lab.decide(r.v,refs),pair===1&&!twist?-1:i)
 }
}
assert.equal(words.size,12)
assert.equal(balanced.size,8)
for(const pair of [0,1]){
 const ref=[false,true].map(t=>Lab.templates(pair,t))
 for(const p of group)for(const q of group)for(const [i,word] of Lab.words[pair].entries()){
   const state=encode(word,p,q)
   for(const t of [0,1]){
     const v=Lab.scan(state,Boolean(t)).v
     assert.equal(Lab.decide(v,ref[t]),pair===1&&!t?-1:i)
   }
 }
}
console.log('Interactive readout verified for both history pairs and probes across 576 initializations.')
