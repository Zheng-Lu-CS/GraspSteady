const fs=require('fs'),zlib=require('zlib');global.window=global;require('../objects.js')
let raw=fs.readFileSync('frames.gz'),d=zlib.gunzipSync(raw)
if(d.length!==465*267*44*4)throw Error(d.length)
let [header,...lines]=fs.readFileSync('../metrics.csv','utf8').trim().split(/\r?\n/),names=header.split(',')
const rows=lines.map((s,i)=>{
 let r=Object.fromEntries(s.split(',').map((v,j)=>[names[j],v===''?null:isNaN(+v)?v:+v]))
 if(objects[r.i].key!==r.key||r.k!==Math.floor(i/2))throw Error(JSON.stringify([i,r.key,objects[r.i].key]))
 return r})
let [h,...rs]=fs.readFileSync('../rewards.csv','utf8').trim().split(/\r?\n/)
const stats=require('./stats.json')
const file=fs.readFileSync('reward.gz'),v=new Int16Array(zlib.gunzipSync(file).buffer)
if(v.length!==310*266*8)throw Error('bad reward shape')
for(let s of rs.slice(0,310)){
 let r=Object.fromEntries(s.split(',').map((x,i)=>[h.split(',')[i],isNaN(+x)?x:+x])),i=r.k*2+(r.mode==='teacher')
 let m=rows[i];if(m.mode!==r.mode||r.last!==m.last||r.held!==m.held)throw Error(i)
 m.audit=r;m.n=stats[r.k].segments
 for(let a=2;a<4;a++){
 let sum=0;for(let t=81;t<=m.last;t++)sum+=v[(i*266+t-1)*8+a]/1000
 if(Math.abs(sum/186-r[a===2?'raw_mean':'safe_mean'])>.00051)throw Error([i,sum/186])}
}
fs.writeFileSync('../data.js','window.M='+JSON.stringify(rows)+';window.payload="'+raw.toString('base64')+'";window.curvePayload="'+fs.readFileSync('curves.gz').toString('base64')+'";window.rewardPayload="'+file.toString('base64')+'";')
