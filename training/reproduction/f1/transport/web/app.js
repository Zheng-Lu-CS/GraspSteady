const $=s=>document.getElementById(s), T=THREE, [links,chain]=rig,views=$('views'), chart=$('plot')
const C=['#8bbdff','#65e1bb','#ffb56b'],titles=['参考目标','固定手型 · PD','Teacher · B 1200'],motion=['竖直抬升','水平搬运','空中旋转','平移 + 旋转','往返变向']
const labels='水瓶 碗 罐子 相机 马克杯 遥控器 手机 易拉罐 抱枕 手枪模型 薯片筒 容器 胶囊瓶 巧克力盒 叠杯 刀具 玩具马 搅拌杯 运动鞋 拼字游戏 桌游盒 游戏玩具 主板包装 翻糖盒 营养品 蜡笔盒 火车玩具 黑碗 坡跟鞋 靴子 墨盒'.split(' ')
const renderer=new T.WebGLRenderer({antialias:true,alpha:true}),cam=new T.PerspectiveCamera(37,1,.001,10)
renderer.setPixelRatio(Math.min(devicePixelRatio,1.6));renderer.setScissorTest(true);views.append(renderer.domElement);cam.up.set(0,0,1)
function geo([v,f]){let g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(v,3));g.setIndex(f);g.computeVertexNormals();return g}
const shapes=robot.map(geo),handMat=new T.MeshStandardMaterial({color:0xd7e1ed,roughness:.52}),center=new T.Vector3()
const panels=C.map((color,i)=>{
 let el=document.createElement('section');views.append(el)
 el.innerHTML='<div class="row spread"><b style="color:'+color+'">'+titles[i]+'</b><em></em></div><footer></footer>'
 let scene=new T.Scene();scene.background=new T.Color(0x203040)
 let sun=new T.DirectionalLight(0xfff6df,2.4);sun.position.set(1,-2,4);let fill=new T.DirectionalLight(0xbbe0ff,1.8);fill.position.set(-2,2,1)
 let grid=new T.GridHelper(3,60,0x617584,0x35495c);grid.rotation.x=Math.PI/2
 let obj=new T.Mesh(undefined,new T.MeshStandardMaterial({color:i?0xff9945:0x70baff,side:T.DoubleSide,roughness:.55}))
 let ghost=new T.Mesh(undefined,new T.MeshBasicMaterial({color:0x93ceff,wireframe:true,transparent:true,opacity:.17,depthWrite:false}))
 let hand=shapes.map(g=>new T.Mesh(g,handMat)),line=new T.Line(new T.BufferGeometry(),new T.LineDashedMaterial({color:0x91d7ff,dashSize:.009,gapSize:.005,depthTest:false,transparent:true,opacity:.86}))
 line.renderOrder=10
 let marker=new T.Mesh(new T.SphereGeometry(.004,10,8),new T.MeshBasicMaterial({color:0x9be0ff,depthTest:false,transparent:true}))
 marker.renderOrder=11
 let group=new T.Group();group.add(obj,...hand,ghost);scene.add(group,line,marker,grid,sun,fill,new T.HemisphereLight(0xe7f6ff,0x978d83,1.85))
 return {el,scene,hand,obj,ghost,line,marker,group}
})
function fk(y){
 let f={[links[0]]:[new T.Vector3(...y),new T.Quaternion().fromArray(y,3).normalize()]}
 for(let [parent,child,p,q,k,axis] of chain){
 let [v,w]=f[parent],r=w.clone().multiply(new T.Quaternion(...q))
 if(k>=0)r.multiply(new T.Quaternion().setFromAxisAngle(new T.Vector3(...axis),y[7+k]))
 f[child]=[new T.Vector3(...p).applyQuaternion(w).add(v),r]}
 return f
}
let rewards,data,curves,tracks,rows,id,kind,frame=0,shown=-1,playing=false,dirty=true,last=0,theta,phi,radius,baseRadius,drag,paths,g,plotData
const get=(k,p)=>M[k*2+p],tag=r=>r.track?2:r.held?1:0,status=['未稳','抓稳','达标']
const tagText=r=>r.last<266?'越界':r.audit.clean?'稳 ≤5':r.held?'稳 >5':status[tag(r)]
const total=(p,j)=>M.filter((r,i)=>i%2===p&&(j==null||r.motion===j)&&r.held).length
const num=(v,d=1)=>v==null?'—':v.toFixed(d)
const phases=[0,57,81,117,237],metrics=[['物体底部高度','mm',36],['腕部位置误差','mm',37],['腕部转角误差','°',38],['物体位置误差','mm',39],['物体转角误差','°',40],['接触手指数量','指',41],['手部最低点','mm',42],['单指峰值接触力','N',43],['腕部线速度','m/s',44],['腕部线加速度','m/s²',45],['腕部角速度','°/s',46],['腕部角加速度','°/s²',47]]
metrics.push(['Teacher 奖励对照','分',48],['最大穿透深度','mm',49],['掌物相对稳定度','',50],['PD 奖励对照','分',51],['Teacher 原奖励构成','分',52])
function reward(p,t,a){return t?rewards[(((id*5+kind)*2+p-1)*266+t-1)*8+a]:0}
const opt=(v,i)=>new Option(v,i)
objects.forEach((o,i)=>$('pick').add(opt(labels[i]+'　'+o.name.replaceAll('_',' '),i)))
motion.forEach((name,j)=>{let b=document.createElement('button');b.textContent=name;b.onclick=()=>load(id,j);$('motions').append(b)})
metrics.forEach(([n,u],i)=>$('metric').add(opt(n+' · '+u,i)))
$('pdall').textContent=total(0)+' / 155';$('ball').textContent=total(1)+' / 155'
function list(){
 let box=$('list');box.replaceChildren()
 for(let i=0;i<31;i++){
  let a=get(5*i+kind,0),b=get(5*i+kind,1)
  if(![true,a.held&&!b.held,b.held&&!b.track,!a.held&&!b.held,a.track&&b.track,b.audit.clean,b.held&&!b.audit.clean][$('filter').selectedIndex])continue
  let btn=document.createElement('button');btn.className=i===id?'picked':'';btn.title=objects[i].model
  btn.innerHTML='<div>'+labels[i]+'<small>'+objects[i].name.replaceAll('_',' ')+'</small></div>'+[a,b].map(r=>'<span class="tag t'+tag(r)+'">'+tagText(r)+'</span>').join('')
  btn.onclick=()=>{load(i,kind);$('summary').scrollIntoView({block:'start'})};box.append(btn)
 }
 if(!box.children.length)box.textContent='当前运动下没有符合条件的构型。'
 $('gridtitle').textContent=motion[kind]+'　抓稳 '+total(0,kind)+' / 31　·　'+total(1,kind)+' / 31'
}
function reset(){theta=.52;phi=.39;radius=baseRadius;dirty=true}
function play(v){playing=v;if(v&&frame>=266)frame=0;$('play').textContent=v?'Ⅱ 暂停':'▶ 播放';dirty=true;last=performance.now()}
function jump(f){frame=Math.max(0,Math.min(266,Math.round(f)));play(false)}
function load(i,j,first=false){
 id=i;kind=j;let k=i*5+j
 rows=[null,get(k,0),get(k,1)]
 tracks=panels.map((_,p)=>Array.from({length:267},(_,t)=>data.subarray(((k*3+p)*267+t)*44,((k*3+p)*267+t+1)*44)))
 let m=rows[1];$('pick').value=i
 ;[...$('motions').children].forEach((b,l)=>b.classList.toggle('on',l===j))
 $('params').textContent=labels[i]+'　/　抬升 '+num(m.height_mm/10)+' cm　'+(m.distance_mm?'平移 '+num(m.distance_mm/10)+' cm　':'')+(m.angle_deg?'旋转 '+num(m.angle_deg)+'°':'')+(j===4?'　单程 × '+m.n:'')
 $('phases').replaceChildren()
 phases.forEach((n,l)=>{let b=document.createElement('button');b.textContent=['准备与接近','闭合','抬升',j?'搬运':'静止','保持'][l];b.style.flex=(phases[l+1]||267)-n;b.onclick=()=>jump(n);$('phases').append(b)})
 g?.dispose();g=geo(objects[i].mesh)
 const tr=tracks[0],points=tr.slice(80).map(y=>new T.Vector3().fromArray(y,29))
 const box=new T.Box3().setFromPoints(points);box.getCenter(center);center.z+=.032
 baseRadius=Math.max(.68,.57+box.getSize(new T.Vector3()).length()*.88)
 panels.forEach(({el,obj,ghost,line,marker},p)=>{
  obj.geometry=ghost.geometry=g
  line.geometry.dispose();line.geometry=new T.BufferGeometry().setFromPoints(points);line.computeLineDistances()
  marker.position.copy(points.at(-1))
  el.querySelector('em').textContent=p?(rows[p].track?'跟踪达标':rows[p].held?'抓稳 · 跟踪超差':rows[p].last<266?'越界终止':rows[p].lift?'抬起后失稳':'未稳'):'刚性参考'
 })
 const values=(r,p)=>['v','a','omega','alpha'].map((s,t)=>{let x=r[(p?'actual_':'ref_')+s];return '<td style="color:'+(x>[.7,3,150,600][t]?'#ff958b':'inherit')+'">'+num(x,t<2?3:1)+'</td>'}).join('')
 $('matrix').innerHTML='<table><tr><th>闭合接缝及后续</th><th>速度 m/s</th><th>加速度 m/s²</th><th>角速度 °/s</th><th>角加速度 °/s²</th><th>腕位差峰值 mm</th><th>腕角差峰值 °</th><th>末帧物体误差</th></tr>'+rows.map((r,p)=>'<tr><td style="color:'+C[p]+'">'+titles[p]+'</td>'+values(r||m,p)+(p?'<td>'+num(r.wrist_mm_max)+'</td><td>'+num(r.wrist_deg_max)+'</td><td>'+(r.last<266?'提前终止':num(r.end_mm)+' mm · '+num(r.end_deg)+'°')+'</td>':'<td>—</td><td>—</td><td>—</td>')+'</tr>').join('')+'</table>'
 $('note').textContent='搬运目标最低离桌 '+num(m.min_trans_mm)+' mm。闭合末帧物体底部 '+num(m.start_floor_mm,2)+' mm。红色标出超出参考筛查阈值的实测峰值。'+(rows[2].hand_full_min_mm<0?' 闭合结束前手部最低点 '+num(rows[2].hand_full_min_mm,2)+' mm。':'')+(rows[2].last<266?' Teacher 在第 '+(rows[2].last+1)+' 帧越界，已截断。':'')
 list();reset();preparePlot();jump(first?159:80);if(!first)play(true)
 history.replaceState(null,'','#'+k)
}
function preparePlot(){
 const [name,unit,index]=metrics[$('metric').selectedIndex]
 const target=index===51?1:2, dual=[48,51,52].includes(index)
 const series=index>=48?[[],...[1,2].map(p=>Array.from({length:rows[dual?target:p].last+1},(_,t)=>reward(dual?target:p,t,index===52?p-1:dual?p+1:index-45)))]:tracks.map((tr,p)=>!p&&index!==36&&index<44?[]:tr.slice(0,(rows[p]?.last??266)+1-([45,47].includes(index)?1:0)).map((y,t)=>index<44?y[index]:curves[(((id*5+kind)*3+p)*267+t)*4+index-44]))
 const vals=series.flat(),lo=Math.min(0,...vals),limit=({36:30,44:.7,45:3,46:150,47:600,49:5})[index],hi=Math.max(limit?limit*1.08:1,...vals)
 plotData={names:dual?(index===52?['','进度','稳定']:['','原版','修正']):null,series,unit,lo,hi,limit};dirty=true
}
function plot(j){
 const {series,unit,lo,hi,limit}=plotData,w=chart.clientWidth,h=chart.clientHeight,c=chart.getContext('2d')
 if(chart.width!==w*2||chart.height!==h*2){chart.width=w*2;chart.height=h*2}
 c.setTransform(2,0,0,2,0,0);c.clearRect(0,0,w,h)
 const X=t=>44+(w-55)*t/266,Y=v=>h-17-(h-32)*(v-lo)/(hi-lo)
 c.font='11px system-ui';c.strokeStyle='#35465a';c.fillStyle='#a4b5c7'
 for(let y of [lo,(lo+hi)/2,hi]){c.beginPath();c.moveTo(44,Y(y));c.lineTo(w-11,Y(y));c.stroke();c.fillText(num(y,hi-lo<10?1:0),2,Y(y)+4)}
 for(let t of [...phases,266]){c.fillText(t,X(t)-9,h-2);c.fillRect(X(t),8,.4,h-25)}
 if(limit){c.setLineDash([4,4]);c.strokeStyle='#829ab0';c.beginPath();c.moveTo(44,Y(limit));c.lineTo(w-11,Y(limit));c.stroke();c.setLineDash([])}
 c.fillStyle='#ddeaff';c.fillRect(X(j),6,1,h-20)
 $('values').innerHTML=series.map((a,p)=>{
  if(!a.length)return ''
  c.strokeStyle=c.fillStyle=C[p];c.lineWidth=1.7;c.beginPath();a.forEach((y,t)=>c.lineTo(X(t),Y(y)));c.stroke()
  if(a[j]!=null){c.beginPath();c.arc(X(j),Y(a[j]),3,0,7);c.fill()}
  return '<span style="color:'+C[p]+'">'+(plotData.names||['参考','PD','Teacher'])[p]+' '+(a[j]==null?'终止':num(a[j],unit==='指'?0:unit.startsWith('m/')?3:1)+' '+unit)+'</span>'
 }).join('　')
}
function draw(j){
 dirty=false;shown=j
 $('clock').textContent='F'+String(j).padStart(3,'0')+' / 266　'+(j/30).toFixed(2)+' s';$('seek').value=j
 ;[...$('phases').children].forEach((b,i)=>b.classList.toggle('active',j>=phases[i]&&j<(phases[i+1]||267)))
 cam.position.set(Math.sin(theta)*Math.cos(phi),-Math.cos(theta)*Math.cos(phi),Math.sin(phi)).multiplyScalar(radius).add(center);cam.lookAt(center)
 panels.forEach(({scene,hand,obj,el,line,marker,ghost,group},p)=>{
 let y=tracks[p][j],ref=tracks[0][j],f=fk(y),alive=!p||rows[p].last>=j
 group.visible=alive;line.visible=marker.visible=$('path').checked;ghost.visible=!!p&&$('ghost').checked
 hand.forEach((m,k)=>{let [v,q]=f[links[k]];m.position.copy(v);m.quaternion.copy(q)})
 obj.position.fromArray(y,29);obj.quaternion.fromArray(y,32).normalize()
 ghost.position.fromArray(ref,29);ghost.quaternion.fromArray(ref,32).normalize()
 const w=el.offsetWidth,h=el.offsetHeight,x=el.offsetLeft,b=views.clientHeight-el.offsetTop-h
 cam.aspect=w/h;cam.zoom=Math.min(1.1,cam.aspect*1.18);cam.updateProjectionMatrix()
 renderer.setViewport(x,b,w,h);renderer.setScissor(x,b,w,h);renderer.render(scene,cam)
 el.querySelector('footer').innerHTML=alive?'<span>离桌 '+num(y[36])+' mm</span><span>'+(p?'物体偏差 '+num(y[39])+' mm · '+num(y[40])+'°':'蓝线为目标轨迹')+'</span>':'第 '+(rows[p].last+1)+' 帧越界 · 回放已终止'
 });plot(j)
 $('audit').innerHTML=[1,2].map(p=>{
 let a=rows[p].audit,alive=j&&j<=a.last
 return '<div><b style="color:'+C[p]+'">'+titles[p]+'</b>　'+(alive?'原 '+num(reward(p,j,2),2)+' → 修正 '+num(reward(p,j,3),2)+'　穿透 <b style="color:'+(reward(p,j,4)>5?'#ff958b':'inherit')+'">'+num(reward(p,j,4))+' mm</b>　'+(reward(p,j,6)?'有支撑信号':'未达 0.5 N'):j?'已终止':'初始帧')+'<br><small>抬升起均分 '+num(a.raw_mean,2)+' → '+num(a.safe_mean,2)+'　闭合起峰值 '+num(a.peak_mm)+' mm · 超 5 mm 共 '+a.deep_frames+' 帧</small></div>'
 }).join('')
}
function tick(t){
 requestAnimationFrame(tick)
 if(!tracks)return
 if(playing){frame+=Math.min(.10,Math.max(0,(t-last)/1000))*30*+$('speed').value;if(frame>=267){if($('loop').checked)frame=0;else jump(266)}}
 last=t;let j=Math.floor(frame);if(dirty||shown!==j)draw(j)
}
function resize(){renderer.setSize(views.clientWidth,views.clientHeight);dirty=true}
new ResizeObserver(resize).observe(views);resize()
views.onpointerdown=e=>{drag=[e.clientX,e.clientY];views.setPointerCapture(e.pointerId)}
views.onpointermove=e=>{if(!drag)return;theta-=(e.clientX-drag[0])*.01;phi=Math.max(-1.4,Math.min(1.5,phi+(e.clientY-drag[1])*.01));drag=[e.clientX,e.clientY];dirty=true}
views.onlostpointercapture=views.onpointerup=()=>drag=null
views.addEventListener('wheel',e=>{e.preventDefault();radius=Math.min(2.8,Math.max(.18,radius*Math.exp(e.deltaY*.001)));dirty=true},{passive:false})
$('pick').onchange=()=>load(+$('pick').value,kind);$('filter').onchange=list
$('play').onclick=()=>play(!playing);$('prev').onclick=()=>jump(Math.floor(frame)-1);$('next').onclick=()=>jump(Math.floor(frame)+1)
$('seek').oninput=()=>jump(+$('seek').value);$('metric').onchange=preparePlot
$('camera').onclick=views.ondblclick=reset;$('path').onchange=$('ghost').onchange=()=>dirty=true
function seek(e){jump((e.clientX-chart.getBoundingClientRect().left-44)*266/(chart.clientWidth-55))}
chart.onpointerdown=e=>{chart.setPointerCapture(e.pointerId);seek(e)};chart.onpointermove=e=>{if(chart.hasPointerCapture(e.pointerId))seek(e)}
document.onkeydown=e=>{if(e.target.tagName==='SELECT')return;if([' ','ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();if(e.key===' ')play(!playing);else jump(Math.floor(frame)+(e.key==='ArrowRight'?1:-1))}}
$('demos').onclick=e=>{
 if(!e.target.dataset.demo)return
 const [k,f,m]=e.target.dataset.demo.split(',').map(Number)
 $('metric').selectedIndex=m;$('filter').selectedIndex=0
 load(Math.floor(k/5),k%5,true);jump(f);$('summary').scrollIntoView({block:'start'})
}
async function init(){
 const rb=await new Response(new Blob([Uint8Array.from(atob(rewardPayload),c=>c.charCodeAt(0))]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
 rewards=Float32Array.from(new Int16Array(rb),(v,i)=>v/[1000,1000,1000,1000,100,1000,1,1000][i%8])
 $('metric').selectedIndex=12
 const bytes=Uint8Array.from(atob(payload),c=>c.charCodeAt(0))
 const buf=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
 const cbuf=await new Response(new Blob([Uint8Array.from(atob(curvePayload),c=>c.charCodeAt(0))]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
 curves=Float32Array.from(new Int32Array(cbuf),(v,i)=>v/[10000,1000,100,10][i%4])
 if(curves.length!==465*267*4)throw Error('曲线长度不匹配')
 const ints=new Int32Array(buf);data=new Float32Array(ints.length)
 if(data.length!==465*267*44)throw Error('数据长度不匹配')
 for(let i=0;i<ints.length;i++){
  let k=i%44;if(Math.floor(i/44)%267)ints[i]+=ints[i-44]
  data[i]=ints[i]/(k>=36?10:k>=7&&k<29?5000:100000)
 }
 const k=/^#\d+$/.test(location.hash)&&+location.hash.slice(1)<155?+location.hash.slice(1):113
 $('loading').hidden=true;load(Math.floor(k/5),k%5,true);requestAnimationFrame(tick)
}
init().catch(err=>{$('loading').hidden=false;$('loading').textContent='读取失败，请使用新版 Chrome 或 Safari 打开。'+err;console.error(err)})
