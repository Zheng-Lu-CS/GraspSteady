const $=id=>document.getElementById(id), T=THREE,[links,chain]=rig,S=window.report.cases
function geo([v,f]){let g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(v,3));g.setIndex(f);g.computeVertexNormals();return g}
const shapes=robot.map(geo),handMat=new T.MeshStandardMaterial({color:0xd9e4ed,roughness:.5}),fruit=new T.MeshStandardMaterial({color:0xf6a242,side:T.DoubleSide,roughness:.55})
function fk(y){
 let f={[links[0]]:[new T.Vector3(...y),new T.Quaternion().fromArray(y,3).normalize()]}
 for(let [parent,child,p,q,k,axis] of chain){
 let [v,w]=f[parent],r=w.clone().multiply(new T.Quaternion(...q))
 if(k>=0)r.multiply(new T.Quaternion().setFromAxisAngle(new T.Vector3(...axis),y[7+k]))
 f[child]=[new T.Vector3(...p).applyQuaternion(w).add(v),r]}
 return f
}
const labels=['抓稳','抬起后未稳持','未有效抬起'],colors=['#68e6bf','#ffbb78','#ff9094'],names={shampoo:'洗发水瓶',toiletpaper:'卷纸',mist_wipe:'湿巾盒',gun:'手枪模型',pistol:'手枪模型',eraser:'橡皮',thumbtack:'图钉',gd_jar_poisson:'罐子',phillips_colon_health_probiotic:'益生菌瓶',seagate_archive_hdd_8_tb_internal_hard_drive_sata_6gbs_35:'硬盘',wilton_pearlized_sugar_sprinkles_525_oz:'糖粒罐',bottle:'瓶子',mug:'马克杯',jar:'罐子',camera:'相机',cellphone:'手机',bowl:'碗',kit:'工具包',can:'易拉罐',remote:'遥控器',lock:'锁',ball:'球',pencil:'铅笔',hammer:'锤子',book:'书',vase:'花瓶',toyfigure:'玩偶',battery:'电池',bird:'鸟',sodacan:'饮料罐',headphones:'耳机',computermouse:'鼠标',calculator:'计算器',piano:'钢琴',rubikscube:'魔方'}
const name=x=>names[x.obj.toLowerCase()]||x.obj.replaceAll('_',' '),id=x=>'#'+('000'+x.id).slice(-4),gr=x=>x.grasp.replace(/^\d+_/,'').replaceAll('_',' ')
const report=window.report,groups=['新增抓稳','丢失抓稳','都抓稳','都未抓稳'],motion=['竖直','平移','旋转','组合','往返'],hues=['#f5c378','#70e5d2']
$('stats').innerHTML=['抓起率','物理有效抓稳率','抓起后保持率'].map((k,i)=>{
 let [x,y]=report.rate[i],d=y-x
 return '<div class="stat"><small>'+k+'</small><b>'+x.toFixed(1)+'% → '+y.toFixed(1)+'%<em class="'+(d>0?'pos':'neg')+'">'+(d>0?'+':'')+d.toFixed(1)+' 点</em></b></div>'
}).join('')
$('foot').innerHTML='统计来自 256 个构型 × 5 种腕部运动 × 2 个评测种子，共 2560 对。新增抓稳 '+report.gain+' 对，丢失抓稳 '+report.loss+' 对。页面选取 '+S.length+' 对案例展示，含改善和退化，不能按展示比例估计成功率。<br>两侧使用同一初始场景、外部腕部参考及随机参数，取消额外质心偏移。按实测掌位姿和关节角重建，无网页端平滑。物体外观网格有简化，穿透以仿真读数为准。<details><summary>判定口径和实验记录</summary>抓起要求 F81–116 中至少 3 帧物体底部离桌 ≥30 mm 且存在手指接触（&gt;0.01 N）。抓稳要求末 30 帧高度均达标，至少 27 帧有接触，F57 起控制帧末手物穿透不超过 5 mm。保持率为已抓起样本中的有效抓稳比例。当前接触指数用 0.5 N 阈值。<br>1229_s2_nominal_com_smoke · B1200 → Teacher 200 · 单条训练种子链，非未见物体测试。</details>'
let a,filtered,frame=0,shown=-1,last=0,playing=true,dirty=true,drag=null,theta=.65,phi=.35,radius=.63,follow=true
function panel(i){
 let el=document.createElement('div');el.className='panel';el.style.setProperty('--hue',hues[i]);$('pair').append(el)
 el.innerHTML='<div class="top"><b>'+(i?'训练后 · Stage 2 / 200':'训练前 · B1200')+'</b><span class="tag" id="tag'+i+'"></span></div><div class="view"></div><div class="read" id="read'+i+'"></div>'
 let view=el.querySelector('.view')
const renderer=new T.WebGLRenderer({antialias:true}),cam=new T.PerspectiveCamera(36,1,.002,8)
renderer.setPixelRatio(Math.min(devicePixelRatio,1.7));view.append(renderer.domElement);cam.up.set(0,0,1)
 let scene=new T.Scene();scene.background=new T.Color(0x182838)
 let lamp=new T.DirectionalLight(0xfff6df,2.2);lamp.position.set(1,-2,4);let fill=new T.DirectionalLight(0xbbe0ff,1.5);fill.position.set(-2,2,1)
 let grid=new T.GridHelper(2,40,0x56767a,0x354d5c);grid.rotation.x=Math.PI/2
 let obj=new T.Mesh(undefined,fruit),hand=shapes.map(g=>new T.Mesh(g,handMat));scene.add(...hand,obj,grid,lamp,fill,new T.HemisphereLight(0xe7f6ff,0x978d83,1.85))
 view.onpointerdown=e=>{view.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY]}
 view.onpointermove=e=>{if(!drag)return;theta-=(e.clientX-drag[0])*.01;phi=Math.max(-1.35,Math.min(1.5,phi+(e.clientY-drag[1])*.01));drag=[e.clientX,e.clientY];dirty=true}
 view.onpointerup=view.onpointercancel=()=>drag=null
 view.onwheel=e=>{e.preventDefault();radius=Math.min(2,Math.max(.22,radius*Math.exp(.001*e.deltaY)));dirty=true}
 new ResizeObserver(()=>{renderer.setSize(view.clientWidth,view.clientHeight,false);cam.aspect=view.clientWidth/view.clientHeight;cam.zoom=Math.min(1.1,cam.aspect*1.2);cam.updateProjectionMatrix();dirty=true}).observe(view)
 return {renderer,scene,cam,hand,obj,grid}
}
const panels=[panel(0),panel(1)],graph=$('graph'),ctx=graph.getContext('2d')
function load(x){
 a=x;frame=0;shown=-1;reset();play()
 $('case').value=S.indexOf(x)
 $('meta').textContent=[groups[a.group],id(a)+' '+name(a),gr(a),motion[a.motion],a.mass+' g','延迟 '+a.delay+' 帧','种子 '+a.seed,'场景 '+a.slot].join('　·　')
 panels.forEach(({obj,grid},i)=>{
  let d=x.d[i],v=Array(36).fill(0)
  d.track=d.x.map(r=>r.map((n,j)=>(v[j]+=n)/(j>=7&&j<29?1e4:1e5)))
  obj.geometry.dispose();obj.geometry=geo([a.mesh[0].map(n=>n/1e4),a.mesh[1]])
  let s=$('tag'+i);s.textContent=d.held&&!d.clean?'保持但深穿':labels[d.cat]+(Math.max(...d.p)>50?' · 深穿':'');s.style.color=colors[d.cat]
  grid.position.fromArray(d.track[0],29);grid.position.z=0
 })
}
function filter(){
 let f=$('filter').value;filtered=S.filter(x=>f==='all'||x.group===+f)
 $('case').replaceChildren(...filtered.map((x,j)=>new Option((j+1)+' / '+filtered.length+'　'+name(x)+' · '+motion[x.motion]+'　'+id(x),S.indexOf(x))))
 if(filtered.length)load(filtered[0])
}
function step(n){load(filtered[(filtered.indexOf(a)+n+filtered.length)%filtered.length])}
function reset(){theta=.62;phi=.37;radius=.83;dirty=true}
function pause(){playing=false;$('play').textContent='播放'}
function play(){if(frame>=266)frame=0;playing=true;last=performance.now();$('play').textContent='暂停'}
function jump(n){pause();frame=Math.max(0,Math.min(266,Math.round(n)));dirty=true}
$('play').onclick=()=>playing?pause():play();$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1)
$('filter').onchange=filter;$('case').onchange=e=>load(S[+e.target.value]);$('angle').onclick=()=>{theta+=Math.PI/2;dirty=true}
$('start').onclick=()=>{frame=0;play()};$('reset').onclick=reset;$('follow').onclick=()=>{$('follow').classList.toggle('on',follow=!follow);dirty=true}
$('seek').oninput=e=>jump(+e.target.value)
document.querySelectorAll('[data-f]').forEach(b=>b.onclick=()=>jump(+b.dataset.f))
onkeydown=e=>{if(e.target.tagName==='SELECT')return;if(['ArrowRight','ArrowLeft',' '].includes(e.key)){e.preventDefault();if(e.key===' ')$('play').click();else jump(Math.floor(frame)+(e.key==='ArrowRight'?1:-1))}}
const X=t=>30+(graph.clientWidth-35)*t/266
graph.onclick=e=>jump((e.offsetX-30)*266/(graph.clientWidth-35))
function plot(j){
 let w=graph.clientWidth,top=Math.max(100,Math.ceil(Math.max(...a.d.flatMap(z=>z.h))/50)*50),Y=h=>83-Math.min(1,Math.max(h,0)/top)*60
 if(graph.width!==w*2){graph.width=w*2;graph.height=180}
 ctx.setTransform(2,0,0,2,0,0);ctx.clearRect(0,0,w,90);ctx.font='11px system-ui';ctx.textAlign='center'
 for(let [u,v,k] of [[0,56,'接近'],[56,80,'闭合'],[80,116,'抬升'],[116,236,'搬运'],[236,266,'保持']]){
  ctx.fillStyle=u===56||u===116?'#233744':'#192d3b';ctx.fillRect(X(u),19,X(v)-X(u),66);ctx.fillStyle='#9eb4c6';ctx.fillText(k,X((u+v)/2),13)
 }
 ctx.fillText(top,13,28);ctx.fillText(30,13,Y(30));ctx.strokeStyle='#687e90';ctx.setLineDash([4,5]);ctx.beginPath();ctx.moveTo(30,Y(30));ctx.lineTo(w,Y(30));ctx.stroke();ctx.setLineDash([])
 a.d.forEach((d,i)=>{ctx.beginPath();ctx.strokeStyle=hues[i];ctx.lineWidth=2;d.h.forEach((h,t)=>ctx.lineTo(X(t+1),Y(h)));ctx.stroke()})
 ctx.fillStyle='white';ctx.fillRect(X(j)-1,18,2,68)
}
function draw(j){
 let center=new T.Vector3().fromArray(a.d[0].track[0],29);center.z+=.17
 if(follow){center.set(0,0,0);for(let d of a.d)center.addScaledVector(new T.Vector3().fromArray(d.track[j]),.5);center.z-=.055}
 panels.forEach(({obj,hand,cam,renderer,scene},i)=>{
  let d=a.d[i],y=d.track[j],f=fk(y)
  hand.forEach((m,k)=>{let [v,q]=f[links[k]];m.position.copy(v);m.quaternion.copy(q)})
  obj.position.fromArray(y,29);obj.quaternion.fromArray(y,32).normalize()
  cam.position.set(Math.sin(theta)*Math.cos(phi),-Math.cos(theta)*Math.cos(phi),Math.sin(phi)).multiplyScalar(follow?radius:radius*1.75).add(center);cam.lookAt(center);renderer.render(scene,cam)
  $('read'+i).innerHTML=j?'<span>离桌 <strong>'+d.h[j-1]+' mm</strong></span><span>接触 '+d.f[j-1]+' 指</span><span>动作超界 '+d.s[j-1]+'/22</span><span class="'+(d.p[j-1]>50?'neg':'')+'">穿透 '+(d.p[j-1]/10).toFixed(1)+' mm</span>':'初始状态'
 })
 $('time').textContent='F'+j+' / 266 · '+(j/30).toFixed(2)+' s'
 $('phase').textContent=j<=56?'接近':j<=80?'闭合':j<=116?'抬升':j<=236?'搬运':'保持'
 $('seek').value=j;shown=j;dirty=false;plot(j)
}
function tick(now){
 if(playing){frame+=Math.max(0,Math.min(.15,(now-last)/1000))*30*(+$('speed').value);if(frame>296)frame=0}
 last=now;let j=Math.min(266,Math.floor(frame));if(j!==shown||dirty)draw(j);requestAnimationFrame(tick)
}
filter();requestAnimationFrame(tick)
