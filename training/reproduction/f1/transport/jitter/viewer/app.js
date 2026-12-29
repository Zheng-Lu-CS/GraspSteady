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
const labels=['抓稳','抬起后未稳持','未有效抬起'],colors=['#68e6bf','#ffbb78','#ff9094'],names={filecabinet:'文件柜',tableclock:'座钟',airplane:'飞机',videogameconsole:'游戏机',candle:'蜡烛',gd_toilet_paper_poisson:'卷纸',horse:'马模型',perricone_md_firming_neck_therapy:'颈霜',brother_lc_1053pks_ink_cartridge_cyanmagentayellow:'墨盒',stapler:'订书机',elephant:'大象模型',personstanding:'人形模型',mens_santa_cruz_thong_in_chocolate:'拖鞋',shampoo:'洗发水瓶',toiletpaper:'卷纸',mist_wipe:'湿巾盒',gun:'手枪模型',pistol:'手枪模型',eraser:'橡皮',thumbtack:'图钉',gd_jar_poisson:'罐子',phillips_colon_health_probiotic:'益生菌瓶',seagate_archive_hdd_8_tb_internal_hard_drive_sata_6gbs_35:'硬盘',wilton_pearlized_sugar_sprinkles_525_oz:'糖粒罐',bottle:'瓶子',mug:'马克杯',jar:'罐子',camera:'相机',cellphone:'手机',bowl:'碗',kit:'工具包',can:'易拉罐',remote:'遥控器',lock:'锁',ball:'球',pencil:'铅笔',hammer:'锤子',book:'书',vase:'花瓶',toyfigure:'玩偶',battery:'电池',bird:'鸟',sodacan:'饮料罐',headphones:'耳机',computermouse:'鼠标',calculator:'计算器',piano:'钢琴',rubikscube:'魔方'}
const name=x=>names[x.obj.toLowerCase()]||x.obj.replaceAll('_',' '),id=x=>'#'+('000'+x.id).slice(-4),gr=x=>x.grasp.replace(/^\d+_/,'').replaceAll('_',' ')
const report=window.report,groups=['C 新增抓稳','C 丢失抓稳','B、C 都抓稳','B、C 都未抓稳'],motion=['竖直','平移','旋转','组合','往返'],hues=['#99b4ff','#ffbe74','#63efd0']
const modelNames=['A · 原版','B · 修复控制链','C · 修复控制链 + 抖动惩罚']
$('stats').innerHTML=report.rate.map((r,i)=>'<div class="stat" style="--col:'+hues[i]+'"><b>'+modelNames[i]+'</b><div>'+['抓起','有效抓稳','拇指抖动','其余四指'].map((k,j)=>'<small>'+k+'<strong>'+(j<2?r[j].toFixed(1)+'%':r[j+1].toFixed(2)+'°')+'</strong></small>').join('')+'</div></div>').join('')
report.names.forEach((n,i)=>$('joint').add(new Option(n.replace('right_','').replace('thumb','拇指').replace('index','食指').replace('middle','中指').replace('ring','无名指').replace('pinky','小指')+' · 角度 °',i)))
$('joint').value=4;$('joint').onchange=()=>{dirty=true;$('diff').disabled=+$('joint').value<0;$('diff').classList.remove('on')}
$('diff').onclick=()=>{$('diff').classList.toggle('on');dirty=true}
$('foot').innerHTML='高强度评测 · 256 个构型 × 5 种运动 × 2 个种子。相对 B，C 新增抓稳 '+report.gain+' 对、丢失 '+report.loss+' 对。回放选择 '+S.length+' 组三方同场景样本，包含原先关注的案例及正反例。每组均由 B1200 进行 200 轮训练，保留资产原质心。<br>抖动为 F127–236 实际关节角的 5–15 Hz 均方根振幅，单位为度，越低越稳。仅统计三组均跑完整程的 '+report.count+' 对。图中为 30 Hz 实测角，未平滑。可切换 22 个关节或离桌高度。曲线图例显示当前关节的搬运期高频振幅。二阶差分显示连续两步角度变化之差，前两帧无值。<details><summary>评测口径</summary>抓起要求 F81–116 内至少 3 帧离桌 ≥30 mm 且有手指接触。有效抓稳要求末 30 帧持续达到高度、至少 27 帧有接触且 F57 起控制帧末穿透 ≤5 mm。接触阈值 0.01 N，面板指示为 0.5 N。外观简化，穿透按仿真记录。不同算法产生的物理状态可从接触前开始分化。</details>'
let a,filtered,frame=0,shown=-1,last=0,playing=true,dirty=true,drag=null,theta=.65,phi=.35,radius=.63,follow=true
function panel(i){
 let el=document.createElement('div');el.className='panel';el.style.setProperty('--hue',hues[i]);$('pair').append(el)
 el.innerHTML='<div class="top"><b>'+modelNames[i]+'</b><span class="tag" id="tag'+i+'"></span></div><div class="view"></div><div class="read" id="read'+i+'"></div>'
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
const panels=[panel(0),panel(1),panel(2)],graph=$('graph'),ctx=graph.getContext('2d')
function load(x){
 a=x;frame=0;
 if(a.id===2514)$('joint').value=4;else if(a.id===1500)$('joint').value=0;else if(a.id===2087||a.id===366)$('joint').value=2;$('diff').disabled=+$('joint').value<0;shown=-1;reset();play()
 $('case').value=S.indexOf(x)
 $('meta').textContent=[groups[a.group],id(a)+' '+name(a),gr(a),motion[a.motion],a.mass+' g','延迟 '+a.delay+' 帧','种子 '+a.seed,'场景 '+a.slot].join('　·　')
 panels.forEach(({obj,grid},i)=>{
  let d=x.d[i],v=Array(36).fill(0)
  d.track=d.x.map(r=>r.map((n,j)=>(v[j]+=n)/(j>=7&&j<29?1e4:1e5)))
  obj.geometry.dispose();obj.geometry=geo([a.mesh[0].map(n=>n/1e4),a.mesh[1]])
  let s=$('tag'+i);s.textContent=d.held&&!d.clean?'保持但深穿':labels[d.cat]+(Math.max(...d.p.slice(56))>50?' · 深穿':'');s.style.color=colors[d.cat]
  grid.position.fromArray(d.track[0],29);grid.position.z=0
 })
}
function filter(){
 let f=$('filter').value;filtered=S.filter(x=>f==='all'||x.group===+f)
 $('case').replaceChildren(...filtered.map((x,j)=>new Option((j+1)+' / '+filtered.length+'　'+name(x)+' · '+motion[x.motion]+'　'+id(x),S.indexOf(x))))
 if(filtered.length)load(filtered[0])
}
function step(n){load(filtered[(filtered.indexOf(a)+n+filtered.length)%filtered.length])}
function reset(){theta=.62;phi=.37;radius=a.id===2514?1.02:.83;dirty=true}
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
 let w=graph.clientWidth,k=+$('joint').value,lines=a.d.map(d=>k<0?[0,...d.h]:d.track.map(y=>y[7+k]*180/Math.PI))
 const diff=k>=0&&$('diff').classList.contains('on')
 if(diff)lines=lines.map(vs=>vs.map((h,i)=>i<2?0:h-2*vs[i-1]+vs[i-2]))
 for(let i=0;i<3;i++)document.querySelectorAll('.keys span')[i].textContent='ABC'[i]+(k<0?' 高度':' 高频 '+a.d[i].amp[k].toFixed(2)+'°')
 let lo=Math.floor(Math.min(...lines.flat())/5)*5,top=Math.max(lo+10,Math.ceil(Math.max(...lines.flat())/5)*5),Y=h=>83-(h-lo)/(top-lo)*60
 if(graph.width!==w*2){graph.width=w*2;graph.height=180}
 ctx.setTransform(2,0,0,2,0,0);ctx.clearRect(0,0,w,90);ctx.font='11px system-ui';ctx.textAlign='center'
 for(let [u,v,n] of [[0,56,'接近'],[56,80,'闭合'],[80,116,'抬升'],[116,236,'搬运'],[236,266,'保持']]){
 ctx.fillStyle=u===56||u===116?'#233744':'#192d3b';ctx.fillRect(X(u),19,X(v)-X(u),66);ctx.fillStyle='#9eb4c6';ctx.fillText(n,X((u+v)/2),13)}
 ctx.fillText(top,13,28);ctx.fillText(lo,13,80)
 lines.forEach((vs,i)=>{ctx.beginPath();ctx.strokeStyle=hues[i];ctx.lineWidth=1.5;vs.forEach((h,t)=>{if(!diff||t>=2)ctx.lineTo(X(t),Y(h))});ctx.stroke();ctx.fillStyle=hues[i];ctx.beginPath();ctx.arc(X(j),Y(vs[j]),3,0,Math.PI*2);ctx.fill();$('val'+i).textContent=diff&&j<2?'—':(diff?'Δ² ':'')+vs[j].toFixed(2)+(k<0?' mm':'°')})
 ctx.fillStyle='white';ctx.fillRect(X(j)-1,18,1,68)
}
function draw(j){
 let center=new T.Vector3().fromArray(a.d[0].track[0],29);center.z+=.17
 if(follow){center.set(0,0,0);for(let d of a.d)center.addScaledVector(new T.Vector3().fromArray(d.track[j]),1/3);center.z-=a.id===2514?.11:.055}
 panels.forEach(({obj,hand,cam,renderer,scene},i)=>{
  let d=a.d[i],y=d.track[j],f=fk(y)
  hand.forEach((m,k)=>{let [v,q]=f[links[k]];m.position.copy(v);m.quaternion.copy(q)})
  obj.position.fromArray(y,29);obj.quaternion.fromArray(y,32).normalize()
  cam.position.set(Math.sin(theta)*Math.cos(phi),-Math.cos(theta)*Math.cos(phi),Math.sin(phi)).multiplyScalar(follow?radius:radius*1.75).add(center);cam.lookAt(center);renderer.render(scene,cam)
  $('read'+i).innerHTML='<strong id="val'+i+'"></strong>'+(j?'<span>离桌 '+d.h[j-1]+' mm</span><span>接触 '+d.f[j-1]+' 指</span><span>穿透 '+(d.p[j-1]/10).toFixed(1)+' mm</span>':'初始状态')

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
