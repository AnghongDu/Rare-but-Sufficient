const CODE = '';
const $=s=>document.querySelector(s), all=s=>Array.from(document.querySelectorAll(s));
const dark=()=>document.documentElement.classList.contains('dark');
const support=[26,30,122,257];
for(let i=0;i<384;i++){
 const cell=document.createElement('i');
 if(support.includes(i))cell.className='active';
 else cell.style.opacity=(.38+.58*((i*137.047%29)/29)).toFixed(2);
 $('#grid').append(cell);
}
function field(){
 const c=$('#field'),w=c.clientWidth,h=c.clientHeight,r=Math.min(2,devicePixelRatio);
 c.width=w*r;c.height=h*r;const g=c.getContext('2d');g.scale(r,r);
 const span=Math.min(w*.39,690);
 for(let side=0;side<2;side++){
  g.save();if(side){g.translate(w,0);g.scale(-1,1)}
  g.fillStyle=side?'#ff9e5b':'#65aaf3';
  for(let row=0;row<32;row++){
   let v=row/31;
   for(let i=0;i<70;i++){
    const t=i/69,x=span*t,y=h*((side?.18:.26)+.44*t+.15*Math.sin(t*6.4+v*2.9+(side?.2:-.7))+.31*v+.06*Math.cos(7*t-3*v));
    const fade=Math.pow(1-t,1.6)*Math.min(1,(1-v)*5,v*6)*Math.min(1,(1-y/h)*5);
    g.globalAlpha=Math.max(0,Math.min(1,fade*(.33+.39*Math.cos(v*6+t*2)**2)));
    g.beginPath();g.arc(x,y,Math.max(.55,Math.min(w/880,1.65)*(1.1-.47*t)),0,Math.PI*2);g.fill();
   }
  }g.restore();
 }
}
function wires(){
 const s=$('#wires'),b=s.getBoundingClientRect(),vertical=matchMedia('(max-width:620px)').matches;
 const pos=sel=>{let p=$(sel).getBoundingClientRect();return vertical?[p.top-b.top,p.bottom-b.top,p.left-b.left+p.width/2,p.width]:[p.left-b.left,p.right-b.left,p.top-b.top+p.height/2,p.height]};
 const a=pos('#grid'),m=pos('.maps'),z=pos('.heart');
 let paths='';const xy=(x,y)=>vertical?y+','+x:x+','+y;
 function curve(u,v,color){
  const x=u[1]+(vertical?6:10),y=v[0]-(vertical?6:10),d=(y-x)*.48;
  for(let i=0;i<14;i++){
   let t=i/13-.5,j=u[2]+u[3]*.85*t,k=v[2]+v[3]*.84*t;
   paths+='<path d="M'+xy(x,j)+' C'+xy(x+d,j)+' '+xy(y-d,k)+' '+xy(y,k)+'" stroke="'+color+'" opacity=".26" stroke-width="1.1"/>';
  }
  for(const f of [-.36,-.16,.16,.36]){
   let j=u[2]+u[3]*f,k=v[2]+v[3]*f*.52;
   paths+='<path d="M'+xy(x,j)+' C'+xy(x+d,j)+' '+xy(y-d,k)+' '+xy(y,k)+'" stroke="'+color+'" stroke-width="1.7"/>';
   const cx=x+(y-x)*.5,cy=(j+k)/2;
   paths+='<circle cx="'+(vertical?cy:cx)+'" cy="'+(vertical?cx:cy)+'" r="2.35" fill="'+color+'"/>';
  }
 }
 curve(a,m,'#84b9ed');curve(m,z,'#ffad73');s.innerHTML='<g fill="none">'+paths+'</g>';
}
function draw(){field();wires()}
new ResizeObserver(draw).observe($('.flow'));window.addEventListener('resize',draw);draw();
const navLinks=all('nav a');
function current(){
 const link=navLinks.filter(a=>$(a.hash).getBoundingClientRect().top<=100).pop()||navLinks[0];
 navLinks.forEach(a=>a.removeAttribute('aria-current'));
 (window.scrollY+innerHeight>=document.documentElement.scrollHeight-3?navLinks.at(-1):link).setAttribute('aria-current','location');
}
addEventListener('scroll',current,{passive:true});current();
function setMenu(open){$('#menu').setAttribute('aria-expanded',String(open));$('nav').classList.toggle('open',open)}
document.addEventListener('click',e=>setMenu(e.target.closest('#menu')&&!$('nav').classList.contains('open')));
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&$('nav').classList.contains('open')){setMenu(false);$('#menu').focus()}});
function themeName(){$('#theme').setAttribute('aria-label',dark()?'Switch to light mode':'Switch to dark mode')}
themeName();$('#theme').onclick=()=>{document.documentElement.classList.toggle('dark');themeName();try{localStorage.setItem('rare-theme',dark()?'dark':'light')}catch{}};
function buttons(id,items,selected,fn){
 let group=$(id);group.replaceChildren();items.forEach((item,i)=>{
 let btn=document.createElement('button');btn.textContent=item;btn.setAttribute('aria-pressed',i===selected);
 btn.onclick=()=>{for(let el of group.children)el.setAttribute('aria-pressed',el===btn);fn(i)};
 group.append(btn);
 });fn(selected);
}
// Supplementary Table S11, original support, seed 17. Each trial trains a fresh decoder.
buttons('#ablate',['None',...support.map(i=>'−'+i)],0,i=>{
 let score=[.787,.772,.767,.779,.746][i];
 let bar=(key,val,color)=>'<div class="between"><span>'+key+'</span><b>'+val.toFixed(3)+'</b></div><div class="bar"><i style="background:'+color+';width:'+val*100+'%"></i></div>';
 $('#audit').innerHTML=bar('Full · 384 channels',.807,'#80baf0')+bar('Acceptance threshold',.787,'#a2afc3')+bar(i?'Without channel '+support[i-1]:'All four channels',score,'#ffac6d')+'<b>'+(i?(0.787-score).toFixed(3)+' below threshold':'Meets the threshold')+'</b>';
});
const datasets=['ACDC','M&Ms','MSD Liver','G1020','COCO','ADE20K'];
const widths=[4,4,11,21,148,106];
const data=[
 [[.811,.772,95.2],[.822,.808,98.3],[.764,.745,97.5],[.779,.751,96.4],[.636,.615,96.7],[.520,.498,95.8]],
 [[.807,.787,97.5],[.842,.827,98.2],[.788,.769,97.6],[.794,.776,97.7],[.618,.603,97.6],[.528,.509,96.4]]
];
buttons('#split',['Test','Development'],0,i=>{
 let rows=data[i].map(([full,sel,ret],j)=>'<tr><td>'+datasets[j]+'</td><td><span class="width"><i style="width:'+widths[j]/384*100+'%"></i></span>'+widths[j]+' / 384</td><td>'+full.toFixed(3)+'</td><td>'+sel.toFixed(3)+'</td><td><span>'+ret.toFixed(1)+'%</span></td></tr>').join('');
 $('#bench').innerHTML='<table aria-label="'+(i?'Development':'Test')+' Dice scores"><thead><tr><th>Dataset</th><th>Channels</th><th>Full</th><th>Selected</th><th>Retained</th></tr></thead><tbody>'+rows+'</tbody></table>';
 $('#benchNote').textContent=(i?'Development scores guide support selection. ':'Test scores use fixed supports on held-out images. ')+'Retention is the selected decoder’s Dice divided by the full decoder’s Dice. Each row uses channels selected on that dataset.';
});
const examples=[
 ['ACDC',4,[[0,'Cardiac MRI','0.908','0.914','0.776']]],
 ['MSD Liver',11,[[4,'Liver CT','0.916','0.925','0.896']]],
 ['G1020',21,[[8,'Retinal image','0.745','0.823','0.690']]],
 ['COCO',148,[[12,'Sheep','0.877','0.867','0.293'],[16,'Lunch','0.853','0.893','0.624'],[20,'Dining room','0.763','0.762','0.620']]],
 ['ADE20K',106,[[24,'Bedroom','0.674','0.634','0.505'],[28,'Street','0.661','0.649','0.548'],[32,'Wheat field','0.883','0.896','0.788']]]
];
const modal=$('#modal'),media=$('#media');
modal.onclose=()=>media.replaceChildren();
modal.onclick=e=>{if(e.target===modal)modal.close()};
buttons('#datasets',examples.map(x=>x[0]),0,n=>{
 const [ds,k,cases]=examples[n];$('#scenes').hidden=cases.length===1;
 buttons('#scenes',cases.map(x=>x[1]),0,j=>{
  let [offset,name,...scores]=cases[j];const gallery=$('#gallery');gallery.replaceChildren();
  ['Ground truth','Full','Selected','Random'].forEach((title,i)=>{
   let fig=document.createElement('figure'),btn=document.createElement('button'),img=new Image();
   const label=ds+' · '+name+' · '+title+(i?' · Dice '+scores[i-1]:'');
   img.alt=label;img.src='assets/ex'+(offset+i)+'.webp';img.loading='lazy';btn.setAttribute('aria-label','Enlarge '+label);btn.append(img);
   btn.onclick=()=>{let copy=img.cloneNode();copy.loading='eager';media.replaceChildren(copy,document.createTextNode(label));modal.setAttribute('aria-label',label);modal.showModal()};
   fig.append(btn);fig.insertAdjacentHTML('beforeend','<figcaption><b>'+title+'</b><span>'+(i?'Dice '+scores[i-1]:'Reference')+'</span></figcaption>');gallery.append(fig);
  });
  $('#caption').textContent=ds+' · '+name+'. The selected and random decoders each use '+k+' channels. Scores are per-image Dice. Select a mask to enlarge it.';
 });
});
let copyTimer;
$('#bib').onclick=async()=>{
 const el=$('#entry'),label=$('#bib span');clearTimeout(copyTimer);
 try{await navigator.clipboard.writeText(el.textContent);label.textContent='Copied'}
 catch{const range=document.createRange();range.selectNodeContents(el);const s=getSelection();s.removeAllRanges();s.addRange(range);let ok=false;try{ok=document.execCommand('copy')}catch{}label.textContent=ok?'Copied':'Select and copy'}
 copyTimer=setTimeout(()=>label.textContent='Copy BibTeX',2400);
};
if(CODE){$('#repo').href=CODE;$('#repo').hidden=false}

// Keep the native controls available if the browser blocks automatic playback.
const film=$('#overview-video');
if(!matchMedia('(prefers-reduced-motion: reduce)').matches){
 film.muted=true;
 film.autoplay=true;
}
