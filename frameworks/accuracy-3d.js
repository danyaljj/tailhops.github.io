// Orthographic projection of accuracy across all tested depths.
function setupAccuracyComparison(figure, models, cellValue) {
  const plots = [];
  const palette = ["#050414","#1b0c41","#430a68","#6b176e","#932667","#bc3754",
    "#dd513a","#f37819","#fca50a","#f6d746","#fcffa4"];
  const levels = {none:"Off",low:"Low",medium:"Medium",high:"High",xhigh:"XHigh",max:"Max"};
  const bins = ["10M–100M","1M–10M","100k–1M","10k–100k","1k–10k","100–1k"];
  const ticks = ["10⁷","10⁶","10⁵","10⁴","10³","10²"];
  const home = {yaw:15, pitch:31};
  let camera = {...home}, drag, frame;
  const clamp = (v,min,max) => Math.max(min,Math.min(max,v));
  const radians = degrees => degrees*Math.PI/180;

  function shade(value,light) {
    const t = clamp(value,0,100)/10, i = Math.min(9,Math.floor(t));
    const channels = [1,3,5].map(k => {
      const a = parseInt(palette[i].slice(k,k+2),16), b = parseInt(palette[i+1].slice(k,k+2),16);
      return Math.min(255,Math.round(light*(a+(b-a)*(t-i))));
    });
    return 'rgb('+channels.join(',')+')';
  }

  for (const section of figure.querySelectorAll("section")) {
    const model = models.find(m => m.key === section.dataset.model);
    const bars = [];
    const canvas = section.querySelector("canvas");
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const tip = document.createElement("div");
    tip.className = "bar-tip";
    tip.hidden = true;
    section.append(tip);
    const table = document.createElement("table");
    const accessible = document.createElement("div");
    accessible.className = "is-sr-only";
    table.createCaption().textContent = model.label+" accuracy by effort and popularity";
    const header = table.createTHead().insertRow();
    for (const name of ["Effort",...bins]) {
      const th = document.createElement("th");
      th.textContent = name;
      header.append(th);
    }
    const body = table.createTBody();
    accessible.append(table);
    section.append(accessible);
    canvas.setAttribute("aria-label", model.label+" accuracy. Drag or use the arrow keys to rotate the plots.");
    plots.push({canvas,ctx,tip,bars,model});
    model.efforts.forEach((effort,j) => {
      const row = body.insertRow();
      row.insertCell().textContent = levels[effort];
      bins.forEach((bin,i) => {
        const result = cellValue(model.key,effort,0,7-i,"acc");
        const cell = row.insertCell();
        if (!result) { cell.textContent = "Not run"; return; }
        const {v,n} = result;
        const score = Number(v.toFixed(v<1?2:1))+"%";
        cell.textContent = score+" of "+n+" questions";
        bars.push({i,j,v,score,n,effort:levels[effort],bin});
      });
    });
  }

  figure.querySelector(".bar-scale i").style.background = "linear-gradient(90deg,"+palette.join(",")+")";

  function draw({canvas,ctx,bars,model}) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const ratio = Math.min(3,window.devicePixelRatio||1);
    const pw = Math.round(w*ratio), ph = Math.round(h*ratio);
    if (canvas.width !== pw || canvas.height !== ph) {canvas.width = pw; canvas.height = ph;}
    ctx.setTransform(pw/w,0,0,ph/h,0,0);
    ctx.clearRect(0,0,w,h);
    const a = radians(camera.yaw), b = radians(camera.pitch);
    const c = Math.cos(a), s = Math.sin(a), tilt = Math.sin(b), up = Math.cos(b);
    const side = Math.abs(c) > .66, small = w < 370;
    const dx = 6, dy = 5, dz = 3.15;
    const rows = model.efforts.length, rowDepth = dy/rows;
    const spanX = dx*Math.abs(c)+dy*Math.abs(s);
    const spanY = (dx*Math.abs(s)+dy*Math.abs(c))*tilt + dz*up;
    const scale = Math.min((w-(small?77:94))/spanX,(h-76)/spanY);
    const cx = w/2-(side?Math.sign(c)*11:0), cy = (h-32)/2;
    // Coordinates run from popular to rare, lowest to highest effort, then accuracy.
    function project(x,y,z=0) {
      x -= dx/2; y = y*rowDepth-dy/2;
      return [cx+scale*(x*c+y*s),cy+scale*((x*s-y*c)*tilt-(z/100-.5)*dz*up)];
    }
    function line(from,to) {
      ctx.beginPath(); ctx.moveTo(...from); ctx.lineTo(...to);
      ctx.strokeStyle="#ced9e5"; ctx.lineWidth=.85; ctx.stroke();
    }
    function label(str,[x,y],align="center",size=small?11:12,color="#354d6b",weight=500) {
      ctx.font=weight+" "+size+"px Helvetica Neue, Arial, sans-serif";
      ctx.textBaseline="middle"; ctx.textAlign=align; ctx.fillStyle=color;
      const length=ctx.measureText(str).width;
      const lo=align==="right"?length:align==="center"?length/2:0;
      ctx.fillText(str,clamp(x,lo+1,w-length+lo-1),clamp(y,size/2+2,h-size/2-2));
    }
    const nearX=s>=0?6:0, nearY=c>=0?0:rows;
    const backX=6-nearX,backY=rows-nearY;
    const dirOnRight = nearX ? c>0 : c<0;
    const leftX=c>=0?0:6,leftY=s>=0?0:rows;
    for (let i=0;i<=6;i++) line(project(i,0),project(i,rows));
    for (let j=0;j<=rows;j++) line(project(0,j),project(6,j));
    if (camera.pitch<77) {
      const steps = scale*up*dz>90 ? [0,25,50,75,100] : [0,50,100];
      for (const z of steps) {
        line(project(0,backY,z),project(6,backY,z));
        line(project(backX,0,z),project(backX,rows,z));
        const [x,y]=project(leftX,leftY,z);
        // Keep the near edge clear when effort labels rotate to the left.
        if (!side || dirOnRight) label(z+"%",[x-5,y],"right",small?10:11);
      }
      for(const [x,y] of [[0,backY],[6,backY],[backX,nearY]])line(project(x,y),project(x,y,100));
    }
    // Paint from back to front, with only the two camera-facing walls and top.
    const depth = bar => bar.i*s-bar.j*rowDepth*c;
    bars.sort((u,v) => depth(u)-depth(v));
    for(const bar of bars){
      const {i,j,v}=bar;
      const x0=i+.075,x1=i+.925,y0=j+.075,y1=j+.925;
      const x=nearX?x1:x0,y=nearY?y1:y0;
      function face(vertices,light){
        const path = new Path2D();
        vertices.forEach(([x,y],index)=>index?path.lineTo(x,y):path.moveTo(x,y));
        path.closePath(); ctx.fillStyle=shade(v,light); ctx.fill(path);
        ctx.strokeStyle="#ffffffcf"; ctx.lineWidth=.7; ctx.stroke(path);
        return path;
      }
      bar.faces=[
        face([project(x,y0),project(x,y1),project(x,y1,v),project(x,y0,v)],.77),
        face([project(x0,y),project(x1,y),project(x1,y,v),project(x0,y,v)],.9),
        face([project(x0,y0,v),project(x1,y0,v),project(x1,y1,v),project(x0,y1,v)],1)
      ];
      bar.center=project(i+.5,j+.5,v);
    }
    // Suppress values hidden by nearer bars at low viewing angles.
    const printed=[];
    for(let k=bars.length-1;k>=0;k--){
      const bar=bars[k], [x,y]=bar.center;
      const occluded=bars.slice(k+1).some(other=>other.faces.some(f=>ctx.isPointInPath(f,x*pw/w,y*ph/h)));
      if (occluded || printed.some(([u,v])=>Math.abs(x-u)<24 && Math.abs(y-v)<14))continue;
      const str=bar.v<10?bar.v.toFixed(1):String(Math.round(bar.v));
      label(str,bar.center,"center",small?11:13,bar.v<61?"#fff":"#281523",650);
      printed.push([x,y]);
    }
    const dirX=nearX?1:-1,dirY=nearY?1:-1;
    for(let i=0;i<6;i++){
      const [x,y]=project(i+.5,nearY);
      if(side)label(ticks[i],[x,y+15]);
      else label(ticks[i],[x+dirY*s*17,y]);
    }
    for(let j=0;j<rows;j++){
      const [x,y]=project(nearX,j+.5);
      const name=levels[model.efforts[j]];
      if(side)label(name,[x+dirX*c*9,y],dirX*c>0?"left":"right");
      else label(name,[x,y+16],"center",small?10:12);
    }
    if (side && Math.abs(c)>.88) {
      const [x,y] = project(nearX,backY);
      label("Effort",[x+dirX*c*9,y-9],dirOnRight?"left":"right",small?10:11,"#203c5e",600);
    }
    label(side?"Popularity (pageviews)":"Reasoning effort",[w/2,h-11],"center",small?12:13,"#203c5e",600);
  }
  function render(){
    cancelAnimationFrame(frame);
    frame=requestAnimationFrame(()=>plots.forEach(draw));
  }
  function changeView(yaw,pitch){
    camera={yaw:yaw%360,pitch:clamp(pitch,15,90)};
    plots.forEach(p=>p.tip.hidden=true);
    render();
  }
  function inspect(plot,e){
    const {canvas,bars,ctx,tip}=plot, rect=canvas.getBoundingClientRect();
    const x=e.clientX-rect.left,y=e.clientY-rect.top;
    const bar=bars.findLast(b=>b.faces?.some(face=>ctx.isPointInPath(face,x*canvas.width/rect.width,y*canvas.height/rect.height)));
    tip.hidden=!bar;
    if(!bar)return;
    tip.innerHTML=`<strong>${bar.score} correct · ${bar.effort}</strong>${bar.bin} views · ${bar.n.toLocaleString('en-US')} questions`;
    tip.style.left=clamp(canvas.offsetLeft+x-tip.offsetWidth/2,0,canvas.parentElement.clientWidth-tip.offsetWidth)+"px";
    tip.style.top=Math.max(0,canvas.offsetTop+y-tip.offsetHeight-14)+"px";
  }
  for(const plot of plots){
    const {canvas,tip}=plot;
    canvas.addEventListener("pointerdown",e=>{
      if(!e.isPrimary||e.button!==0)return;
      canvas.setPointerCapture(e.pointerId);
      drag={id:e.pointerId,x:e.clientX,y:e.clientY,...camera,moved:false};
      tip.hidden=true;
    });
    canvas.addEventListener("pointermove",e=>{
      if(!drag){ if(e.pointerType!=="touch")inspect(plot,e); return; }
      if(e.pointerId!==drag.id)return;
      const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
      if(Math.hypot(dx,dy)>3)drag.moved=true;
      if(drag.moved)changeView(drag.yaw+dx*.55,drag.pitch+dy*.4);
    });
    canvas.addEventListener("pointerup",e=>{
      if(drag?.id!==e.pointerId)return;
      if(!drag.moved)inspect(plot,e);
      drag=null;
    });
    canvas.addEventListener("lostpointercapture",e=>{if(drag?.id===e.pointerId)drag=null;});
    canvas.addEventListener("pointerleave",e=>{if(e.pointerType!=="touch")tip.hidden=true;});
    canvas.addEventListener("keydown",e=>{
      const move={ArrowLeft:[-10,0],ArrowRight:[10,0],ArrowUp:[0,5],ArrowDown:[0,-5]}[e.key];
      if(!move)return;
      e.preventDefault(); changeView(camera.yaw+move[0],camera.pitch+move[1]);
    });
  }
  document.addEventListener("pointerdown", e => {
    for(const {canvas,tip} of plots) if(e.target!==canvas) tip.hidden=true;
  });
  figure.querySelector('[data-camera="top"]').onclick=()=>changeView(0,90);
  figure.querySelector('[data-camera="reset"]').onclick=()=>changeView(home.yaw,home.pitch);
  const observer=new ResizeObserver(render);
  plots.forEach(p=>observer.observe(p.canvas));
}
