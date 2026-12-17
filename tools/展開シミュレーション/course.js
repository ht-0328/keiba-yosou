// 位置差を拡大し、馬番を読み取れるようにしたコースの模式図。座標は 1000 × 480。
const ctx = document.querySelector("canvas").getContext("2d");
ctx.scale(2, 2);
const silks = ["#fffdf2","#253048","#f05744","#2565bf","#ffda55","#13815d","#fb9f45","#e887bd"];
function color(no) { return silks[Math.floor((no - 1) * 8 / Math.max(8,...race.horses.map(h=>h.no)))]; }
function ink(no) { return [1,3,5].includes(silks.indexOf(color(no))) ? "#fff" : "#152927"; }
function rect(x,y,w,h,fill) {
  ctx.fillStyle = fill;
  ctx.fillRect(x,y,w,h);
}
function label(s,x,y,size,fill,weight=700) {
  ctx.fillStyle = fill;
  ctx.font = weight+" "+size+"px 'Yu Gothic UI',Meiryo,sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(s,x,y);
}
function dot(x,y,r,fill) {
  ctx.fillStyle = fill;
  ctx.beginPath();
  ctx.arc(x,y,r,0,Math.PI*2);
  ctx.fill();
}
function badge(no,x,y,r) {
  const selected = no === focusNo;
  dot(x,y,r+(selected?5:2),selected?"#fff493":"#193536");
  dot(x,y,r,color(no));
  label(no,x,y+0.7,r*1.15,ink(no),800);
  if (marks.has(no)) {
    dot(x-r*0.76,y-r*.78,10,"#1b3035");
    label(marks.get(no),x-r*.76,y-r*.78,14,"#fff9ad");
  }
}

const rad=141, leg=548, arc=Math.PI*rad, lapPx=2*(leg+arc);
function point(offset, lane=0) {
  const s=((offset % lapPx)+lapPx)%lapPx;
  const r=rad+lane;
  let x,y,angle;
  if (s<leg) {
    x=226+s; y=240-r; angle=0;
  } else if (s<leg+arc) {
    angle=(s-leg)/rad;
    x=774+Math.sin(angle)*r; y=240-Math.cos(angle)*r;
  } else if (s<2*leg+arc) {
    x=774-(s-leg-arc); y=240+r; angle=Math.PI;
  } else {
    angle=Math.PI+(s-2*leg-arc)/rad;
    x=226+Math.sin(angle)*r; y=240-Math.cos(angle)*r;
  }
  return {x:race.left?1000-x:x,y,angle:race.left?Math.PI-angle:angle};
}
function oval(offset, width, stroke) {
  const r=rad+offset;
  ctx.beginPath();
  ctx.roundRect(226-r,240-r,leg+r*2,r*2,r);
  ctx.lineWidth=width;
  ctx.strokeStyle=stroke;
  ctx.stroke();
}
function stripe(s, start) {
  const p=point(s);
  ctx.save();
  ctx.translate(p.x,p.y);
  ctx.rotate(p.angle);
  if (start) {
    rect(-2,-51,4,102,"#ffe669");
  } else {
    for (let j=0;j<2;j++) for (let i=0;i<12;i++)
      rect(j*8-8,i*8-48,8,8,(i+j)%2?"#fafbea":"#133732");
  }
  ctx.restore();
  label(start?"START":"GOAL",p.x,p.y>240?p.y+69:p.y-69,17,start?"#ffe78e":"#e9fff6");
}
function drawMap(rows) {
  rect(0,0,1000,480,"#103935");
  // 外周の並木
  for (let i=0;i<60;i++) {
    const x=(i*97)%1000, y=12+(i*17)%19;
    dot(x,y,7+i%7,"#1c5042"); dot(1000-x,480-y,9+i%6,"#1c5042");
  }
  oval(0,118,"#274d3e");
  oval(0,107,"#d7e9c8");
  oval(0,100,race.surface==="芝"?"#589d5b":"#ba8d61");
  oval(27,39,"#ffffff0c");
  ctx.setLineDash([10,14]);
  for (const o of [-17,17]) oval(o,1.8,"#f3ffdf4a");
  ctx.setLineDash([]);
  oval(-62,4,"#307253");
  const goal=leg+arc+Math.min(leg-82,lapPx*race.straight/race.lap);
  const origin=goal-lapPx*race.distance/race.lap;
  stripe(goal,false);
  if (!meters) stripe(origin,true);
  const s=origin+lapPx*meters/race.lap;
  for (let i=0;i<8;i++) {
    const p=point(leg*.22+i*lapPx/8,-70);
    ctx.save();
    ctx.translate(p.x,p.y); ctx.rotate(p.angle);
    label("›",0,-2,28,"#94c8a0");
    ctx.restore();
  }
  const left=Math.round(race.distance-meters);
  label(meters===0?"スタート待機中":"残り "+left.toLocaleString()+" m",500,212,37,"#fcfff2");
  label(PACE[run.pace]+"ペース想定　／　"+(race.left?"左":"右")+"回り",500,265,21,"#bde1c6",500);

  // 3列に分けて密集時にも番号を読めるようにする。前後の差は縮尺どおりではない。
  for (let i=rows.length-1;i>=0;i--) {
    const r=rows[i], row=Math.floor(i/3);
    const gap = meters ? r.gap*2.6 : 0;
    const p=point(s - 12 - row*49 - gap - (i%3)*3, ((i%3)-1)*34);
    badge(r.h.no,p.x,p.y,14.6);
  }
}

function landscape(scroll) {
  const sky=ctx.createLinearGradient(0,0,0,112);
  sky.addColorStop(0,"#87c6d7"); sky.addColorStop(1,"#fdf5d4");
  rect(0,0,1000,130,sky);
  for (let i=0;i<13;i++) {
    const x=(i*100+scroll*.09)%1300-150;
    const height=22+(i*79)%40;
    rect(x,107-height,92,height,"#7ca6a2");
    for(let j=1;j<height/9;j++) rect(x+6,108-height+j*8,80,3,"#d2e4ca");
  }
  for (let i=0;i<80;i++) {
    const x=(i*17+scroll*.18)%1360-100;
    dot(x,97-(i*7)%17,18+i%8,"#315d4e");
    dot(x+6,101-i%12,21,"#52804e");
  }
  const grass=ctx.createLinearGradient(0,120,0,480);
  grass.addColorStop(0,race.surface==="芝"?"#88b85c":"#cfa980");
  grass.addColorStop(1,race.surface==="芝"?"#4a873f":"#987150");
  rect(0,114,1000,366,grass);
  for (let i=0;i<9;i++) rect((scroll+i*160)%1440-180,118,80,362,"#ffffff0c");
  for(let i=0;i<25;i++) rect((i*60+scroll)%1500-100,103,5,36,"#e8efe1");
  rect(0,101,1000,8,"#fcffeb");
  rect(0,110,1000,3,"#376359");
  rect(0,123,1000,3,"#f5fdeb");
}
// 各馬の横位置は見やすさのためのもの。直線の少し先まで馬体が重ならない列を選び、
// 列替えを補間する。シークの向きや画面更新の速さで配置が変わらないよう事前に作る。
function straightLayout(run) {
  const lanes = new Map();
  const ordered = [...run.runners].sort((a,b)=>a.turnRank-b.turnRank);
  const end = run.points[4], turn = run.points[3];
  const steps = 36;
  const positionsByStep = Array.from({length:steps+1},(_,k)=>{
    const rows = positions(run,mix(turn,end,k/steps));
    const scale = straightScale(rows);
    return new Map(rows.map(r=>[r.h.no,r.gap*scale]));
  });
  for (const r of ordered) lanes.set(r.h.no,[]);
  for (let k=0;k<=steps;k++) {
    const used=Array.from({length:6},()=>[]);
    const nearby=positionsByStep.slice(Math.max(0,k-1),k+4);
    for (const r of ordered) {
      const no=r.h.no, history=lanes.get(no);
      const previous=history.at(-1)??r.turnRank%6;
      const scores=used.map((others,lane)=>{
        const clearance=Math.min(110,...others.flatMap(other=>nearby.map(
          xs=>Math.abs(xs.get(other)-xs.get(no)))));
        return clearance-4*Math.abs(previous-lane);
      });
      const best=scores.indexOf(Math.max(...scores));
      used[best].push(no);
      history.push(best);
    }
  }
  return (no,d)=>{
    const t=Math.min(steps,Math.max(0,(d-turn)/(end-turn)*steps));
    const k=Math.floor(t), line=lanes.get(no);
    return mix(line[k],line[Math.min(k+1,steps)],t-k);
  };
}
function straightScale(rows) {
  return Math.min(36,690/Math.max(1,rows[rows.length-1].gap));
}
function drawStraight(rows, phase) {
  const scroll=meters*11;
  const left=race.distance-meters;
  landscape(scroll);
  const scale=straightScale(rows);
  const line=170-left*scale;
  if(line>-60) {
    rect(line-8,67,16,69,"#fbfdf8");
    rect(line-8,67,16,34,"#df4745");
    rect(line-1,136,3,330,"#fffde5");
    rect(line-43,36,86,31,"#143833");
    label("GOAL",line,52,18,"#fff");
  }
  // 鼻先とゴール板の距離は全馬同じ倍率。
  const lane=run.lane??=straightLayout(run);
  const sorted=[...rows].sort((a,b)=>lane(a.h.no,meters)-lane(b.h.no,meters)||b.gap-a.gap);
  for (const r of sorted) {
    const x=170+r.gap*scale, y=176+lane(r.h.no,meters)*54;
    if (r.h.no===focusNo) {
      ctx.beginPath();
      ctx.ellipse(x+40,y+2,49,6,0,0,2*Math.PI);
      ctx.fillStyle="#feea6b"; ctx.fill();
    }
    drawRunner(ctx,x,y,76,(phase+r.h.no*0.27)%1,color(r.h.no),r.h.no,r.h.no,true);
    badge(r.h.no,x-10,y-36,13);
  }
  rect(0,462,1000,7,"#f4f4dd");
  rect(0,469,1000,11,"#286149");
  rect(756,15,224,53,"#112d2de8");
  label(left<=0?"ゴール":("残り "+Math.ceil(left)+" m"),868,43,26,"#fff");
}
