const byId = id => document.getElementById(id);
const races = JSON.parse(byId("data").textContent);
const marks = new Map();
const pct = p => (p*100).toFixed(1)+"%";
const tag = h => h.no+"　"+h.name;
let race, run, variants, focusNo, paceChoice, seed, meters, running=false;
let lastTime=0, stride=0, previousOrder="";
function node(type,text,cls) {
  const el=document.createElement(type);
  if(text!==undefined) el.textContent=text;
  if(cls) el.className=cls;
  return el;
}
function button(text,click,cls) {
  const b=node("button",text,cls);
  b.onclick=click;
  return b;
}
function bindRace(index) {
  race=races[index];
  const day={thursday:"木曜",day_before:"前日",race_day:"当日"}[race.timing];
  byId("title").textContent=race.title || race.venue+" "+race.race_no+"R";
  const meta=[race.date,race.venue+" "+race.race_no+"R",race.surface+" "+race.distance.toLocaleString()+"m",
    race.horses.length+"頭",day+"モデル",race.historical?"過去年の検証用予測":"発走前の予測"];
  if (race.provisional) meta.push("仮番号");
  byId("meta").textContent=meta.join("　");
  byId("note").textContent=(race.historical?"過去検証のデータを使った試作です。実際の着順は使っていません。 ":"")+
    (race.nakayama2500?"中山芝2,500mは序盤のコーナー通過順の記録が不足するため、先頭と序盤の隊列は参考です。コースは内回りの一周距離と直線310mに合わせた模式図です。":
    "コースは模式図です。周回距離と直線の長さは表示用の仮定です。");
  byId("source").textContent=race.historical?race.historical_note:race.timing_note;
  byId("seek").max=race.distance;
  byId("focus").replaceChildren();
  byId("leader").replaceChildren(new Option("自動で選ぶ","0"));
  byId("facts").replaceChildren();
  const rank=value=>(1+value*(race.horses.length-1)).toFixed(1)+"位";
  for (const h of race.horses) {
    byId("focus").add(new Option(tag(h),h.no));
    byId("leader").add(new Option(tag(h),h.no));
    const tr=node("tr");
    [tag(h),pct(h.leader),pct(h.front),pct(h.middle),pct(h.back),rank(h.corner4),rank(h.closing),pct(h.win)]
      .forEach(value=>tr.append(node("td",value)));
    byId("facts").append(tr);
  }
  const ranked=[...race.horses].sort((a,b)=>b.win-a.win);
  focusNo=ranked[0].no;
  byId("focus").value=focusNo;
  marks.clear();
  seed=0x57d27149;
  paceChoice=-1;
  meters=0;
  calculate();
}
function calculate() {
  running=false;
  stride=0;
  const leader=Number(byId("leader").value);
  run=scenario(race,seed,paceChoice,leader);
  variants=PACE.map((_,i)=>scenario(race,seed,i,leader));
  const buttons=[-1,0,1,2].map(i=>{
    const el=button(i<0?"自動":PACE[i],()=>setPace(i));
    if(i>=0) el.append(node("small",pct(race.pace[i])));
    el.setAttribute("aria-pressed",i===paceChoice);
    return el;
  });
  byId("paces").replaceChildren(...buttons);
  const steps=["発走前","序盤","中盤","4角・直線","ゴール"];
  byId("jumps").replaceChildren(...steps.map((label,i)=>button(label,()=>seek(run.points[i]))));
  refresh();
}
function refresh() {
  previousOrder="";
  const cards=variants.map((v,i)=>{
    const r=v.runners.find(r=>r.h.no===focusNo);
    const el=button(PACE[i],()=>setPace(i));
    el.append(node("b","4角 "+(r.turnRank+1)+"番手"),node("strong","試算 "+(r.finishRank+1)+"着"));
    el.setAttribute("aria-pressed",i===run.pace);
    return el;
  });
  byId("compare").replaceChildren(...cards);
  draw();
}
function setPace(value) {
  paceChoice=value;
  calculate();
}
function setFocus(value) {
  focusNo=Number(value);
  byId("focus").value=focusNo;
  refresh();
}
function cycleMark(no) {
  const list=["◎","○","▲","☆"];
  const next=list[list.indexOf(marks.get(no))+1];
  for (const [id,m] of marks) if (m===next) marks.delete(id);
  if (next) marks.set(no,next);
  else marks.delete(no);
  previousOrder="";
  draw();
}
function board(rows) {
  const finished=meters>=race.distance;
  const state=finished?"着順の一例":meters?"現在の順位":"出走馬";
  const key=state+rows.map(r=>r.h.no).join(",");
  if (key===previousOrder) return;
  previousOrder=key;
  byId("boardTitle").textContent=state;
  byId("rankTitle").textContent=finished?"着":"順";
  byId("lastTitle").textContent=meters?"4角"+(meters<run.points[3]?"想定":""):"先頭率";
  byId("board").replaceChildren(...rows.map((r,i)=>{
    const h=r.h;
    const row=node("div",undefined,"boardLine"+(h.no===focusNo?" picked":""));
    const mark=button(marks.get(h.no)||"＋",()=>cycleMark(h.no),"mark");
    mark.setAttribute("aria-label",h.name+"の印を変更");
    const name=button("",()=>setFocus(h.no),"horse");
    const no=node("span",h.no);
    no.style.background=color(h.no);
    no.style.color=ink(h.no);
    no.style.boxShadow="inset 0 0 0 1px #182f3320";
    name.title=tag(h);
    name.append(no,node("b",h.name));
    row.append(node("span",meters?i+1:"–"),mark,name,node("span",meters?(r.turnRank+1)+"位":pct(h.leader)));
    return row;
  }));
}
function commentary(rows) {
  const first=rows[0].h, next=rows[1].h;
  const picked=rows.findIndex(r=>r.h.no===focusNo);
  const leader=race.horses.find(h=>h.no===run.leader);
  const f=rows[picked];
  if (!meters) return ["発走前",tag(leader)+" が逃げる想定です。注目馬は "+f.h.name+"。"];
  if (meters>=race.distance) return ["ゴール",tag(first)+" が先着。"+f.h.name+" は4角"+(f.turnRank+1)+"番手から "+(picked+1)+"着。"];
  const phase=meters>=run.points[3]?"最後の直線":meters>=run.points[2]?"勝負どころ":meters>=run.points[1]?"中盤":"序盤";
  const message=meters>=run.points[3] && rows[1].gap<2.5?
    first.name+" と "+next.name+" が先頭を争います。":
    first.name+" が先頭、2番手は "+next.name+"。";
  return [phase,message+"　注目馬は"+(picked+1)+"番手。"];
}
function draw() {
  const rows=positions(run,meters);
  if(meters>=run.points[3]) drawStraight(rows,stride);
  else drawMap(rows);
  const [phase,message]=commentary(rows);
  byId("phase").textContent=phase;
  byId("story").textContent=message;
  byId("seek").value=meters;
  byId("meters").textContent=Math.floor(meters).toLocaleString()+" / "+race.distance.toLocaleString()+" m";
  byId("play").textContent=running?"Ⅱ　一時停止":meters>=race.distance?"▶　再走":meters?"▶　再開":"▶　発走";
  board(rows);
}
function seek(value) {
  running=false;
  meters=value;
  draw();
}
function tick(now) {
  if(!running) return;
  const dt=Math.min(.1,(now-lastTime)/1000)*Number(byId("speed").value);
  lastTime=now;
  const speed=meters<run.points[3]?run.points[3]/17:race.straight/9;
  meters=Math.min(race.distance,meters+dt*speed);
  stride=(stride+dt*1.35)%1;
  if (meters>=race.distance) running=false;
  draw();
  if (running) frame=requestAnimationFrame(tick);
}
let frame;
byId("play").onclick=()=>{
  if (meters>=race.distance) meters=0;
  running=!running;
  cancelAnimationFrame(frame);
  draw();
  if (running) {
    lastTime=performance.now();
    frame=requestAnimationFrame(tick);
  }
};
byId("again").onclick=()=>{
  seed=crypto.getRandomValues(new Uint32Array(1))[0];
  meters=0;
  calculate();
  byId("play").click();
};
byId("seek").oninput=e=>seek(Number(e.target.value));
byId("leader").onchange=calculate;
byId("focus").onchange=e=>setFocus(e.target.value);
byId("clear").onclick=()=>{marks.clear(); previousOrder=""; draw();};
races.forEach((r,i)=>byId("races").add(new Option(r.date+"　"+r.venue+" "+r.race_no+"R　"+r.title,i)));
byId("races").hidden=races.length===1;
byId("races").onchange=e=>bindRace(Number(e.target.value));
bindRace(0);
