/* NIFTY Footprint Chart — Canvas order-flow renderer */
(() => {
"use strict";
const $ = id => document.getElementById(id);
const cv = $("chart"), ctx = cv.getContext("2d"), wrap = $("chartwrap");
const hud = $("hud"), tip = $("tip"), statusEl = $("status");

const COL = {
  bg:"#0e1116", grid:"#1d2430", txt:"#c9d1d9", muted:"#7d8896",
  buy:"38,166,154", sell:"239,83,80", buyhi:"#9defe0", sellhi:"#ffb0ae",
  poc:"#f5c542", va:"rgba(110,140,220,.12)", cum:"#38bdf8", ohlcU:"#26a69a", ohlcD:"#ef5350"
};

const S = {
  symbol:null, date:null, data:null,
  view:{panX:0, barW:78, rowH:16, priceTop:0, autoPrice:true},
  mode:"imbalance", ratio:3, stackN:3,
  showPoc:true, showVa:true, showProfile:true, showCum:true,
  mouse:{x:0,y:0,in:false}, drag:null, hover:null,
  markers:[], overlays:[], t0idx:{}, signalsActive:false,
  source:"", sources:[], cap:"tick", chartType:"footprint",
};
const isCandle=()=> S.data && S.data.chart_type==="candle";
let cssW=0, cssH=0, L={};

/* ---------- data ---------- */
async function api(p){ const r=await fetch(p); return r.json(); }
function fmt(n){ n=+n; const a=Math.abs(n);
  if(a>=1e6) return (n/1e6).toFixed(1)+"M";
  if(a>=1e3) return (n/1e3).toFixed(a<1e4?1:0)+"k";
  return ""+Math.round(n); }
function sgn(n){ return (n>0?"+":"")+fmt(n); }

async function loadSources(){
  const r=await api("/api/sources"); S.sources=r.sources;
  const sel=$("source"); sel.innerHTML="";
  r.sources.forEach(s=>{ const o=document.createElement("option"); o.value=s.id;
    o.textContent=s.label; sel.appendChild(o); });
  S.source = r.active; sel.value=r.active;
  applyCapability();
}
function curSource(){ return S.sources.find(s=>s.id===S.source) || {capability:"tick"}; }
function applyCapability(){
  S.cap = curSource().capability;
  const ct=$("ctype");
  // bar sources can't do footprint
  ct.querySelector('option[value="footprint"]').disabled = (S.cap!=="tick");
  if(S.cap!=="tick"){ S.chartType="candle"; ct.value="candle"; }
  applyChartTypeUI();
}
function applyChartTypeUI(){
  const fp = (S.chartType==="footprint");
  ["box","mode","ratio","stack"].forEach(id=>{ const e=$(id); if(e) e.closest(".grp").style.display=fp?"":"none"; });
  const tg=$("tPoc"); if(tg) tg.closest(".grp").style.display=fp?"":"none";
  const lg=document.querySelector(".legend"); if(lg) lg.style.display=fp?"":"none";
  // Date picks a single session — only meaningful for the footprint chart.
  // Candlestick shows the full history, so the Date selector is hidden there.
  $("date").closest(".grp").style.display = fp ? "" : "none";
}
async function loadSymbols(q){
  const r=await api("/api/symbols?limit=60&source="+encodeURIComponent(S.source)+"&q="+encodeURIComponent(q||""));
  const box=$("symlist"); box.innerHTML="";
  r.symbols.forEach(s=>{
    const d=document.createElement("div");
    d.innerHTML=`<b>${s.id}</b> <span class="tag">${s.label}</span>`;
    d.onclick=()=>{ box.style.display="none"; $("symsearch").value=s.label; S.label=s.label; selectSymbol(s.id); };
    box.appendChild(d);
  });
  box.style.display = r.symbols.length? "block":"none";
}
async function selectSymbol(id){
  S.symbol=id; statusEl.textContent="loading…";
  const r=await api("/api/dates?symbol="+encodeURIComponent(id)+"&source="+encodeURIComponent(S.source));
  const sel=$("date"); sel.innerHTML="";
  r.dates.forEach(d=>{ const o=document.createElement("option"); o.value=d; o.textContent=d; sel.appendChild(o); });
  if(r.dates.length) sel.value=r.dates[r.dates.length-1];
  await loadChart();
}
async function loadChart(){
  if(!S.symbol) return;
  if(S.chartType==="candle") await loadCandles(); else await loadFootprint();
}
async function loadCandles(){
  const iv=$("interval").value;
  statusEl.textContent="loading candles…";
  // Candlestick shows the FULL available history (whole contract life / all dates),
  // not a single session — that is the footprint chart's job. Scroll/zoom to navigate.
  const d=await api(`/api/candles?symbol=${encodeURIComponent(S.symbol)}&interval=${iv}&source=${encodeURIComponent(S.source)}`);
  S.data=d;
  if(d.error||!d.bars||!d.bars.length){ statusEl.textContent=d.error||"no data"; S.data=null; draw(); return; }
  S.t0idx={}; d.bars.forEach((b,i)=>{ S.t0idx[b.t0]=i; }); S.markers=[]; S.overlays=[];
  autoFit(); draw();
  const span=d.bars.length>1?` · ${d.bars[0].date}→${d.bars[d.bars.length-1].date}`:"";
  statusEl.textContent=`${d.bars.length} candles · ${S.symbol} · ${iv}s${span}${d.has_orderflow?"":" · OHLCV (no order flow)"}`;
  if(S.signalsActive) await showSignals();   // re-plot active strategy for the new view
}
async function loadFootprint(){
  if(!S.symbol) return;
  S.date=$("date").value;
  const iv=$("interval").value, box=$("box").value||0;
  statusEl.textContent="aggregating…";
  const d=await api(`/api/footprint?symbol=${encodeURIComponent(S.symbol)}&date=${S.date}&interval=${iv}&box=${box}&source=${encodeURIComponent(S.source)}`);
  S.data=d;
  $("boxauto").textContent = d.box? `auto=${d.box}`:"";
  if(d.error || !d.bars || !d.bars.length){ statusEl.textContent=d.error||"no data"; S.data=null; draw(); return; }
  S.t0idx={}; d.bars.forEach((b,i)=>{ S.t0idx[b.t0]=i; });
  S.markers=[]; S.overlays=[];   // clear overlays on new data
  autoFit(); draw();
  statusEl.textContent=`${d.bars.length} bars · box ${d.box} · sessΔ ${sgn(d.session_delta)} · vol ${fmt(d.session_volume)}`;
  if(S.signalsActive) await showSignals();   // re-plot active strategy for the new view
}

/* ---------- view ---------- */
function priceRangeVisible(){
  const d=S.data; let lo=Infinity,hi=-Infinity;
  for(let i=firstVisible();i<=lastVisible();i++){ const b=d.bars[i]; if(!b)continue;
    const l=(b.low!=null?b.low:b.close), h=(b.high!=null?b.high:b.close);
    if(l<lo)lo=l; if(h>hi)hi=h; }
  if(!isFinite(lo)||!isFinite(hi)) return [d.price_min,d.price_max];
  return [lo,hi];
}
function applyPriceFit(lo,hi){
  const d=S.data, ch=L.chartBottom-L.chartTop;
  if(lo===hi){ lo-=d.box; hi+=d.box; }
  const span=(hi-lo)/d.box + 4;
  // candles use a tiny price-box, so allow much smaller rows to fit the range
  S.view.rowH = isCandle() ? Math.max(0.02, ch/span) : Math.max(4, Math.min(50, ch/span));
  S.view.priceTop = hi + 2*d.box;
}
// Fit price to the VISIBLE bars (not full history) so a decayed/zoomed view isn't
// squished by far-off extremes, and (re)enable auto-follow of the price axis.
function fitPrice(){ if(!S.data) return; const [lo,hi]=priceRangeVisible(); applyPriceFit(lo,hi); S.view.autoPrice=true; }
function fitTime(){
  const d=S.data; if(!d) return; const cw=L.chartRight-L.chartLeft;
  if(isCandle()){
    const want=Math.min(d.bars.length, 140);
    S.view.barW=Math.max(3, Math.min(40, cw/want));
  } else {
    const vis=Math.min(d.bars.length, Math.max(8, Math.floor(cw/78)));
    S.view.barW=Math.max(34, Math.min(160, cw/vis));
  }
  S.view.panX=Math.max(0, d.bars.length - cw/S.view.barW);
}
function autoFit(){ if(!S.data) return; computeLayout(); fitTime(); fitPrice(); }
function computeLayout(){
  const w=cssW, h=cssH, cndl=isCandle();
  const profW=(!cndl && S.showProfile)?100:0, axisW=58, timeH=22;
  const footerH=cndl?0:16;
  const cumH=cndl?74:(S.showCum?74:0);   // candle reuses this strip for a volume histogram
  const chartTop=6, chartLeft=6;
  const chartRight=w-axisW-profW;
  const chartBottom=h-timeH-cumH-footerH;
  L={w,h,chartLeft,chartTop,chartRight,chartBottom,
     profX:chartRight, profW, axisX:chartRight+profW, axisW,
     footerTop:chartBottom, footerH, cumTop:chartBottom+footerH, cumH, timeTop:h-timeH, timeH};
}
const V=()=>S.view;
const box=()=>S.data.box;
function barX(i){ return L.chartLeft + (i - V().panX)*V().barW; }
function priceToY(p){ return L.chartTop + (V().priceTop - p)/box()*V().rowH; }
function yToPrice(y){ return V().priceTop - (y-L.chartTop)/V().rowH*box(); }

/* ---------- draw ---------- */
function resize(){
  const dpr=window.devicePixelRatio||1, r=wrap.getBoundingClientRect();
  cv.width=Math.round(r.width*dpr); cv.height=Math.round(r.height*dpr);
  cv.style.width=r.width+"px"; cv.style.height=r.height+"px";
  ctx.setTransform(dpr,0,0,dpr,0,0); cssW=r.width; cssH=r.height;
  computeLayout(); draw();
}
function clipRect(x,t,w,h){ ctx.save(); ctx.beginPath(); ctx.rect(x,t,w,h); ctx.clip(); }
function priceStep(px){ return niceStep(px/V().rowH*box()); }  // price step ~px apart

function draw(){
  computeLayout();
  // auto price axis: continuously fit the visible bars unless the user set it manually
  if(S.data && S.view.autoPrice){ const [lo,hi]=priceRangeVisible(); applyPriceFit(lo,hi); }
  ctx.clearRect(0,0,cssW,cssH);
  ctx.fillStyle=COL.bg; ctx.fillRect(0,0,cssW,cssH);
  if(!S.data){ ctx.fillStyle=COL.muted; ctx.font="13px sans-serif";
    ctx.fillText("Select a symbol to load footprint", 20, 40); return; }
  drawPriceGrid();
  clipRect(L.chartLeft,L.chartTop,L.chartRight-L.chartLeft,L.chartBottom-L.chartTop);
  if(isCandle()) drawCandles();
  else if(S.mode==="imbalance") drawImbalance(); else drawBars();
  ctx.restore();
  if(isCandle()){ drawVolumePanel(); }
  else { drawFooter(); if(S.showCum) drawCumDelta(); if(S.showProfile) drawProfile(); }
  drawPriceAxis(); drawTimeAxis();
  drawOverlays();
  drawMarkers();
  drawCrosshair(); drawHud();
}

const OVCOL=["#f5c542","#38bdf8","#c084fc","#34d399","#fb7185","#f97316"];
function drawOverlays(){
  if(!S.overlays||!S.overlays.length||!S.data) return;
  clipRect(L.chartLeft,L.chartTop,L.chartRight-L.chartLeft,L.chartBottom-L.chartTop);
  S.overlays.forEach((ov,oi)=>{
    const col=OVCOL[oi%OVCOL.length];
    ctx.strokeStyle=col; ctx.lineWidth=1.6; ctx.beginPath();
    let started=false, lastX=0,lastY=0;
    for(const pt of ov.points){
      const i=S.t0idx[pt.t0]; if(i===undefined){ started=false; continue; }
      const x=barX(i)+V().barW/2, y=priceToY(pt.v);
      if(!started){ ctx.moveTo(x,y); started=true; } else ctx.lineTo(x,y);
      lastX=x; lastY=y;
    }
    ctx.stroke();
    if(started){ ctx.fillStyle=col; ctx.font="10px sans-serif"; ctx.textAlign="left"; ctx.textBaseline="middle";
      ctx.fillText(ov.name, Math.min(lastX+4,L.chartRight-40), lastY); }
  });
  ctx.restore();
}

/* ---------- candlestick chart (any source) ---------- */
function drawCandles(){
  const colW=V().barW, bodyW=Math.max(1,Math.min(colW*0.7, colW-2));
  for(let i=firstVisible();i<=lastVisible();i++){
    const b=S.data.bars[i]; if(!b) continue;
    const x0=barX(i); if(x0>L.chartRight||x0+colW<L.chartLeft) continue;
    const cx=x0+colW/2, up=b.close>=b.open, col=up?"#26a69a":"#ef5350";
    ctx.strokeStyle=col; ctx.fillStyle=col; ctx.lineWidth=Math.max(1,Math.min(2,colW*0.12));
    ctx.beginPath(); ctx.moveTo(cx,priceToY(b.high)); ctx.lineTo(cx,priceToY(b.low)); ctx.stroke();
    const yt=priceToY(Math.max(b.open,b.close)), yb=priceToY(Math.min(b.open,b.close));
    ctx.fillRect(cx-bodyW/2, yt, bodyW, Math.max(1,yb-yt));
  }
}
function drawVolumePanel(){
  const t=L.cumTop, h=L.cumH; ctx.fillStyle="#0b0f15"; ctx.fillRect(L.chartLeft,t,L.chartRight-L.chartLeft,h);
  let mx=1; for(let i=firstVisible();i<=lastVisible();i++){ const b=S.data.bars[i]; if(b&&b.volume>mx)mx=b.volume; }
  const colW=V().barW, bw=Math.max(1,colW*0.7);
  for(let i=firstVisible();i<=lastVisible();i++){ const b=S.data.bars[i]; if(!b)continue;
    const x0=barX(i); if(x0>L.chartRight||x0+colW<L.chartLeft) continue;
    const vh=(b.volume/mx)*(h-6), up=b.close>=b.open;
    ctx.fillStyle=up?"rgba(38,166,154,.6)":"rgba(239,83,80,.6)";
    ctx.fillRect(x0+colW/2-bw/2, t+h-vh, bw, vh); }
  ctx.fillStyle=COL.muted; ctx.font="9px sans-serif"; ctx.textAlign="left"; ctx.textBaseline="top";
  ctx.fillText("Volume  max "+fmt(mx), L.chartLeft+4, t+2);
  ctx.strokeStyle=COL.grid; ctx.strokeRect(L.chartLeft,t,L.chartRight-L.chartLeft,h);
}
function barLabel(b){
  return (isCandle() && S.data.interval_sec>=86400) ? b.date.slice(5) : b.t;
}

function drawMarkers(){
  if(!S.markers||!S.markers.length||!S.data) return;
  clipRect(L.chartLeft,L.chartTop,L.chartRight-L.chartLeft,L.chartBottom-L.chartTop);
  for(const m of S.markers){
    const i=S.t0idx[m.t0]; if(i===undefined) continue;
    const x=barX(i)+V().barW/2, y=priceToY(m.price);
    ctx.lineWidth=1.5;
    if(m.type==="long_entry"){ ctx.fillStyle="#1dd982";
      ctx.beginPath(); ctx.moveTo(x,y+4); ctx.lineTo(x-6,y+15); ctx.lineTo(x+6,y+15); ctx.closePath(); ctx.fill(); }
    else if(m.type==="short_entry"){ ctx.fillStyle="#ff5a5a";
      ctx.beginPath(); ctx.moveTo(x,y-4); ctx.lineTo(x-6,y-15); ctx.lineTo(x+6,y-15); ctx.closePath(); ctx.fill(); }
    else { ctx.strokeStyle="#d7dde7"; ctx.beginPath();
      ctx.moveTo(x-4,y-4); ctx.lineTo(x+4,y+4); ctx.moveTo(x+4,y-4); ctx.lineTo(x-4,y+4); ctx.stroke(); }
  }
  ctx.restore();
}

function firstVisible(){ return Math.max(0, Math.floor(V().panX)); }
function lastVisible(){ return Math.min(S.data.bars.length-1, Math.ceil(V().panX + (L.chartRight-L.chartLeft)/V().barW)); }

function visibleMaxCell(){
  let m=1;
  for(let i=firstVisible();i<=lastVisible();i++){
    const b=S.data.bars[i]; if(!b) continue;
    for(const c of b.cells){ const v=S.mode==="delta"?Math.abs(c.ask-c.bid):(c.ask+c.bid); if(v>m)m=v; }
  }
  return m;
}

function drawPriceGrid(){
  ctx.strokeStyle=COL.grid; ctx.lineWidth=1; ctx.font="10px sans-serif";
  const step=priceStep(28);
  const pTop=yToPrice(L.chartTop), pBot=yToPrice(L.chartBottom);
  let p=Math.ceil(pBot/step)*step;
  for(; p<=pTop; p+=step){
    const y=priceToY(p); if(y<L.chartTop||y>L.chartBottom) continue;
    ctx.beginPath(); ctx.moveTo(L.chartLeft,y); ctx.lineTo(L.chartRight,y); ctx.stroke();
  }
}
function niceStep(raw){
  const pow=Math.pow(10,Math.floor(Math.log10(raw)));
  const n=raw/pow; let m=1; if(n>5)m=10; else if(n>2)m=5; else if(n>1)m=2;
  return Math.max(box(), m*pow);
}

/* ---- GoCharting-style IMBALANCE footprint (sell|candle|buy + imbalance boxes) ---- */
function rrect(x,y,w,h,r){
  if(ctx.roundRect){ ctx.beginPath(); ctx.roundRect(x,y,w,h,r); return; }
  ctx.beginPath(); ctx.moveTo(x+r,y); ctx.arcTo(x+w,y,x+w,y+h,r);
  ctx.arcTo(x+w,y+h,x,y+h,r); ctx.arcTo(x,y+h,x,y,r); ctx.arcTo(x,y,x+w,y,r); ctx.closePath();
}
function drawCandle(cx,w,b){
  const up=b.close>=b.open, col=up?"#26a69a":"#ef5350";
  ctx.strokeStyle=col; ctx.lineWidth=Math.max(1,Math.min(2.4,w*0.16));
  ctx.beginPath(); ctx.moveTo(cx,priceToY(b.high)); ctx.lineTo(cx,priceToY(b.low)); ctx.stroke();
  const yo=priceToY(b.open), yc=priceToY(b.close);
  const top=Math.min(yo,yc), h=Math.max(2,Math.abs(yo-yc));
  ctx.fillStyle=col; ctx.fillRect(cx-w/2,top,w,h);
  ctx.strokeStyle="rgba(0,0,0,.45)"; ctx.lineWidth=1; ctx.strokeRect(cx-w/2,top,w,h);
}
function stackedRuns(cells,flags,bx,k){
  const n=cells.length,out=new Array(n).fill(false); let i=0;
  while(i<n){ if(!flags[i]){i++;continue;} let j=i;
    while(j+1<n && flags[j+1] && Math.abs(cells[j+1].p-cells[j].p-bx)<1e-6) j++;
    if(j-i+1>=k) for(let t=i;t<=j;t++) out[t]=true; i=j+1; }
  return out;
}
function drawNum(cx,y,candleW,fs,val,side,color){
  const txt=fmt(val), tw=ctx.measureText(txt).width;
  const tx = side==="L" ? cx-candleW/2-4 : cx+candleW/2+4;
  const h=Math.min(V().rowH-1, fs+5);
  if(color){
    const bx = side==="L" ? tx-tw-3 : tx-3;
    rrect(bx, y-h/2, tw+6, h, 2.5); ctx.fillStyle=color; ctx.fill();
    ctx.fillStyle="#fff";
  } else ctx.fillStyle = side==="L" ? "#caa9a9" : "#a6cbc3";
  ctx.textAlign = side==="L" ? "right" : "left";
  ctx.fillText(txt, tx, y);
}
function drawImbalance(){
  const d=S.data, rowH=V().rowH, colW=V().barW, bx=box();
  const showNum = colW>=58 && rowH>=10;
  const candleW = Math.max(5, Math.min(18, colW*0.16));
  const fs = rowH>=14?11:(rowH>=11?10:9);
  ctx.textBaseline="middle"; ctx.font=fs+"px monospace";
  for(let i=firstVisible();i<=lastVisible();i++){
    const b=d.bars[i]; if(!b) continue;
    const x0=barX(i); if(x0>L.chartRight||x0+colW<L.chartLeft) continue;
    const cx=x0+colW/2;
    const cells=b.cells.slice().sort((a,c)=>a.p-c.p), n=cells.length, map={};
    for(const c of cells) map[c.p.toFixed(2)]=c;
    const buyImb=new Array(n), sellImb=new Array(n);
    for(let k=0;k<n;k++){ const c=cells[k];
      const below=map[(c.p-bx).toFixed(2)], above=map[(c.p+bx).toFixed(2)];
      buyImb[k]  = c.ask>0 && c.ask >= S.ratio*Math.max(1, below?below.bid:0);
      sellImb[k] = c.bid>0 && c.bid >= S.ratio*Math.max(1, above?above.ask:0);
    }
    const stkBuy=stackedRuns(cells,buyImb,bx,S.stackN), stkSell=stackedRuns(cells,sellImb,bx,S.stackN);
    if(S.showVa && b.va_low!=null){ const yT=priceToY(b.va_high)-rowH/2, yB=priceToY(b.va_low)+rowH/2;
      ctx.fillStyle=COL.va; ctx.fillRect(x0+1,yT,colW-2,yB-yT); }
    for(let k=0;k<n;k++){ const c=cells[k], y=priceToY(c.p);
      if(y<L.chartTop-rowH||y>L.chartBottom+rowH) continue;
      const sc = sellImb[k] ? (stkSell[k]?"#e8a33d":"rgba(239,83,80,.92)") : null;
      const bc = buyImb[k]  ? (stkBuy[k] ?"#e8a33d":"rgba(38,166,154,.92)") : null;
      if(showNum){ drawNum(cx,y,candleW,fs,c.bid,"L",sc); drawNum(cx,y,candleW,fs,c.ask,"R",bc); }
      else { if(sc){ctx.fillStyle=sc;ctx.fillRect(cx-candleW/2-5,y-rowH/2+1,4,Math.max(1,rowH-2));}
             if(bc){ctx.fillStyle=bc;ctx.fillRect(cx+candleW/2+1,y-rowH/2+1,4,Math.max(1,rowH-2));} }
      if(S.showPoc && b.poc!=null && Math.abs(c.p-b.poc)<1e-6){
        ctx.strokeStyle=COL.poc; ctx.lineWidth=1.3; ctx.strokeRect(x0+1.5,y-rowH/2+0.5,colW-3,rowH-1); }
    }
    drawCandle(cx,candleW,b);
  }
}

function drawBars(){
  const d=S.data, maxV=visibleMaxCell(), rowH=V().rowH, colW=V().barW, bx=box();
  // reserve a left lane for a CLEARLY VISIBLE candlestick; cells fill the rest
  const laneW = Math.max(7, Math.min(16, colW*0.16));
  const cellX = laneW + 1, cellW = Math.max(2, colW - laneW - 2);
  const showTxt = rowH>=11 && cellW>=40, showSplit = cellW>=62;
  ctx.textBaseline="middle";
  for(let i=firstVisible();i<=lastVisible();i++){
    const b=d.bars[i]; if(!b) continue;
    const x0=barX(i); if(x0>L.chartRight||x0+colW<L.chartLeft) continue;
    const bx0=x0+cellX, bcx=bx0+cellW/2;
    if(S.showVa && b.va_low!=null){
      const yT=priceToY(b.va_high)-rowH/2, yB=priceToY(b.va_low)+rowH/2;
      ctx.fillStyle=COL.va; ctx.fillRect(bx0,yT,cellW,yB-yT);
    }
    const map={}; for(const c of b.cells) map[c.p.toFixed(2)]=c;
    for(const c of b.cells){
      const y=priceToY(c.p), top=y-rowH/2; if(top>L.chartBottom||top+rowH<L.chartTop) continue;
      const tot=c.ask+c.bid, frac=Math.min(1,tot/maxV);
      const askImb = c.ask>0 && c.ask >= S.ratio*Math.max(1,(map[(c.p-bx).toFixed(2)]||{}).bid||0);
      const bidImb = c.bid>0 && c.bid >= S.ratio*Math.max(1,(map[(c.p+bx).toFixed(2)]||{}).ask||0);
      if(S.mode==="delta"){
        const dl=c.ask-c.bid, f=Math.min(1,Math.abs(dl)/maxV);
        ctx.fillStyle=`rgba(${dl>=0?COL.buy:COL.sell},${0.12+0.55*f})`;
        ctx.fillRect(bx0,top,cellW,rowH);
        if(showTxt){ ctx.font=(rowH>=13?"10px":"9px")+" monospace";
          ctx.fillStyle=dl>=0?COL.buyhi:COL.sellhi; ctx.textAlign="center"; ctx.fillText(sgn(dl),bcx,y); }
      } else if(S.mode==="volume"){
        ctx.fillStyle=`rgba(120,140,200,${0.10+0.6*frac})`; ctx.fillRect(bx0,top,cellW,rowH);
        if(showTxt){ ctx.font=(rowH>=13?"10px":"9px")+" monospace";
          ctx.fillStyle=COL.txt; ctx.textAlign="center"; ctx.fillText(fmt(tot),bcx,y); }
      } else { // bidask
        const half=cellW/2;
        ctx.fillStyle=`rgba(${COL.sell},${0.10+0.5*Math.min(1,c.bid/maxV)})`; ctx.fillRect(bx0,top,half,rowH);
        ctx.fillStyle=`rgba(${COL.buy},${0.10+0.5*Math.min(1,c.ask/maxV)})`; ctx.fillRect(bx0+half,top,half,rowH);
        if(bidImb){ ctx.strokeStyle=COL.sellhi; ctx.lineWidth=1.4; ctx.strokeRect(bx0+0.5,top+1,half-1,rowH-2); }
        if(askImb){ ctx.strokeStyle=COL.buyhi; ctx.lineWidth=1.4; ctx.strokeRect(bx0+half+0.5,top+1,half-1,rowH-2); }
        if(showTxt){ ctx.font=(rowH>=13?"10px":"9px")+" monospace";
          if(showSplit){
            ctx.fillStyle=bidImb?COL.sellhi:"#d8b6b6"; ctx.textAlign="right"; ctx.fillText(fmt(c.bid),bx0+half-2,y);
            ctx.fillStyle=askImb?COL.buyhi:"#aed8d2"; ctx.textAlign="left"; ctx.fillText(fmt(c.ask),bx0+half+3,y);
          } else { ctx.fillStyle=c.ask>=c.bid?"#aed8d2":"#d8b6b6"; ctx.textAlign="center";
            ctx.fillText(fmt(c.ask)+"·"+fmt(c.bid),bcx,y); }
        }
      }
      if(S.showPoc && b.poc!=null && Math.abs(c.p-b.poc)<1e-6){
        ctx.strokeStyle=COL.poc; ctx.lineWidth=1.5; ctx.strokeRect(bx0,top,cellW,rowH);
      }
    }
    // clearly visible candlestick in the left lane
    drawCandle(x0+laneW/2, Math.max(4,laneW-3), b);
    ctx.strokeStyle="rgba(255,255,255,.04)"; ctx.beginPath();
    ctx.moveTo(x0,L.chartTop); ctx.lineTo(x0,L.chartBottom); ctx.stroke();
  }
}

function drawFooter(){
  ctx.fillStyle="#0c1118"; ctx.fillRect(L.chartLeft,L.footerTop,L.chartRight-L.chartLeft,L.footerH);
  ctx.font="10px monospace"; ctx.textAlign="center"; ctx.textBaseline="middle";
  // thin out delta labels so they never collide: keep ~46px between them (a "+5.8M" is ~34px)
  const every=Math.max(1,Math.ceil(46/V().barW));
  for(let i=firstVisible();i<=lastVisible();i++){
    if(i%every) continue;
    const b=S.data.bars[i]; if(!b) continue; const x0=barX(i); if(x0>L.chartRight||x0+V().barW<L.chartLeft) continue;
    ctx.fillStyle=b.delta>=0?COL.buyhi:COL.sellhi;
    ctx.fillText(sgn(b.delta), x0+V().barW/2, L.footerTop+L.footerH/2);
  }
  ctx.strokeStyle=COL.grid; ctx.beginPath(); ctx.moveTo(L.chartLeft,L.footerTop); ctx.lineTo(L.chartRight,L.footerTop); ctx.stroke();
}

function drawCumDelta(){
  const t=L.cumTop, h=L.cumH; ctx.fillStyle="#0b0f15"; ctx.fillRect(L.chartLeft,t,L.chartRight-L.chartLeft,h);
  let lo=Infinity,hi=-Infinity;
  for(let i=firstVisible();i<=lastVisible();i++){ const b=S.data.bars[i]; if(!b)continue; lo=Math.min(lo,b.cum_delta); hi=Math.max(hi,b.cum_delta);}
  if(!isFinite(lo)) return; if(lo===hi){lo-=1;hi+=1;}
  const pad=(hi-lo)*0.1; lo-=pad; hi+=pad;
  const yOf=v=>t+h-(v-lo)/(hi-lo)*h;
  // zero line
  if(lo<0&&hi>0){ ctx.strokeStyle="rgba(255,255,255,.12)"; ctx.beginPath(); ctx.moveTo(L.chartLeft,yOf(0)); ctx.lineTo(L.chartRight,yOf(0)); ctx.stroke(); }
  ctx.strokeStyle=COL.cum; ctx.lineWidth=1.4; ctx.beginPath(); let started=false;
  for(let i=firstVisible();i<=lastVisible();i++){ const b=S.data.bars[i]; if(!b)continue;
    const x=barX(i)+V().barW/2, y=yOf(b.cum_delta); if(!started){ctx.moveTo(x,y);started=true;} else ctx.lineTo(x,y); }
  ctx.stroke();
  ctx.fillStyle=COL.muted; ctx.font="9px sans-serif"; ctx.textAlign="left"; ctx.textBaseline="top";
  ctx.fillText("Cumulative Δ  "+fmt(hi), L.chartLeft+4, t+2);
  ctx.textBaseline="bottom"; ctx.fillText(fmt(lo), L.chartLeft+4, t+h-2);
  ctx.strokeStyle=COL.grid; ctx.strokeRect(L.chartLeft,t,L.chartRight-L.chartLeft,h);
}

function drawProfile(){
  const d=S.data, x=L.profX, w=L.profW; ctx.fillStyle="#0c1118"; ctx.fillRect(x,L.chartTop,w,L.chartBottom-L.chartTop);
  let mx=1, pocP=null, pocV=-1;
  for(const r of d.profile){ const tot=r.ask+r.bid; if(tot>mx)mx=tot; if(tot>pocV){pocV=tot;pocP=r.p;} }
  const rowH=Math.max(1.5,V().rowH);
  for(const r of d.profile){ const y=priceToY(r.p); if(y<L.chartTop-2||y>L.chartBottom+2) continue;
    const top=y-rowH/2, bw=(r.ask+r.bid)/mx*(w-6);
    const askw=r.ask/(r.ask+r.bid||1)*bw;
    ctx.fillStyle=`rgba(${COL.sell},.6)`; ctx.fillRect(x+2,top,bw-askw,Math.max(1,rowH-1));
    ctx.fillStyle=`rgba(${COL.buy},.6)`; ctx.fillRect(x+2+(bw-askw),top,askw,Math.max(1,rowH-1));
    if(Math.abs(r.p-pocP)<1e-6){ ctx.fillStyle=COL.poc; ctx.fillRect(x,top,2,Math.max(1,rowH-1)); }
  }
  ctx.fillStyle=COL.muted; ctx.font="9px sans-serif"; ctx.textAlign="left"; ctx.textBaseline="top";
  ctx.fillText("Volume Profile", x+3, L.chartTop+2);
  ctx.strokeStyle=COL.grid; ctx.strokeRect(x,L.chartTop,w,L.chartBottom-L.chartTop);
}

function drawPriceAxis(){
  const x=L.axisX; ctx.fillStyle="#0c1118"; ctx.fillRect(x,0,L.axisW,cssH);
  ctx.fillStyle=COL.muted; ctx.font="10px sans-serif"; ctx.textAlign="left"; ctx.textBaseline="middle";
  const step=priceStep(28);
  const pTop=yToPrice(L.chartTop), pBot=yToPrice(L.chartBottom);
  let p=Math.ceil(pBot/step)*step;
  for(; p<=pTop; p+=step){ const y=priceToY(p); if(y<L.chartTop||y>L.chartBottom)continue;
    ctx.fillText(p.toFixed(2), x+4, y); }
}
function drawTimeAxis(){
  const y=L.timeTop; ctx.fillStyle="#0c1118"; ctx.fillRect(0,y,cssW,L.timeH);
  ctx.font="10px sans-serif"; ctx.textAlign="center"; ctx.textBaseline="middle";
  const bars=S.data.bars, fv=firstVisible(), lv=lastVisible();
  if(!bars[fv]||!bars[lv]) return;
  // If the visible range spans >1 day, label day boundaries with the date; within a
  // single day, label the time. A pixel-gap guard guarantees labels never overlap.
  const multi=bars[fv].date!==bars[lv].date;
  let prevDate=null, lastX=-1e9;
  for(let i=fv;i<=lv;i++){
    const b=bars[i]; if(!b) continue;
    const x=barX(i)+V().barW/2;
    const dayChange=b.date!==prevDate; prevDate=b.date;
    if(x<L.chartLeft||x>L.chartRight) continue;
    let text,col=COL.muted;
    if(multi){ if(!dayChange) continue; text=b.date.slice(5); col="#aab4c2"; }
    else { text=barLabel(b); }
    if(x-lastX<52) continue;
    ctx.fillStyle=col; ctx.fillText(text,x,y+L.timeH/2); lastX=x;
  }
}

function drawCrosshair(){
  if(!S.mouse.in) return; const {x,y}=S.mouse;
  if(x>L.chartRight||y>L.chartBottom) {}
  ctx.save(); ctx.strokeStyle="rgba(200,210,225,.35)"; ctx.setLineDash([4,4]); ctx.lineWidth=1;
  ctx.beginPath(); ctx.moveTo(L.chartLeft,y); ctx.lineTo(L.axisX,y); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(x,L.chartTop); ctx.lineTo(x,L.timeTop); ctx.stroke();
  ctx.restore();
  // price label
  if(y>=L.chartTop&&y<=L.chartBottom){ const p=yToPrice(y);
    ctx.fillStyle=COL.accent||"#3b82f6"; ctx.fillStyle="#26405f"; ctx.fillRect(L.axisX,y-8,L.axisW,16);
    ctx.fillStyle="#dfe8f3"; ctx.font="10px sans-serif"; ctx.textAlign="left"; ctx.textBaseline="middle";
    ctx.fillText(p.toFixed(2),L.axisX+4,y); }
  // time label
  const i=Math.floor(V().panX+(x-L.chartLeft)/V().barW); const b=S.data.bars[i];
  if(b){ const lx=barX(i)+V().barW/2; ctx.fillStyle="#26405f"; ctx.fillRect(lx-26,L.timeTop,52,L.timeH);
    ctx.fillStyle="#dfe8f3"; ctx.textAlign="center"; ctx.fillText(barLabel(b),lx,L.timeTop+L.timeH/2); }
}

function drawHud(){
  const d=S.data; const i=S.hover!=null?S.hover:lastVisible(); const b=d.bars[i];
  const tf=$("interval").selectedOptions[0].text;
  if(isCandle()){
    let h=`<b>${S.symbol||""}</b> (${tf}) · ${S.label||""}`;
    if(b){ const up=b.close>=b.open;
      h+=`<br>${b.date} ${b.t}  O ${b.open} H ${b.high} L ${b.low} C <span class="${up?'pos':'neg'}">${b.close}</span>`;
      h+=`<br>Vol ${fmt(b.volume)}${b.delta!=null?` · Δ <span class="${b.delta>=0?'pos':'neg'}">${sgn(b.delta)}</span>`:""}`;
      h+=`<br><span style="color:#7d8896">candlestick · no order-flow${d.has_orderflow?" panels":""}</span>`; }
    hud.innerHTML=h; return;
  }
  let h=`<b>${S.symbol||""}</b> (${tf}) · ${d.date}${b?" "+b.t:""}`;
  if(b){
    const oi=b.oi!=null?fmt(b.oi):"-";
    const MODE_LABEL={imbalance:"IMBALANCE",bidask:"BID×ASK",delta:"DELTA",volume:"VOLUME"};
    h+=`<br><b style="color:#9aa">${MODE_LABEL[S.mode]||"FOOTPRINT"}</b> O <span class="neg">${b.open}</span> H ${b.high} L ${b.low} C <span class="${b.close>=b.open?'pos':'neg'}">${b.close}</span> OI ${oi}`;
    h+=`<br>Δ <span class="${b.delta>=0?'pos':'neg'}">${sgn(b.delta)}</span> · VWAP <span style="color:#b794f6">${b.vwap??'-'}</span> · POC <span style="color:#f5c542">${b.poc??'-'}</span> · Trades Buy <span class="pos">${b.buy_trades??0}</span> Sell <span class="neg">${b.sell_trades??0}</span> Total ${b.n_ticks??0}`;
    h+=`<br>VOL ${fmt(b.volume)} · Buy <span class="pos">${fmt(b.buy_vol||0)}</span> · Sell <span class="neg">${fmt(b.sell_vol||0)}</span> · cumΔ <span class="${b.cum_delta>=0?'pos':'neg'}">${sgn(b.cum_delta)}</span> · VA ${b.va_low}–${b.va_high}`;
  }
  hud.innerHTML=h;
}

/* ---------- interaction ----------
   Zoom: wheel = time zoom · Shift+wheel = price zoom · Ctrl+wheel = both.
   Drag chart = pan · drag PRICE axis (right) = stretch vertically ·
   drag TIME axis (bottom) = stretch horizontally · dbl-click axis = fit that axis. */
function pos(e){ const r=cv.getBoundingClientRect(); return {x:e.clientX-r.left, y:e.clientY-r.top}; }
function zoomX(f,ax){ const b=S.view.panX+(ax-L.chartLeft)/S.view.barW;
  S.view.barW=Math.max(6,Math.min(360,S.view.barW*f)); S.view.panX=b-(ax-L.chartLeft)/S.view.barW; }
function zoomY(f,ay){ const p=yToPrice(ay); S.view.rowH=Math.max(0.05,Math.min(200,S.view.rowH*f));
  S.view.priceTop=p+(ay-L.chartTop)/S.view.rowH*box(); }
cv.addEventListener("wheel",e=>{ if(!S.data)return; e.preventDefault(); const m=pos(e);
  const f=Math.exp(-e.deltaY*0.0016);
  if(e.shiftKey){ S.view.autoPrice=false; zoomY(f,m.y); }            // manual price zoom
  else if(e.ctrlKey||e.metaKey){ S.view.autoPrice=false; zoomX(f,m.x); zoomY(f,m.y); }
  else zoomX(f,m.x);                                                 // time zoom keeps auto price
  draw();
},{passive:false});
function regionAt(m){ if(m.x>=L.chartRight) return "scaleY"; if(m.y>=L.timeTop) return "scaleX"; return "pan"; }
cv.addEventListener("mousedown",e=>{ if(!S.data)return; const m=pos(e);
  const cy=(L.chartTop+L.chartBottom)/2, cx=(L.chartLeft+L.chartRight)/2;
  const mode=regionAt(m);
  if(mode==="scaleY") S.view.autoPrice=false;   // dragging the price axis = manual scale
  S.drag={mode, x:m.x, y:m.y, panX:S.view.panX, priceTop:S.view.priceTop,
          rowH:S.view.rowH, barW:S.view.barW,
          cPrice:yToPrice(cy), cBar:S.view.panX+(cx-L.chartLeft)/S.view.barW};
  updateCursor(m);
});
window.addEventListener("mouseup",()=>{ S.drag=null; cv.style.cursor="crosshair"; });
cv.addEventListener("dblclick",e=>{ if(!S.data)return; const m=pos(e); const r=regionAt(m);
  if(r==="scaleY") fitPrice(); else if(r==="scaleX") fitTime(); else autoFit(); draw(); });
function updateCursor(m){
  if(S.drag) cv.style.cursor = S.drag.mode==="pan"?"grabbing":(S.drag.mode==="scaleY"?"ns-resize":"ew-resize");
  else cv.style.cursor = m.x>=L.chartRight?"ns-resize":(m.y>=L.timeTop?"ew-resize":"crosshair");
}
window.addEventListener("mousemove",e=>{
  const m=pos(e); S.mouse.x=m.x; S.mouse.y=m.y; S.mouse.in=(m.x>=0&&m.x<=cssW&&m.y>=0&&m.y<=cssH);
  const dg=S.drag;
  if(dg&&S.data){
    if(dg.mode==="pan"){ S.view.panX=dg.panX-(m.x-dg.x)/S.view.barW;
      if(!S.view.autoPrice) S.view.priceTop=dg.priceTop+(m.y-dg.y)/S.view.rowH*box(); }
    else if(dg.mode==="scaleY"){ S.view.rowH=Math.max(0.05,Math.min(200,dg.rowH*Math.exp((dg.y-m.y)*0.007)));
      const cy=(L.chartTop+L.chartBottom)/2; S.view.priceTop=dg.cPrice+(cy-L.chartTop)/S.view.rowH*box(); }
    else { S.view.barW=Math.max(6,Math.min(360,dg.barW*Math.exp((m.x-dg.x)*0.007)));
      const cx=(L.chartLeft+L.chartRight)/2; S.view.panX=dg.cBar-(cx-L.chartLeft)/S.view.barW; }
    updateCursor(m); hideTip(); draw(); return;
  }
  if(S.data){ updateCursor(m); hover(m); draw(); }
});
cv.addEventListener("mouseleave",()=>{ S.mouse.in=false; hideTip(); draw(); });

function hover(m){
  S.hover=null; hideTip();
  if(m.x<L.chartLeft||m.x>L.chartRight||m.y<L.chartTop||m.y>L.chartBottom) return;
  const i=Math.floor(S.view.panX+(m.x-L.chartLeft)/S.view.barW); const b=S.data.bars[i]; if(!b)return; S.hover=i;
  if(isCandle()) return;   // candles have no cells to hover
  let best=null,bd=1e9; for(const c of (b.cells||[])){ const y=priceToY(c.p); const dd=Math.abs(y-m.y); if(dd<bd&&dd<=S.view.rowH/2+1){bd=dd;best=c;} }
  if(best){ const dl=best.ask-best.bid;
    tip.innerHTML=`<b>${best.p.toFixed(2)}</b> · ${b.t}<br>Ask(buy) <span class="pos">${best.ask.toLocaleString()}</span> · Bid(sell) <span class="neg">${best.bid.toLocaleString()}</span><br>Δ <span class="${dl>=0?'pos':'neg'}">${sgn(dl)}</span> · vol ${fmt(best.ask+best.bid)}`;
    tip.style.display="block"; tip.style.left=Math.min(cssW-200,m.x+14)+"px"; tip.style.top=(m.y+12)+"px";
  }
}
function hideTip(){ tip.style.display="none"; }

/* ---------- controls ---------- */
$("symsearch").addEventListener("input",e=>loadSymbols(e.target.value));
$("symsearch").addEventListener("focus",e=>loadSymbols(e.target.value));
document.addEventListener("click",e=>{ if(!$("symwrap").contains(e.target)) $("symlist").style.display="none"; });
$("source").addEventListener("change",async e=>{
  S.source=e.target.value; S.data=null; S.symbol=null; $("symsearch").value="";
  S.signalsActive=false; S.markers=[]; S.overlays=[];
  applyCapability(); statusEl.textContent="source: "+S.source+" — search a symbol";
  draw();
});
$("ctype").addEventListener("change",async e=>{
  S.chartType=e.target.value; applyChartTypeUI(); computeLayout();
  if(S.symbol) await loadChart(); else draw();
});
$("date").addEventListener("change",loadChart);
$("interval").addEventListener("change",loadChart);
$("box").addEventListener("change",loadFootprint);
$("mode").addEventListener("change",e=>{S.mode=e.target.value;draw();});
$("ratio").addEventListener("change",e=>{S.ratio=+e.target.value||3;draw();});
$("stack").addEventListener("change",e=>{S.stackN=Math.max(2,+e.target.value||3);draw();});
$("tPoc").addEventListener("change",e=>{S.showPoc=e.target.checked;draw();});
$("tVa").addEventListener("change",e=>{S.showVa=e.target.checked;draw();});
$("tProfile").addEventListener("change",e=>{S.showProfile=e.target.checked;computeLayout();draw();});
$("tCum").addEventListener("change",e=>{S.showCum=e.target.checked;computeLayout();draw();});
$("reset").addEventListener("click",()=>{autoFit();draw();});
window.addEventListener("resize",resize);

/* ---------- AI Strategy Lab ---------- */
async function postJSON(path,body){
  const r=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  return r.json();
}
function curCode(){ return $("sp-code").value.trim(); }
function spMsg(t,err){ const e=$("sp-msg"); e.textContent=t||""; e.style.color=err?"var(--sellhi)":"var(--muted)"; }

async function spInit(){
  const st=await api("/api/llm/status");
  const sel=$("sp-ex");
  st.examples.forEach(e=>{ const o=document.createElement("option"); o.value=e.id; o.textContent=e.name; sel.appendChild(o); });
  $("sp-stat").innerHTML = st.configured
    ? `AI: <span class="pos">${st.provider}</span> · ${st.model}`
    : `AI key not set — add ANTHROPIC_API_KEY (or OPENAI_API_KEY) to <code>.env</code> to generate. Examples work now.`;
}
$("stratBtn").addEventListener("click",()=>{ $("spanel").classList.toggle("hidden"); });
$("sp-close").addEventListener("click",()=>$("spanel").classList.add("hidden"));
$("sp-ex").addEventListener("change",async e=>{
  if(!e.target.value) return;
  const ex=await api("/api/strategy/example?id="+e.target.value);
  $("sp-name").textContent=ex.name; $("sp-desc").textContent=ex.description; $("sp-code").value=ex.code;
  spMsg("loaded example — edit, then Show signals / Backtest");
});
$("sp-gen").addEventListener("click",async()=>{
  const prompt=$("sp-prompt").value.trim(); if(!prompt){ spMsg("describe a strategy first",true); return; }
  const btn=$("sp-gen"); btn.disabled=true; const old=btn.textContent; btn.textContent="generating…";
  spMsg("calling the model…");
  try{
    const d=await postJSON("/api/llm/strategy",{prompt, symbol:S.symbol||"", source:S.source});
    if(d.error){ spMsg(d.error,true); }
    else { $("sp-name").textContent=d.name; $("sp-desc").textContent=d.description; $("sp-code").value=d.code;
      spMsg(`generated by ${d.provider}/${d.model}. Review the code, then Show / Backtest.`); }
  }catch(e){ spMsg(String(e),true); }
  btn.disabled=false; btn.textContent=old;
});
async function showSignals(){
  if(!S.symbol || !curCode()) return false;
  // footprint: signals for the single visible session; candle: full history (matches the view)
  const isC=S.chartType==="candle", dv=$("date").value||"";
  const d=await postJSON("/api/strategy/signals",
    {symbol:S.symbol, interval:+$("interval").value, code:curCode(), source:S.source,
     date: isC?"":dv, start:"", end:""});
  if(d.error){ spMsg(d.error,true); S.markers=[]; S.overlays=[]; draw(); return false; }
  S.markers=d.markers||[]; S.overlays=d.overlays||[]; draw();
  spMsg(`${S.markers.length} markers · ${S.overlays.length} indicator line(s) (▲ long ▼ short ✕ exit) · ${d.n_signals||0} signal changes`);
  return true;
}
$("sp-show").addEventListener("click",async()=>{
  if(!S.symbol){ spMsg("load a symbol first",true); return; }
  if(!curCode()){ spMsg("no strategy code",true); return; }
  spMsg("computing signals…");
  if(await showSignals()) S.signalsActive=true;
});
$("sp-bt").addEventListener("click",async()=>{
  if(!S.symbol){ spMsg("load a symbol first",true); return; }
  if(!curCode()){ spMsg("no strategy code",true); return; }
  const btn=$("sp-bt"); btn.disabled=true; const old=btn.textContent; btn.textContent="running…";
  spMsg("backtesting across the symbol's history…");
  try{
    const d=await postJSON("/api/strategy/backtest",
      {symbol:S.symbol,code:curCode(),interval:+$("interval").value,
       start:$("sp-start").value.trim(),end:$("sp-end").value.trim(),source:S.source});
    if(d.error){ spMsg(d.error,true); }
    else { renderMetrics(d.metrics); drawEquity(d.equity);
      spMsg(`${d.metrics.n_bars} bars · ${d.metrics.n_trades} trades${d.date_range[0]?(" · "+d.date_range[0]+"→"+(d.date_range[1]||"end")):" · all dates"}`); }
  }catch(e){ spMsg(String(e),true); }
  btn.disabled=false; btn.textContent=old;
});
function renderMetrics(m){
  const pct=x=>(x*100).toFixed(1)+"%", num=x=>(x==null||!isFinite(x))?"–":x.toFixed(2);
  const cls=x=>x>=0?"pos":"neg";
  const rows=[
    ["Total return",`<span class="${cls(m.total_return)}">${pct(m.total_return)}</span>`],
    ["Ann. return",(m.ann_return!=null && isFinite(m.ann_return))
      ?`<span class="${cls(m.ann_return)}">${pct(m.ann_return)}</span>`
      :`<span class="muted" title="Window < ~1 quarter (${m.trading_days||"?"} trading days); annualizing a short, high-return sample is meaningless.">n/a · ${m.trading_days||"?"}d</span>`],
    ["Sortino",`<span class="${cls(m.sortino)}">${num(m.sortino)}</span>`],
    ["Sharpe",`<span class="${cls(m.sharpe)}">${num(m.sharpe)}</span>`],
    ["Win rate",pct(m.win_rate)],["Profit factor",num(m.profit_factor)],
    ["Max DD",`<span class="neg">${pct(m.max_drawdown)}</span>`],["Trades",m.n_trades],
    ["Exposure",pct(m.exposure)],["Avg trade",pct(m.avg_trade)],
  ];
  $("sp-metrics").innerHTML=rows.map(r=>`<span class="k">${r[0]}</span><span class="v">${r[1]}</span>`).join("");
}
function drawEquity(eq){
  const c=$("sp-eq"), dpr=window.devicePixelRatio||1, w=c.clientWidth||360, h=130;
  c.width=w*dpr; c.height=h*dpr; const x=c.getContext("2d"); x.setTransform(dpr,0,0,dpr,0,0);
  x.clearRect(0,0,w,h); x.fillStyle="#0a0f16"; x.fillRect(0,0,w,h);
  if(!eq||eq.length<2) return;
  const vs=eq.map(e=>e.eq); let lo=Math.min(...vs), hi=Math.max(...vs); if(lo===hi){lo-=.01;hi+=.01;}
  const pad=(hi-lo)*0.08; lo-=pad; hi+=pad;
  const X=i=>4+i/(eq.length-1)*(w-8), Y=v=>4+(1-(v-lo)/(hi-lo))*(h-8);
  if(lo<1&&hi>1){ x.strokeStyle="rgba(255,255,255,.12)"; x.beginPath(); x.moveTo(4,Y(1)); x.lineTo(w-4,Y(1)); x.stroke(); }
  x.strokeStyle="#38bdf8"; x.lineWidth=1.4; x.beginPath();
  eq.forEach((e,i)=>{ const px=X(i),py=Y(e.eq); i?x.lineTo(px,py):x.moveTo(px,py); }); x.stroke();
  x.fillStyle="#6b7686"; x.font="9px sans-serif"; x.textAlign="left";
  x.fillText("equity ×"+hi.toFixed(2),6,11); x.textAlign="left"; x.fillText("×"+lo.toFixed(2),6,h-4);
}

/* ---------- boot ---------- */
async function loadDefaultSymbol(src, q, interval){
  const r=await api(`/api/symbols?limit=1&source=${encodeURIComponent(src)}&q=${encodeURIComponent(q)}`);
  if(!r.symbols || !r.symbols.length) return false;
  $("source").value=src; S.source=src; applyCapability();
  if(interval){ $("interval").value=String(interval); }
  $("symsearch").value=r.symbols[0].label; S.label=r.symbols[0].label;
  await selectSymbol(r.symbols[0].id);
  return true;
}
(async()=>{
  resize();
  await loadSources();
  spInit();
  statusEl.textContent="ready · search a symbol";
  // First-run default: NIFTY 50 (^NSEI) daily via Yahoo — a live chart with NO local
  // data, so a fresh clone works instantly. Switch the Source dropdown to the NIFTY
  // tick data for order-flow footprints. Fall back to the active source if offline.
  const hasYahoo = S.sources.some(s=>s.id==="yahoo");
  if(hasYahoo && await loadDefaultSymbol("yahoo","^NSEI",86400)) return;
  if(await loadDefaultSymbol(S.source,"25000CE")) return;
  await loadDefaultSymbol("ohlcv_csv","DEMO");
})();
})();
