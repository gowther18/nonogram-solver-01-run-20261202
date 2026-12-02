// Nonogram solver core: exact line DP propagation + belief-propagation guided
// decimation inside trail-based DFS + exact probing. Deterministic work budgets only.
function parsePuzzle(text){
 const lines=text.trim().split('\n');
 const [W,H]=lines[0].trim().split(/\s+/).map(Number);
 const clue=l=>{l=l.trim();return l==='0'?[]:l.split(/\s+/).map(Number);};
 return {W,H,rows:lines.slice(1,1+H).map(clue),cols:lines.slice(1+H,1+H+W).map(clue)};
}

const MAXL=128, MAXK=64;
const empP=new Int32Array(MAXL+1), filP=new Int32Array(MAXL+1);
const fwdB=new Uint8Array((MAXK+1)*(MAXL+1)), bwdB=new Uint8Array((MAXK+1)*(MAXL+2));
const canE=new Uint8Array(MAXL), markB=new Int32Array(MAXL+1);
const lineBuf=new Int8Array(MAXL), outBuf=new Int8Array(MAXL);
const F=new Float64Array((MAXK+1)*(MAXL+1)), G=new Float64Array((MAXK+1)*(MAXL+1)), S=new Float64Array((MAXK+1)*(MAXL+1));
const logA=new Float64Array(MAXK+1), logB=new Float64Array(MAXK+1);
const pfB=new Float64Array(MAXL), peB=new Float64Array(MAXL), margB=new Float64Array(MAXL);
const diffB=new Float64Array(MAXL+1), fillN=new Float64Array(MAXL), empN=new Float64Array(MAXL);
const logpf=new Float64Array(MAXL), logpe=new Float64Array(MAXL);
const lpF=new Float64Array((MAXK+1)*(MAXL+1)), lpH=new Float64Array((MAXK+1)*(MAXL+1)), lpS=new Float64Array((MAXK+1)*(MAXL+1));
const placeLog=new Float64Array(MAXK*MAXL), placeS=new Int32Array(MAXK*MAXL), placeE=new Int32Array(MAXK*MAXL);
const emptyLog=new Float64Array(MAXL);
const FcB=new Float64Array((MAXK+1)*(MAXL+1)), GcB=new Float64Array((MAXK+1)*(MAXL+1));
const beamF=new Float64Array(71*65*72), beamM=new Float64Array(71*65*72);

let work=0;
function getWork(){return work;}
function resetWork(){work=0;}

function solveLineExact(L,clue){
 work++;
 const k=clue.length, W1=L+1, W2=L+2;
 for(let i=0;i<L;i++){empP[i+1]=empP[i]+(lineBuf[i]===2?1:0);filP[i+1]=filP[i]+(lineBuf[i]===1?1:0);}
 for(let i=0;i<=L;i++)fwdB[i]=filP[i]===0?1:0;
 for(let j=1;j<=k;j++){const len=clue[j-1], base=j*W1, pb=(j-1)*W1;
  fwdB[base]=0;
  for(let i=1;i<=L;i++){let ok=fwdB[base+i-1]===1&&lineBuf[i-1]!==1;const s=i-len;
   if(!ok&&s>=0&&empP[i]-empP[s]===0){ok=j===1?fwdB[s]===1:(s>=1&&lineBuf[s-1]!==1&&fwdB[pb+s-1]===1);}
   fwdB[base+i]=ok?1:0;}}
 if(fwdB[k*W1+L]!==1)return false;
 for(let i=0;i<=L;i++)bwdB[k*W2+i]=filP[L]-filP[i]===0?1:0;
 for(let j=k-1;j>=0;j--){const len=clue[j], base=j*W2, nb=(j+1)*W2;
  bwdB[base+L]=0;
  for(let i=L-1;i>=0;i--){let ok=lineBuf[i]!==1&&bwdB[base+i+1]===1;const e=i+len;
   if(!ok&&e<=L&&empP[e]-empP[i]===0){ok=j===k-1?bwdB[k*W2+e]===1:(e<L&&lineBuf[e]!==1&&bwdB[nb+e+1]===1);}
   bwdB[base+i]=ok?1:0;}}
 for(let c=0;c<L;c++){canE[c]=0;markB[c]=0;if(lineBuf[c]===1)continue;
  for(let j=0;j<=k;j++){if(fwdB[j*W1+c]===1&&bwdB[j*W2+c+1]===1){canE[c]=1;break;}}}
 markB[L]=0;
 for(let j=0;j<k;j++){const len=clue[j];
  for(let s=0;s+len<=L;s++){if(empP[s+len]-empP[s]!==0)continue;
   const left=j===0?fwdB[s]===1:(s>=1&&lineBuf[s-1]!==1&&fwdB[j*W1+s-1]===1); if(!left)continue;
   const e=s+len; const right=j===k-1?bwdB[k*W2+e]===1:(e<L&&lineBuf[e]!==1&&bwdB[(j+1)*W2+e+1]===1); if(!right)continue;
   markB[s]++;markB[e]--;}}
 let run=0;
 for(let c=0;c<L;c++){run+=markB[c];const f=run>0,e=canE[c]===1;if(!f&&!e)return false;outBuf[c]=f&&e?0:f?1:2;}
 return true;
}

function lineMarginals(L,clue){
 work+=3;
 const k=clue.length, W1=L+1;
 F[0]=1; for(let i=1;i<=L;i++)F[i]=F[i-1]*peB[i-1];
 for(let i=0;i<=L;i++)G[i]=0;
 logA[0]=0;
 for(let j=1;j<=k;j++){const b=clue[j-1], base=j*W1, pb=(j-1)*W1;
  // sliding window product of pfB over [i-b,i)
  let wp=1, wz=0;
  for(let i=0;i<=L;i++){
   if(i>0){const a=pfB[i-1]; if(a===0)wz++; else wp*=a;}
   if(i-b-1>=0){const a=pfB[i-b-1]; if(a===0)wz--; else wp/=a;}
   const s=i-b;
   G[base+i]=(s>=0&&wz===0)?wp*F[pb+s]:0;
  }
  F[base]=0;
  for(let i=1;i<=L;i++)F[base+i]=peB[i-1]*(F[base+i-1]+G[base+i-1]);
  let m=0;for(let i=0;i<=L;i++){if(F[base+i]>m)m=F[base+i];if(G[base+i]>m)m=G[base+i];}
  if(m>0){const inv=1/m;for(let i=0;i<=L;i++){F[base+i]*=inv;G[base+i]*=inv;} logA[j]=logA[j-1]+Math.log(m);}else logA[j]=logA[j-1];
 }
 if(F[k*W1+L]+G[k*W1+L]===0)return false;
 S[k*W1+L]=1; for(let i=L-1;i>=0;i--)S[k*W1+i]=peB[i]*S[k*W1+i+1];
 logB[k]=0;
 for(let j=k-1;j>=0;j--){const b=clue[j], base=j*W1, nb=(j+1)*W1;
  S[base+L]=0;
  let wp=1,wz=0;
  for(let i=L-1;i>=0;i--){
   const a=pfB[i]; if(a===0)wz++; else wp*=a;
   if(i+b<L){const r=pfB[i+b]; if(r===0)wz--; else wp/=r;}
   let v=peB[i]*S[base+i+1];
   const e=i+b;
   if(e<=L&&wz===0){
    const tv=e===L?(j+1===k?1:0):peB[e]*S[nb+e+1];
    v+=wp*tv;}
   S[base+i]=v;}
  let m=0;for(let i=0;i<=L;i++)if(S[base+i]>m)m=S[base+i];
  if(m>0){const inv=1/m;for(let i=0;i<=L;i++)S[base+i]*=inv; logB[j]=logB[j+1]+Math.log(m);}else logB[j]=logB[j+1];
 }
 let M=-Infinity;
 for(let j=0;j<k;j++){const t=logA[j]+logB[j+1];if(t>M)M=t;}
 for(let j=0;j<=k;j++){const t=logA[j]+logB[j];if(t>M)M=t;}
 for(let i=0;i<=L;i++)diffB[i]=0;
 for(let j=0;j<k;j++){const b=clue[j], base=j*W1, nb=(j+1)*W1, fac=Math.exp(logA[j]+logB[j+1]-M);
  let wp=1,wz=0;
  for(let t=0;t<b-1;t++){const a=pfB[t]; if(a===0)wz++; else wp*=a;}
  for(let s=0;s+b<=L;s++){const e=s+b;
   const a=pfB[e-1]; if(a===0)wz++; else wp*=a;
   if(s>0){const r=pfB[s-1]; if(r===0)wz--; else wp/=r;}
   if(wz>0)continue;
   const tv=e===L?(j+1===k?1:0):peB[e]*S[nb+e+1];
   const w=F[base+s]*wp*tv*fac; if(w===0)continue;
   diffB[s]+=w; diffB[e]-=w;}}
 let run=0; for(let c=0;c<L;c++){run+=diffB[c];fillN[c]=run;empN[c]=0;}
 for(let j=0;j<=k;j++){const base=j*W1, fac=Math.exp(logA[j]+logB[j]-M);
  for(let c=0;c<L;c++)empN[c]+=(F[base+c]+G[base+c])*peB[c]*S[base+c+1]*fac;}
 let bad=false;
 for(let c=0;c<L;c++){const t=fillN[c]+empN[c]; if(t>0)margB[c]=fillN[c]/t; else {margB[c]=0.5;bad=true;}}
 return !bad;
}

function lineMarginalsLog(L,clue){
 work+=6;
 const k=clue.length, W1=L+1, NEG=-1e100;
 const lse2=(a,b)=>{if(a===NEG)return b;if(b===NEG)return a;const m=a>b?a:b;return m+Math.log(Math.exp(a-m)+Math.exp(b-m));};
 for(let i=0;i<L;i++){logpf[i]=pfB[i]>0?Math.log(pfB[i]):NEG;logpe[i]=peB[i]>0?Math.log(peB[i]):NEG;}
 const preF=new Float64Array(L+1), preE=new Float64Array(L+1);
 for(let i=0;i<L;i++){preF[i+1]=preF[i]+logpf[i];preE[i+1]=preE[i]+logpe[i];}
 const Glog=new Float64Array((k+1)*W1);
 for(let i=0;i<=L;i++){lpF[i]=preE[i]; Glog[i]=NEG;}
 for(let j=1;j<=k;j++){const b=clue[j-1], base=j*W1, pb=(j-1)*W1;
  for(let i=0;i<=L;i++){const s=i-b; Glog[base+i]=(s>=0&&lpF[pb+s]!==NEG)?lpF[pb+s]+(preF[i]-preF[s]):NEG;}
  lpF[base]=NEG;
  for(let i=1;i<=L;i++)lpF[base+i]=logpe[i-1]===NEG?NEG:logpe[i-1]+lse2(lpF[base+i-1],Glog[base+i-1]);
 }
 const logZ=lse2(lpF[k*W1+L],Glog[k*W1+L]);
 if(logZ===NEG||!isFinite(logZ))return false;
 for(let j=0;j<=k;j++)for(let i=0;i<=L;i++)lpH[j*W1+i]=lse2(lpF[j*W1+i],Glog[j*W1+i]);
 for(let i=0;i<=L;i++)lpS[k*W1+i]=preE[L]-preE[i];
 for(let j=k-1;j>=0;j--){const b=clue[j], base=j*W1, nb=(j+1)*W1;
  lpS[base+L]=NEG;
  for(let i=L-1;i>=0;i--){
   let v=(logpe[i]===NEG||lpS[base+i+1]===NEG)?NEG:logpe[i]+lpS[base+i+1];
   const e=i+b;
   if(e<=L){const tv=e===L?(j+1===k?0:NEG):(logpe[e]===NEG||lpS[nb+e+1]===NEG?NEG:logpe[e]+lpS[nb+e+1]);
    if(tv!==NEG)v=lse2(v,(preF[e]-preF[i])+tv);}
   lpS[base+i]=v;}
 }
 let np=0, M=NEG;
 for(let j=0;j<k;j++){const b=clue[j], base=j*W1, nb=(j+1)*W1;
  for(let s=0;s+b<=L;s++){const e=s+b;
   const tv=e===L?(j+1===k?0:NEG):(logpe[e]===NEG||lpS[nb+e+1]===NEG?NEG:logpe[e]+lpS[nb+e+1]);
   if(lpF[base+s]===NEG||tv===NEG)continue;
   const lw=lpF[base+s]+(preF[e]-preF[s])+tv;
   placeLog[np]=lw;placeS[np]=s;placeE[np]=e;np++; if(lw>M)M=lw;}}
 for(let c=0;c<L;c++){let acc=NEG;
  for(let j=0;j<=k;j++){if(lpH[j*W1+c]===NEG||logpe[c]===NEG||lpS[j*W1+c+1]===NEG)continue;
   acc=lse2(acc,lpH[j*W1+c]+logpe[c]+lpS[j*W1+c+1]);}
  emptyLog[c]=acc; if(acc>M)M=acc;}
 for(let i=0;i<=L;i++)diffB[i]=0;
 for(let p=0;p<np;p++){const w=Math.exp(placeLog[p]-M);diffB[placeS[p]]+=w;diffB[placeE[p]]-=w;}
 let run=0;
 for(let c=0;c<L;c++){run+=diffB[c];const en=emptyLog[c]===NEG?0:Math.exp(emptyLog[c]-M);const t=run+en;margB[c]=t>0?run/t:0.5;}
 return true;
}

class Solver{
 constructor(P){
  this.P=P; this.W=P.W; this.H=P.H; this.N=P.W*P.H;
  this.lines=[];
  for(let y=0;y<P.H;y++){const cells=new Int32Array(P.W);for(let x=0;x<P.W;x++)cells[x]=y*P.W+x;this.lines.push({clue:P.rows[y],cells,L:P.W,row:true,idx:y,ver:0,cacheVer:-1,lastCav:new Float64Array(P.W).fill(1e9),active:true,countVer:-1,cachedCount:0,exactCache:new Map()});}
  for(let x=0;x<P.W;x++){const cells=new Int32Array(P.H);for(let y=0;y<P.H;y++)cells[y]=y*P.W+x;this.lines.push({clue:P.cols[x],cells,L:P.H,row:false,idx:x,ver:0,cacheVer:-1,lastCav:new Float64Array(P.H).fill(1e9),active:true,countVer:-1,cachedCount:0,exactCache:new Map()});}
  this.rowLine=new Int32Array(this.N); this.colLine=new Int32Array(this.N);
  for(let y=0;y<P.H;y++)for(let x=0;x<P.W;x++){this.rowLine[y*P.W+x]=y;this.colLine[y*P.W+x]=P.H+x;}
  this.dirty=new Uint8Array(this.lines.length);
  this.dirtyLines=new Uint8Array(this.lines.length).fill(1);
  this.rMarg=new Float64Array(this.N).fill(0.5); this.cMarg=new Float64Array(this.N).fill(0.5);
  this.hField=new Float64Array(this.N); this.reinforce=0; this.driftTol=2e-4;
  this.avgBel=new Float64Array(this.N); this.avgCount=0; this.bpAvg=0;
  this.trialCap=60; this.probeRounds=3;
  this.nogoods=[]; this.ngByCell=Array.from({length:this.N},()=>[]); this.ngKeys=new Set();
  this.activity=new Float64Array(this.N); this.actBump=1;
  this.trail=[];
  this.stats={bpCalls:0,probeTrials:0,nodes:0,backtracks:0,batches:0,wBP:0,wProbe:0,wProp:0,wCount:0,wEnum:0};
 }
 assign(g,c,val){if(g[c]===0){g[c]=val;this.trail.push(c);this.lines[this.rowLine[c]].ver++;this.lines[this.colLine[c]].ver++;this.dirtyLines[this.rowLine[c]]=1;this.dirtyLines[this.colLine[c]]=1;}}
 undoTo(g,len){while(this.trail.length>len){const c=this.trail.pop();g[c]=0;this.lines[this.rowLine[c]].ver++;this.lines[this.colLine[c]].ver++;this.dirtyLines[this.rowLine[c]]=1;this.dirtyLines[this.colLine[c]]=1;}}
 // exact propagation; if trailIt, record assignments on this.trail. dirtyInit null=all.
 propagate(g,dirtyInit=null,trailIt=false,workCap=Infinity){
  const d=this.dirty; d.fill(0);
  if(dirtyInit===null){
   if(trailIt){d.set(this.dirtyLines);this.dirtyLines.fill(0);}
   else d.fill(1);
  } else for(const li of dirtyInit)d[li]=1;
  for(let more=true;more;){more=false;
   for(let li=0;li<this.lines.length;li++){if(!d[li])continue;d[li]=0;
    if(work>workCap){if(trailIt){for(let i=0;i<d.length;i++)if(d[i])this.dirtyLines[i]=1;this.dirtyLines[li]=1;}return 'stuck';}
    const ln=this.lines[li]; let u=0;
    for(let i=0;i<ln.L;i++){lineBuf[i]=g[ln.cells[i]];if(lineBuf[i]===0)u++;}
    if(u===0)continue;
    // exact cache keyed by fixed pattern (verified)
    let h=2166136261;
    for(let i=0;i<ln.L;i++){h^=lineBuf[i]+1;h=Math.imul(h,16777619);}
    h>>>=0;
    const cent=ln.exactCache.get(h);
    let contra=false, hit=false;
    if(cent){
     hit=true;
     for(let i=0;i<ln.L;i++)if(cent.pat[i]!==lineBuf[i]){hit=false;break;}
     if(hit){contra=cent.contra;if(!contra)outBuf.set(cent.out);}
    }
    if(!hit){
     contra=!solveLineExact(ln.L,ln.clue);
     if(ln.exactCache.size>256)ln.exactCache.clear();
     ln.exactCache.set(h,{pat:lineBuf.slice(0,ln.L),contra,out:contra?null:outBuf.slice(0,ln.L)});
    }
    if(contra){this.contraLine=li;if(trailIt){for(let i=0;i<d.length;i++)if(d[i])this.dirtyLines[i]=1;}return 'contra';}
    for(let i=0;i<ln.L;i++){const c=ln.cells[i];if(outBuf[i]!==lineBuf[i]){
     if(trailIt)this.assign(g,c,outBuf[i]); else g[c]=outBuf[i];
     d[ln.row?this.colLine[c]:this.rowLine[c]]=1;more=true;}}
   }}
  if(trailIt)this.dirtyLines.fill(0);
  for(let i=0;i<this.N;i++)if(g[i]===0)return 'stuck';
  if(this.verify(g))return 'solved'; this.contraLine=this.firstBadLine(g); return 'contra';
 }
 verify(g){
  for(const ln of this.lines){
   const clue=ln.clue; let ci=0, run=0, ok=true;
   for(let i=0;i<ln.L;i++){const v=g[ln.cells[i]];
    if(v===1)run++; else if(run>0){if(ci>=clue.length||clue[ci++]!==run)ok=false;run=0;}}
   if(run>0){if(ci>=clue.length||clue[ci++]!==run)ok=false;}
   if(ci!==clue.length)ok=false;
   if(!ok)return false;}
  return true;
 }
 firstBadLine(g){for(let li=0;li<this.lines.length;li++){if(!this.lineSatisfied(g,this.lines[li]))return li;}return 0;}
 unknowns(g){let n=0;for(let i=0;i<this.N;i++)if(g[i]===0)n++;return n;}
 // residual BP: process active lines in index order passes until stable or cap.
 bp(g,u,v,maxPasses,damp){
  const _w0=work;
  const sig=x=>1/(1+Math.exp(-x));
  for(const ln of this.lines)ln.active=true;
  this.avgBel.fill(0); this.avgCount=0;
  for(let pass=0;pass<maxPasses;pass++){
   let anyActive=false;
   for(const ln of this.lines){
    if(!ln.active)continue;
    // check cavity drift if cache valid
    const cav=ln.row?u:v, out=ln.row?v:u;
    if(ln.cacheVer===ln.ver){
     let drift=0;
     for(let i=0;i<ln.L;i++){const c=ln.cells[i];if(g[c]!==0)continue;const d=Math.abs(cav[c]+this.hField[c]-ln.lastCav[i]);if(d>drift)drift=d;}
     if(drift<this.driftTol){ln.active=false;continue;}
    }
    anyActive=true; ln.active=false;
    this.stats.bpCalls++;
    for(let i=0;i<ln.L;i++){const c=ln.cells[i];ln.lastCav[i]=cav[c]+this.hField[c];
     if(g[c]===1){pfB[i]=1;peB[i]=0;}else if(g[c]===2){pfB[i]=0;peB[i]=1;}
     else{const p=sig(cav[c]+this.hField[c]);pfB[i]=p;peB[i]=1-p;}}
    ln.cacheVer=ln.ver;
    let ok=lineMarginals(ln.L,ln.clue);
    if(!ok){
     for(let i=0;i<ln.L;i++)lineBuf[i]=g[ln.cells[i]];
     if(!solveLineExact(ln.L,ln.clue)){this.contraLine=ln.row?ln.idx:this.H+ln.idx;this.stats.wBP+=work-_w0;return 'contra';}
     ok=lineMarginalsLog(ln.L,ln.clue);
     if(!ok){this.contraLine=ln.row?ln.idx:this.H+ln.idx;this.stats.wBP+=work-_w0;return 'contra';}
    }
    for(let i=0;i<ln.L;i++){const c=ln.cells[i];
     if(ln.row)this.rMarg[c]=margB[i]; else this.cMarg[c]=margB[i];
     if(g[c]!==0)continue;
     const p=Math.min(1-1e-9,Math.max(1e-9,margB[i]));
     let nv=Math.log(p/(1-p))-(cav[c]+this.hField[c]);
     if(nv>9)nv=9;else if(nv<-9)nv=-9;
     const nv2=out[c]*(1-damp)+nv*damp;
     if(Math.abs(nv2-out[c])>this.driftTol){out[c]=nv2;this.lines[ln.row?this.colLine[c]:this.rowLine[c]].active=true;}
     else out[c]=nv2;}
   }
   if(this.reinforce>0){
    for(let c=0;c<this.N;c++){if(g[c]!==0)continue;
     const m=Math.tanh((u[c]+v[c]+this.hField[c])/2);
     this.hField[c]+=this.reinforce*m;
     if(this.hField[c]>6)this.hField[c]=6;else if(this.hField[c]<-6)this.hField[c]=-6;}
    for(const ln of this.lines)ln.active=true;
   }
   if(this.bpAvg>0&&pass>=1){
    for(let c=0;c<this.N;c++)this.avgBel[c]+=g[c]===1?1:g[c]===2?0:sig(u[c]+v[c]+this.hField[c]);
    this.avgCount++;
   }
   if(!anyActive&&this.reinforce===0)break;
  }
  this.stats.wBP+=work-_w0;
  return 'ok';
 }
 beliefs(g,u,v,out){
  if(this.bpAvg>0&&this.avgCount>0){
   for(let c=0;c<this.N;c++)out[c]=this.avgBel[c]/this.avgCount;
   return;
  }
  for(let c=0;c<this.N;c++){if(g[c]===1)out[c]=1;else if(g[c]===2)out[c]=0;else out[c]=1/(1+Math.exp(-(u[c]+v[c]+this.hField[c])));}
 }
 // exact probing; fixes are sound, applied via trail. Returns {status, branchCell, branchVal}
 probe(g,bel,maxCand,budgetEnd){
  const _w0=work;
  const done=(r)=>{this.stats.wProbe+=work-_w0;return r;};
  const cand=[];
  for(let c=0;c<this.N;c++)if(g[c]===0)cand.push(c);
  if(this.probeByLine){
   const lc=new Float64Array(this.lines.length);
   for(let li=0;li<this.lines.length;li++)lc[li]=this.countPlacements(this.lines[li],g);
   cand.sort((a,b)=>{
    const ca=Math.min(lc[this.rowLine[a]],lc[this.colLine[a]]),cb=Math.min(lc[this.rowLine[b]],lc[this.colLine[b]]);
    if(ca!==cb)return ca-cb;
    const da=Math.abs(bel[a]-0.5),db=Math.abs(bel[b]-0.5);return da!==db?da-db:a-b;});
  }else{
   cand.sort((a,b)=>{const da=Math.abs(bel[a]-0.5),db=Math.abs(bel[b]-0.5);return da!==db?da-db:a-b;});
  }
  const list=cand.slice(0,maxCand);
  let bestCell=-1,bestScore=-1,bestVal=1;
  for(let round=0;round<this.probeRounds;round++){
   let anyFix=false;
   for(const cell of list){
    if(g[cell]!==0)continue;
    if(work>budgetEnd)return done({status:'stuck',branchCell:bestCell,branchVal:bestVal});
    this.stats.probeTrials++;
    const ga=g.slice(); ga[cell]=1;
    const ra=this.propagate(ga,[this.rowLine[cell],this.colLine[cell]],false,work+this.trialCap);
    if(ra==='solved'){for(let i=0;i<this.N;i++)if(g[i]===0&&ga[i]!==0)this.assign(g,i,ga[i]);return done({status:'solved',branchCell:-1,branchVal:1});}
    const gb=g.slice(); gb[cell]=2;
    const rb=this.propagate(gb,[this.rowLine[cell],this.colLine[cell]],false,work+this.trialCap);
    if(rb==='solved'){for(let i=0;i<this.N;i++)if(g[i]===0&&gb[i]!==0)this.assign(g,i,gb[i]);return done({status:'solved',branchCell:-1,branchVal:1});}
    if(ra==='contra'&&rb==='contra'){
     this.conflictCells='chrono';
     return done({status:'contra',branchCell:-1,branchVal:1});}
    if(ra==='contra'){for(let i=0;i<this.N;i++)if(g[i]===0&&gb[i]!==0)this.assign(g,i,gb[i]);anyFix=true;continue;}
    if(rb==='contra'){for(let i=0;i<this.N;i++)if(g[i]===0&&ga[i]!==0)this.assign(g,i,ga[i]);anyFix=true;continue;}
    let fa=0,fb=0,merged=false;
    for(let i=0;i<this.N;i++){if(g[i]!==0)continue;
     if(ga[i]!==0)fa++; if(gb[i]!==0)fb++;
     if(ga[i]!==0&&ga[i]===gb[i]){this.assign(g,i,ga[i]);merged=true;}}
    const score=Math.min(fa,fb)*1000+(fa+fb);
    if(score>bestScore){bestScore=score;bestCell=cell;bestVal=fa>=fb?1:2;}
    if(merged){anyFix=true;const r=this.propagate(g,null,true);if(r!=='stuck')return done({status:r,branchCell:bestCell,branchVal:bestVal});}
   }
   if(!anyFix)break;
  }
  const st=this.unknowns(g)===0?(this.verify(g)?'solved':'contra'):'stuck';
  return done({status:st,branchCell:bestCell,branchVal:bestVal});
 }
 solve(budgetEnd,opts={}){
  const confThresh=opts.confThresh??0.999;
  const probeThresh=opts.probeThresh??2400;
  const maxCand=opts.maxCand??40;
  const damp=opts.damp??0.65;
  const batchCap=opts.batchCap??64;
  const agreeTheta=opts.agreeTheta??0;
  const btCap=opts.btCap??Infinity;
  const branchMode=opts.branchMode??0;
  const lineBranchThresh=opts.lineBranchThresh??1600;
  const lineBranchMax=opts.lineBranchMax??64;
  let rngState=(opts.seed??1)>>>0;
  const rnd=()=>{rngState=(rngState*1664525+1013904223)>>>0;return rngState/4294967296;};
  const bt0=this.stats.backtracks;
  const bpFirst=opts.bpFirst??30, bpWarm=opts.bpWarm??2;
  this.reinforce=opts.reinforce??0;
  this.driftTol=opts.driftTol??5e-3;
  this.bpAvg=opts.bpAvg??0;
  this.hField.fill(0);
  const endgameThresh=opts.endgameThresh??1600;
  this.trialCap=opts.trialCap??60;
  this.probeByLine=opts.probeByLine??0;
  this.probeRounds=opts.probeRounds??3;
  let ngCheckedTrail=0;
  const g=new Int8Array(this.N);
  const u=new Float64Array(this.N), v=new Float64Array(this.N);
  const initNoise=opts.initNoise??0;
  if(initNoise>0){for(let c=0;c<this.N;c++){u[c]=initNoise*(rnd()+rnd()+rnd()-1.5);v[c]=initNoise*(rnd()+rnd()+rnd()-1.5);}}
  const bel=new Float64Array(this.N);
  this.trail.length=0;
  if(opts.initGrid){for(let c=0;c<this.N;c++)if(opts.initGrid[c]!==0)this.assign(g,c,opts.initGrid[c]);}
  this.conflictCells=null;
  const stack=[]; // {trailLen,kind:'cell'|'line',cell,altVal,cells,placements,idx}
  let first=true;
  const decideCell=(cell,val)=>{
   stack.push({trailLen:this.trail.length,kind:'cell',cell,altVal:val===1?2:1});
   this.assign(g,cell,val);
  };
  const applyPlacement=(cells,p)=>{
   for(let i=0;i<cells.length;i++)if(g[cells[i]]===0)this.assign(g,cells[i],p[i]);
  };
  const decideLine=(cells,placements)=>{
   stack.push({trailLen:this.trail.length,kind:'line',cells,placements,idx:1});
   applyPlacement(cells,placements[0]);
  };
  // try to advance frame fr (already popped & undone). Returns true if a new alternative was applied.
  const advance=(fr)=>{
   if(fr.kind==='cell'){
    if(fr.altVal===0)return false;
    stack.push({trailLen:fr.trailLen,kind:'cell',cell:fr.cell,altVal:0});
    this.assign(g,fr.cell,fr.altVal);
    this.stats.backtracks++;
    return true;
   }else{
    if(fr.idx>=fr.placements.length)return false;
    stack.push({trailLen:fr.trailLen,kind:'line',cells:fr.cells,placements:fr.placements,idx:fr.idx+1});
    applyPlacement(fr.cells,fr.placements[fr.idx]);
    this.stats.backtracks++;
    return true;
   }
  };
  while(true){
   this.stats.nodes++;
   let status=this.propagate(g,null,true);
   let branchCell=-1, branchVal=1, branchLine=null;
   while(true){
    if(status==='solved')return {grid:g.slice(),solved:true};
    if(status==='contra'){this.learnNogood(this.contraLine??0,g);break;}
    // nogood unit propagation
    {
     const ng=this.nogoodPropagate(g,ngCheckedTrail);
     ngCheckedTrail=this.trail.length;
     if(ng==='contra'){status='contra';break;}
     if(ng==='changed'){status=this.propagate(g,null,true);continue;}
    }
    if(work>budgetEnd)return {grid:opts.initGrid?null:this.fallback(g,u,v,budgetEnd),solved:false};
    const br=this.bp(g,u,v,first?bpFirst:bpWarm,damp); first=false;
    if(br==='contra'){this.learnNogood(this.contraLine??0,g);status='contra';break;}
    this.beliefs(g,u,v,bel);
    const unkNow=this.unknowns(g);
    const batch=[];
    if(unkNow>endgameThresh){
    for(let c=0;c<this.N;c++){if(g[c]!==0)continue;
     if(agreeTheta>0){
      if(this.rMarg[c]>=agreeTheta&&this.cMarg[c]>=agreeTheta&&bel[c]>=confThresh)batch.push([c,1,bel[c]]);
      else if(this.rMarg[c]<=1-agreeTheta&&this.cMarg[c]<=1-agreeTheta&&bel[c]<=1-confThresh)batch.push([c,2,bel[c]]);
     }else{
      if(bel[c]>=confThresh)batch.push([c,1,bel[c]]);
      else if(bel[c]<=1-confThresh)batch.push([c,2,bel[c]]);
     }}
    }
    if(batch.length){
     this.stats.batches++;
     batch.sort((a,b)=>Math.abs(b[2]-0.5)-Math.abs(a[2]-0.5)||a[0]-b[0]);
     const take=batch.slice(0,batchCap);
     for(const b of take)decideCell(b[0],b[1]);
     status=this.propagate(g,null,true);
     continue;
    }
    const unk=this.unknowns(g);
    let probeBranch=-1, probeVal=1;
    if(unk<=probeThresh||batch.length===0){
     const before=this.trail.length;
     const pr=this.probe(g,bel,maxCand,budgetEnd);
     if(pr.status==='solved')return {grid:g.slice(),solved:true};
     if(pr.status==='contra'){status='contra';break;}
     if(work>budgetEnd)return {grid:opts.initGrid?null:this.fallback(g,u,v,budgetEnd),solved:false};
     if(this.trail.length>before){status=this.propagate(g,null,true);continue;}
     if(pr.branchCell>=0){probeBranch=pr.branchCell;probeVal=pr.branchVal;}
    }
    // row/column placement branching (top-down / left-right)
    const rowBranch=opts.rowBranch??0;
    if(rowBranch){
     let bl=null;
     const lim=rowBranch===1?this.H:this.W;
     for(let t=0;t<lim;t++){
      const ln=this.lines[rowBranch===1?t:this.H+t];
      let hasU=false;for(const c of ln.cells)if(g[c]===0){hasU=true;break;}
      if(hasU){bl=ln;break;}
     }
     if(bl){
      const placements=this.enumeratePlacements(bl,g,bel,opts.rowBranchMax??512);
      if(placements&&placements.length>=1){branchLine={cells:bl.cells.slice(),placements};break;}
     }
    }
    // line branching in endgame
    if(unk<=lineBranchThresh){
     let bestLn=null,bestCnt=Infinity;
     for(const ln of this.lines){
      let hasU=false;for(const c of ln.cells)if(g[c]===0){hasU=true;break;}
      if(!hasU)continue;
      const cnt=this.countPlacements(ln,g);
      if(cnt<bestCnt){bestCnt=cnt;bestLn=ln;}
     }
     if(bestLn&&bestCnt>=2&&bestCnt<=lineBranchMax){
      const placements=this.enumeratePlacements(bestLn,g,bel,lineBranchMax);
      if(placements&&placements.length>=2){branchLine={cells:bestLn.cells.slice(),placements};break;}
     }
    }
    if(probeBranch>=0&&g[probeBranch]===0){branchCell=probeBranch;branchVal=probeVal;break;}
    branchCell=-1;
    if(branchMode===2){
     const cand=[];
     for(let c=0;c<this.N;c++)if(g[c]===0)cand.push(c);
     cand.sort((a,b)=>Math.abs(bel[a]-0.5)-Math.abs(bel[b]-0.5)||a-b);
     if(cand.length){const top=Math.min(cand.length,24);branchCell=cand[Math.floor(rnd()*top)];}
    }else if(branchMode===1){
     const lineU=new Float64Array(this.lines.length);
     for(let li=0;li<this.lines.length;li++){const ln=this.lines[li];let su=0;for(const c of ln.cells)if(g[c]===0)su+=Math.min(bel[c],1-bel[c]);lineU[li]=su;}
     let bestScore=Infinity;
     for(let c=0;c<this.N;c++){if(g[c]!==0)continue;
      const sc=Math.abs(bel[c]-0.5)+0.02*(lineU[this.rowLine[c]]+lineU[this.colLine[c]]);
      if(sc<bestScore){bestScore=sc;branchCell=c;}}
    }else if(branchMode===3){
     let bestScore=-Infinity;
     for(let c=0;c<this.N;c++){if(g[c]!==0)continue;
      const sc=this.activity[c]*(0.55-Math.abs(bel[c]-0.5));
      if(sc>bestScore){bestScore=sc;branchCell=c;}}
    }else{
     let bestD=Infinity;
     for(let c=0;c<this.N;c++){if(g[c]!==0)continue;const d=Math.abs(bel[c]-0.5);if(d<bestD){bestD=d;branchCell=c;}}
    }
    if(branchCell<0){status=this.verify(g)?'solved':'contra';if(status==='solved')return {grid:g.slice(),solved:true};break;}
    branchVal=bel[branchCell]>=0.5?1:2;
    break;
   }
   if(status==='contra'){
    if(this.stats.backtracks-bt0>=btCap)return {grid:null,solved:false,restart:true};
    {const ln=this.lines[this.contraLine??0];this.bumpActivity(ln.cells);}
    let conflictCells=this.conflictCells;
    this.conflictCells=null;
    let resumed=false;
    if(conflictCells==='chrono'){
     while(stack.length){
      const fr=stack.pop();this.undoTo(g,fr.trailLen);
      if(advance(fr)){resumed=true;break;}
     }
    }else{
     if(!conflictCells){
      const ln=this.lines[this.contraLine??0];
      conflictCells=[];
      for(const c of ln.cells)if(g[c]!==0)conflictCells.push(c);
     }
     const cset=new Set(conflictCells);
     let target=-1;
     for(let f=stack.length-1;f>=0;f--){
      const segEnd=f+1<stack.length?stack[f+1].trailLen:this.trail.length;
      let hit=false;
      for(let t=stack[f].trailLen;t<segEnd;t++)if(cset.has(this.trail[t])){hit=true;break;}
      if(hit){target=f;break;}
     }
     if(target>=0){
      while(stack.length-1>target){const fr=stack.pop();this.undoTo(g,fr.trailLen);}
      const fr=stack.pop();this.undoTo(g,fr.trailLen);
      if(advance(fr))resumed=true;
      else{
       while(stack.length){
        const f2=stack.pop();this.undoTo(g,f2.trailLen);
        if(advance(f2)){resumed=true;break;}
       }
      }
     }
    }
    if(!resumed)return {grid:opts.initGrid?null:this.fallback(g,u,v,budgetEnd),solved:false};
    continue;
   }
   if(branchLine)decideLine(branchLine.cells,branchLine.placements);
   else decideCell(branchCell,branchVal);
  }
 }
 lineRepairCost(g,ln){
  work++;
  const L=ln.L,clue=ln.clue,k=clue.length,W1=L+1,INF=1e9;
  const costF=FcB, costG=GcB;
  for(let i=0;i<(k+1)*W1;i++){costF[i]=INF;costG[i]=INF;}
  costF[0]=0;
  for(let i=1;i<=L;i++)costF[i]=costF[i-1]+(g[ln.cells[i-1]]===1?1:0);
  for(let j=1;j<=k;j++){const b=clue[j-1],base=j*W1,pb=(j-1)*W1;
   for(let i=0;i<=L;i++){const st=i-b;
    if(st>=0&&costF[pb+st]<INF){let cst=costF[pb+st];for(let t=st;t<i;t++)if(g[ln.cells[t]]!==1)cst++;costG[base+i]=cst;}}
   for(let i=1;i<=L;i++){const m=costF[base+i-1]<costG[base+i-1]?costF[base+i-1]:costG[base+i-1];
    costF[base+i]=m+(g[ln.cells[i-1]]===1?1:0);}
  }
  return Math.min(costF[k*W1+L],costG[k*W1+L]);
 }
 repairLineRand(g,ln,rnd,noise){
  work++;
  const L=ln.L,clue=ln.clue,k=clue.length,W1=L+1,INF=1e18;
  const costF=FcB, costG=GcB;
  const parF=new Int32Array((k+1)*W1), parG=new Int32Array((k+1)*W1);
  for(let i=0;i<(k+1)*W1;i++){costF[i]=INF;costG[i]=INF;}
  const flipCost=new Float64Array(L);
  for(let i=0;i<L;i++)flipCost[i]=1+noise*rnd();
  const cur=i=>g[ln.cells[i]];
  costF[0]=0;
  for(let i=1;i<=L;i++){costF[i]=costF[i-1]+(cur(i-1)===1?flipCost[i-1]:0);parF[i]=0;}
  for(let j=1;j<=k;j++){const b=clue[j-1],base=j*W1,pb=(j-1)*W1;
   for(let i=0;i<=L;i++){const st=i-b;
    if(st>=0&&costF[pb+st]<INF){let cst=costF[pb+st];for(let t=st;t<i;t++)if(cur(t)!==1)cst+=flipCost[t];costG[base+i]=cst;parG[base+i]=st;}}
   for(let i=1;i<=L;i++){const a=costF[base+i-1],bb=costG[base+i-1];
    costF[base+i]=(a<bb?a:bb)+(cur(i-1)===1?flipCost[i-1]:0);parF[base+i]=a<=bb?0:1;}
  }
  let st=costF[k*W1+L]<=costG[k*W1+L]?0:1;
  const newLine=new Int8Array(L).fill(2);
  let j=k,i=L;
  while(i>0){
   if(st===1){const stt=parG[j*W1+i];for(let t=stt;t<i;t++)newLine[t]=1;i=stt;j--;st=0;}
   else{const p=parF[j*W1+i];newLine[i-1]=2;i--;st=p;}
  }
  const changed=[];
  for(let t=0;t<L;t++){const c=ln.cells[t];if(g[c]!==newLine[t])changed.push(c);}
  return {newLine,changed};
 }
 solveSA(budgetEnd,seed=1){
  let rngState=seed>>>0||1;
  const rnd=()=>{rngState=(rngState*1664525+1013904223)>>>0;return rngState/4294967296;};
  const g=new Int8Array(this.N);
  const u=new Float64Array(this.N), v=new Float64Array(this.N), bel=new Float64Array(this.N);
  this.reinforce=0; this.driftTol=1e-3; this.hField.fill(0);
  // decimate by belief (no propagation)
  let st=this.propagate(g);
  if(st==='solved')return {grid:g,solved:true};
  for(let round=0;round<300;round++){
   if(work>budgetEnd)break;
   const br=this.bp(g,u,v,round===0?30:6,0.65);
   this.beliefs(g,u,v,bel);
   const cand=[];
   for(let c=0;c<this.N;c++)if(g[c]===0)cand.push(c);
   if(!cand.length)break;
   cand.sort((a,b)=>Math.abs(bel[b]-0.5)-Math.abs(bel[a]-0.5)||a-b);
   const batch=Math.max(16,Math.ceil(cand.length*0.04));
   for(let i=0;i<batch;i++){const c=cand[i];g[c]=bel[c]>=0.5?1:2;}
   if(br==='contra')break;
  }
  this.beliefs(g,u,v,bel);
  for(let c=0;c<this.N;c++)if(g[c]===0)g[c]=bel[c]>=0.5?1:2;
  if(this.verify(g))return {grid:g,solved:true};
  // SA repair
  const NL=this.lines.length;
  const costs=new Float64Array(NL);
  let E=0;
  for(let li=0;li<NL;li++){costs[li]=this.lineRepairCost(g,this.lines[li]);E+=costs[li];}
  const best=g.slice(); let bestE=E;
  const workStart=work;
  const budgetSlice=Math.max(1,budgetEnd-workStart);
  let steps=0, sinceImprove=0;
  const violated=[];
  while(work<budgetEnd&&E>0){
   steps++;
   const frac=Math.min(1,(work-workStart)/budgetSlice);
   const T=2.2*Math.pow(0.04/2.2,frac);
   violated.length=0;
   for(let li=0;li<NL;li++)if(costs[li]>0)violated.push(li);
   if(!violated.length)break;
   const li=violated[Math.floor(rnd()*violated.length)];
   const ln=this.lines[li];
   if(rnd()<0.12){
    // single cell flip in violated line
    const c=ln.cells[Math.floor(rnd()*ln.L)];
    const old=g[c]; g[c]=old===1?2:1;
    const rl=this.rowLine[c], cl=this.colLine[c];
    const nrc=this.lineRepairCost(g,this.lines[rl]), ncc=this.lineRepairCost(g,this.lines[cl]);
    const dE=(nrc-costs[rl])+(ncc-costs[cl]);
    if(dE<=0||rnd()<Math.exp(-dE/Math.max(T,1e-9))){E+=dE;costs[rl]=nrc;costs[cl]=ncc;}
    else g[c]=old;
   }else{
    const {newLine,changed}=this.repairLineRand(g,ln,rnd,0.35);
    if(changed.length){
     const perp=new Set();
     for(const c of changed)perp.add(ln.row?this.colLine[c]:this.rowLine[c]);
     const saved=changed.map(c=>g[c]);
     for(let t=0;t<ln.L;t++)g[ln.cells[t]]=newLine[t];
     let dE=-costs[li];
     const newCosts=[];
     for(const pl of perp){const nc=this.lineRepairCost(g,this.lines[pl]);newCosts.push([pl,nc]);dE+=nc-costs[pl];}
     if(dE<=0||rnd()<Math.exp(-dE/Math.max(T,1e-9))){
      E+=dE;costs[li]=0;for(const [pl,nc] of newCosts)costs[pl]=nc;
     }else{
      changed.forEach((c,idx)=>{g[c]=saved[idx];});
     }
    }
   }
   if(E<bestE){bestE=E;best.set(g);sinceImprove=0;if(E===0)break;}
   else if(++sinceImprove>4000){
    // perturb: re-place several violated lines randomly, reset temperature via work frac naturally
    sinceImprove=0;
    for(let q=0;q<6&&violated.length;q++){
     const pl=this.lines[violated[Math.floor(rnd()*violated.length)]];
     const {newLine}=this.repairLineRand(g,pl,rnd,1.5);
     for(let t=0;t<pl.L;t++)g[pl.cells[t]]=newLine[t];
    }
    E=0;for(let li2=0;li2<NL;li2++){costs[li2]=this.lineRepairCost(g,this.lines[li2]);E+=costs[li2];}
    if(E<bestE){bestE=E;best.set(g);}
   }
  }
  if(bestE===0&&this.verify(best))return {grid:best,solved:true};
  return {grid:best,solved:false};
 }
 countPlacements(ln,g){
  if(ln.countVer===ln.ver)return ln.cachedCount;
  work+=2;
  const L=ln.L, clue=ln.clue, k=clue.length, W1=L+1;
  for(let i=0;i<L;i++){const v=g[ln.cells[i]];empP[i+1]=empP[i]+(v===2?1:0);filP[i+1]=filP[i]+(v===1?1:0);}
  const CAP=1e12;
  const Fc=FcB, Gc=GcB;
  Fc[0]=1;
  for(let i=1;i<=L;i++)Fc[i]=g[ln.cells[i-1]]===1?0:Fc[i-1];
  for(let j=1;j<=k;j++){const b=clue[j-1],base=j*W1,pb=(j-1)*W1;
   for(let i=0;i<=L;i++){const st=i-b;Gc[base+i]=(st>=0&&empP[i]-empP[st]===0)?Fc[pb+st]:0;}
   Fc[base]=0;
   for(let i=1;i<=L;i++){Fc[base+i]=g[ln.cells[i-1]]===1?0:Math.min(CAP,Fc[base+i-1]+Gc[base+i-1]);}
  }
  const cnt=Math.min(CAP,Fc[k*W1+L]+Gc[k*W1+L]); ln.cachedCount=cnt; ln.countVer=ln.ver; return cnt;
 }
 enumeratePlacements(ln,g,bel,cap){
  work+=4;
  const L=ln.L, clue=ln.clue, k=clue.length;
  const fixed=new Int8Array(L);
  for(let i=0;i<L;i++)fixed[i]=g[ln.cells[i]];
  const logF=new Float64Array(L),logE=new Float64Array(L);
  for(let i=0;i<L;i++){const b=Math.min(1-1e-9,Math.max(1e-9,bel[ln.cells[i]]));logF[i]=Math.log(b);logE[i]=Math.log(1-b);}
  const out=[];
  const cur=new Int8Array(L).fill(2);
  const suf=new Int32Array(k+1);
  for(let j=k-1;j>=0;j--)suf[j]=suf[j+1]+clue[j]+1;
  const rec=(j,pos,score)=>{
   if(out.length>=cap)return;
   if(j===k){
    for(let i=pos;i<L;i++)if(fixed[i]===1)return;
    let sc=score;for(let i=pos;i<L;i++)sc+=logE[i];
    out.push([sc,cur.slice()]);return;
   }
   const b=clue[j];
   const lastStart=L-(suf[j]-1);
   const cands=[];
   for(let st=pos;st<=lastStart;st++){
    let ok=true,sc=0;
    for(let i=pos;i<st;i++){if(fixed[i]===1){ok=false;break;}sc+=logE[i];}
    if(!ok)break;
    for(let i=st;i<st+b;i++){if(fixed[i]===2){ok=false;break;}sc+=logF[i];}
    if(!ok)continue;
    if(j<k-1&&st+b<L&&fixed[st+b]===1)continue;
    cands.push([sc,st]);
   }
   cands.sort((a,b2)=>b2[0]-a[0]);
   for(const [sc,st] of cands){
    for(let i=st;i<st+b;i++)cur[i]=1;
    rec(j+1,st+b+(j<k-1?1:0),score+sc+(j<k-1&&st+b<L?logE[st+b]:0));
    for(let i=st;i<st+b;i++)cur[i]=2;
    if(out.length>=cap)return;
   }
  };
  rec(0,0,0);
  out.sort((a,b)=>b[0]-a[0]);
  return out.map(x=>x[1]);
 }
 lineRepairCost(g,ln){
  work++;
  const L=ln.L,clue=ln.clue,k=clue.length,W1=L+1,INF=1e9;
  const costF=FcB, costG=GcB;
  for(let i=0;i<(k+1)*W1;i++){costF[i]=INF;costG[i]=INF;}
  costF[0]=0;
  for(let i=1;i<=L;i++)costF[i]=costF[i-1]+(g[ln.cells[i-1]]===1?1:0);
  for(let j=1;j<=k;j++){const b=clue[j-1],base=j*W1,pb=(j-1)*W1;
   for(let i=0;i<=L;i++){const st=i-b;
    if(st>=0&&costF[pb+st]<INF){let cst=costF[pb+st];for(let t=st;t<i;t++)if(g[ln.cells[t]]!==1)cst++;costG[base+i]=cst;}}
   for(let i=1;i<=L;i++){const m=costF[base+i-1]<costG[base+i-1]?costF[base+i-1]:costG[base+i-1];
    costF[base+i]=m+(g[ln.cells[i-1]]===1?1:0);}
  }
  return Math.min(costF[k*W1+L],costG[k*W1+L]);
 }
 repairLineRand(g,ln,rnd,noise){
  work++;
  const L=ln.L,clue=ln.clue,k=clue.length,W1=L+1,INF=1e18;
  const costF=FcB, costG=GcB;
  const parF=new Int32Array((k+1)*W1), parG=new Int32Array((k+1)*W1);
  for(let i=0;i<(k+1)*W1;i++){costF[i]=INF;costG[i]=INF;}
  const flipCost=new Float64Array(L);
  for(let i=0;i<L;i++)flipCost[i]=1+noise*rnd();
  const cur=i=>g[ln.cells[i]];
  costF[0]=0;
  for(let i=1;i<=L;i++){costF[i]=costF[i-1]+(cur(i-1)===1?flipCost[i-1]:0);parF[i]=0;}
  for(let j=1;j<=k;j++){const b=clue[j-1],base=j*W1,pb=(j-1)*W1;
   for(let i=0;i<=L;i++){const st=i-b;
    if(st>=0&&costF[pb+st]<INF){let cst=costF[pb+st];for(let t=st;t<i;t++)if(cur(t)!==1)cst+=flipCost[t];costG[base+i]=cst;parG[base+i]=st;}}
   for(let i=1;i<=L;i++){const a=costF[base+i-1],bb=costG[base+i-1];
    costF[base+i]=(a<bb?a:bb)+(cur(i-1)===1?flipCost[i-1]:0);parF[base+i]=a<=bb?0:1;}
  }
  let st=costF[k*W1+L]<=costG[k*W1+L]?0:1;
  const newLine=new Int8Array(L).fill(2);
  let j=k,i=L;
  while(i>0){
   if(st===1){const stt=parG[j*W1+i];for(let t=stt;t<i;t++)newLine[t]=1;i=stt;j--;st=0;}
   else{const p=parF[j*W1+i];newLine[i-1]=2;i--;st=p;}
  }
  const changed=[];
  for(let t=0;t<L;t++){const c=ln.cells[t];if(g[c]!==newLine[t])changed.push(c);}
  return {newLine,changed};
 }
 solveSA(budgetEnd,seed=1){
  let rngState=seed>>>0||1;
  const rnd=()=>{rngState=(rngState*1664525+1013904223)>>>0;return rngState/4294967296;};
  const g=new Int8Array(this.N);
  const u=new Float64Array(this.N), v=new Float64Array(this.N), bel=new Float64Array(this.N);
  this.reinforce=0; this.driftTol=1e-3; this.hField.fill(0);
  // decimate by belief (no propagation)
  let st=this.propagate(g);
  if(st==='solved')return {grid:g,solved:true};
  for(let round=0;round<300;round++){
   if(work>budgetEnd)break;
   const br=this.bp(g,u,v,round===0?30:6,0.65);
   this.beliefs(g,u,v,bel);
   const cand=[];
   for(let c=0;c<this.N;c++)if(g[c]===0)cand.push(c);
   if(!cand.length)break;
   cand.sort((a,b)=>Math.abs(bel[b]-0.5)-Math.abs(bel[a]-0.5)||a-b);
   const batch=Math.max(16,Math.ceil(cand.length*0.04));
   for(let i=0;i<batch;i++){const c=cand[i];g[c]=bel[c]>=0.5?1:2;}
   if(br==='contra')break;
  }
  this.beliefs(g,u,v,bel);
  for(let c=0;c<this.N;c++)if(g[c]===0)g[c]=bel[c]>=0.5?1:2;
  if(this.verify(g))return {grid:g,solved:true};
  // SA repair
  const NL=this.lines.length;
  const costs=new Float64Array(NL);
  let E=0;
  for(let li=0;li<NL;li++){costs[li]=this.lineRepairCost(g,this.lines[li]);E+=costs[li];}
  const best=g.slice(); let bestE=E;
  const workStart=work;
  const budgetSlice=Math.max(1,budgetEnd-workStart);
  let steps=0, sinceImprove=0;
  const violated=[];
  while(work<budgetEnd&&E>0){
   steps++;
   const frac=Math.min(1,(work-workStart)/budgetSlice);
   const T=2.2*Math.pow(0.04/2.2,frac);
   violated.length=0;
   for(let li=0;li<NL;li++)if(costs[li]>0)violated.push(li);
   if(!violated.length)break;
   const li=violated[Math.floor(rnd()*violated.length)];
   const ln=this.lines[li];
   if(rnd()<0.12){
    // single cell flip in violated line
    const c=ln.cells[Math.floor(rnd()*ln.L)];
    const old=g[c]; g[c]=old===1?2:1;
    const rl=this.rowLine[c], cl=this.colLine[c];
    const nrc=this.lineRepairCost(g,this.lines[rl]), ncc=this.lineRepairCost(g,this.lines[cl]);
    const dE=(nrc-costs[rl])+(ncc-costs[cl]);
    if(dE<=0||rnd()<Math.exp(-dE/Math.max(T,1e-9))){E+=dE;costs[rl]=nrc;costs[cl]=ncc;}
    else g[c]=old;
   }else{
    const {newLine,changed}=this.repairLineRand(g,ln,rnd,0.35);
    if(changed.length){
     const perp=new Set();
     for(const c of changed)perp.add(ln.row?this.colLine[c]:this.rowLine[c]);
     const saved=changed.map(c=>g[c]);
     for(let t=0;t<ln.L;t++)g[ln.cells[t]]=newLine[t];
     let dE=-costs[li];
     const newCosts=[];
     for(const pl of perp){const nc=this.lineRepairCost(g,this.lines[pl]);newCosts.push([pl,nc]);dE+=nc-costs[pl];}
     if(dE<=0||rnd()<Math.exp(-dE/Math.max(T,1e-9))){
      E+=dE;costs[li]=0;for(const [pl,nc] of newCosts)costs[pl]=nc;
     }else{
      changed.forEach((c,idx)=>{g[c]=saved[idx];});
     }
    }
   }
   if(E<bestE){bestE=E;best.set(g);sinceImprove=0;if(E===0)break;}
   else if(++sinceImprove>4000){
    // perturb: re-place several violated lines randomly, reset temperature via work frac naturally
    sinceImprove=0;
    for(let q=0;q<6&&violated.length;q++){
     const pl=this.lines[violated[Math.floor(rnd()*violated.length)]];
     const {newLine}=this.repairLineRand(g,pl,rnd,1.5);
     for(let t=0;t<pl.L;t++)g[pl.cells[t]]=newLine[t];
    }
    E=0;for(let li2=0;li2<NL;li2++){costs[li2]=this.lineRepairCost(g,this.lines[li2]);E+=costs[li2];}
    if(E<bestE){bestE=E;best.set(g);}
   }
  }
  if(bestE===0&&this.verify(best))return {grid:best,solved:true};
  return {grid:best,solved:false};
 }
 countPlacements(ln,g){
  if(ln.countVer===ln.ver)return ln.cachedCount;
  work+=2;
  const L=ln.L, clue=ln.clue, k=clue.length, W1=L+1;
  for(let i=0;i<L;i++){const v=g[ln.cells[i]];empP[i+1]=empP[i]+(v===2?1:0);filP[i+1]=filP[i]+(v===1?1:0);}
  const CAP=1e12;
  const Fc=FcB, Gc=GcB;
  Fc[0]=1;
  for(let i=1;i<=L;i++)Fc[i]=g[ln.cells[i-1]]===1?0:Fc[i-1];
  for(let j=1;j<=k;j++){const b=clue[j-1],base=j*W1,pb=(j-1)*W1;
   for(let i=0;i<=L;i++){const st=i-b;Gc[base+i]=(st>=0&&empP[i]-empP[st]===0)?Fc[pb+st]:0;}
   Fc[base]=0;
   for(let i=1;i<=L;i++){Fc[base+i]=g[ln.cells[i-1]]===1?0:Math.min(CAP,Fc[base+i-1]+Gc[base+i-1]);}
  }
  const cnt=Math.min(CAP,Fc[k*W1+L]+Gc[k*W1+L]); ln.cachedCount=cnt; ln.countVer=ln.ver; return cnt;
 }
 enumeratePlacements(ln,g,bel,cap){
  work+=4;
  const L=ln.L, clue=ln.clue, k=clue.length;
  const fixed=new Int8Array(L);
  for(let i=0;i<L;i++)fixed[i]=g[ln.cells[i]];
  const out=[];
  const cur=new Int8Array(L).fill(2);
  const suf=new Int32Array(k+1);
  for(let j=k-1;j>=0;j--)suf[j]=suf[j+1]+clue[j]+1;
  const rec=(j,pos)=>{
   if(out.length>cap)return;
   if(j===k){
    for(let i=pos;i<L;i++)if(fixed[i]===1)return;
    out.push(cur.slice()); return;
   }
   const b=clue[j];
   const lastStart=L-(suf[j]-1);
   for(let st=pos;st<=lastStart;st++){
    let ok=true;
    for(let i=pos;i<st;i++)if(fixed[i]===1){ok=false;break;}
    if(!ok)break;
    for(let i=st;i<st+b;i++)if(fixed[i]===2){ok=false;break;}
    if(!ok)continue;
    for(let i=st;i<st+b;i++)cur[i]=1;
    rec(j+1,st+b+(j<k-1?1:0));
    for(let i=st;i<st+b;i++)cur[i]=2;
    if(out.length>cap)return;
   }
  };
  rec(0,0);
  if(out.length>cap)return null;
  const scored=out.map(p=>{let sc=0;for(let i=0;i<L;i++){const b=bel[ln.cells[i]];sc+=p[i]===1?Math.log(Math.max(b,1e-9)):Math.log(Math.max(1-b,1e-9));}return [sc,p];});
  scored.sort((a,b)=>b[0]-a[0]);
  return scored.map(x=>x[1]);
 }
 learnNogood(lineIdx,g){
  if(this.nogoods.length>=4000)return;
  const ln=this.lines[lineIdx];
  // literals: assigned cells in line
  let lits=[];
  for(const c of ln.cells)if(g[c]!==0)lits.push([c,g[c]]);
  if(!lits.length)return;
  // minimize: try dropping each literal while line stays contradictory
  const testContra=(ls)=>{
   for(let i=0;i<ln.L;i++)lineBuf[i]=0;
   for(const [c,v] of ls)lineBuf[ln.cells.indexOf(c)]=v;
   return !solveLineExact(ln.L,ln.clue);
  };
  // indexOf in loop is O(L) each; acceptable (rare)
  for(let i=lits.length-1;i>=0;i--){
   const trial=lits.filter((_,j)=>j!==i);
   if(testContra(trial))lits=trial;
  }
  if(lits.length>32||lits.length===0)return;
  const key=lits.map(l=>l[0]+':'+l[1]).sort().join(',');
  if(this.ngKeys.has(key))return;
  this.ngKeys.add(key);
  const id=this.nogoods.length;
  this.nogoods.push(lits);
  for(const [c] of lits)this.ngByCell[c].push(id);
  this.stats.ngLearned=(this.stats.ngLearned||0)+1;
 }
 // returns 'contra' | 'changed' | 'ok'; forces unit nogood literals via trail
 nogoodPropagate(g,fromTrail){
  let changedAny=false;
  const seen=new Set();
  const queue=[];
  for(let t=fromTrail;t<this.trail.length;t++)queue.push(this.trail[t]);
  let guard=0;
  while(queue.length&&guard++<20000){
   const c=queue.pop();
   for(const id of this.ngByCell[c]){
    if(seen.has(id+':'+g[c]))continue;
    const ng=this.nogoods[id];
    let matched=0, unassigned=-1, unVal=0, falsified=false;
    for(const [cell,val] of ng){
     if(g[cell]===val)matched++;
     else if(g[cell]===0){unassigned=cell;unVal=val;}
     else{falsified=true;break;}
    }
    if(falsified)continue;
    if(matched===ng.length){
     this.conflictCells=ng.map(l=>l[0]);
     return 'contra';
    }
    if(matched===ng.length-1&&unassigned>=0){
     this.assign(g,unassigned,unVal===1?2:1);
     queue.push(unassigned);
     changedAny=true;
     this.stats.ngForced=(this.stats.ngForced||0)+1;
    }
    seen.add(id+':'+g[c]);
   }
  }
  return changedAny?'changed':'ok';
 }
 bumpActivity(cells){
  for(const c of cells)this.activity[c]+=this.actBump;
  this.actBump*=1.05;
  if(this.actBump>1e12){for(let i=0;i<this.N;i++)this.activity[i]*=1e-6;this.actBump=1;}
 }
 solveMulti(budgetEnd,seedBase=1){
  const combos=[
   {confThresh:0.999,batchCap:64,damp:0.65,btCap:40,branchMode:0,initNoise:0,bpAvg:0},
   {confThresh:0.999,batchCap:32,damp:0.5,btCap:40,branchMode:2,initNoise:0.5,bpAvg:0},
   {confThresh:0.9995,batchCap:48,damp:0.65,btCap:40,branchMode:2,initNoise:1.0,bpAvg:1},
   {confThresh:0.998,batchCap:96,damp:0.75,btCap:40,branchMode:1,initNoise:0.3,bpAvg:0},
   {confThresh:0.999,batchCap:16,damp:0.4,btCap:60,branchMode:2,initNoise:1.5,bpAvg:1},
   {confThresh:2,batchCap:0,damp:0.65,btCap:120,branchMode:0,initNoise:0.5,bpAvg:0},
   {confThresh:0.999,batchCap:64,damp:0.65,btCap:80,branchMode:0,initNoise:0.8,bpAvg:0,trialCap:400,maxCand:64,probeThresh:3400},
   {confThresh:0.99,batchCap:64,damp:0.65,btCap:80,branchMode:3,initNoise:0.5,bpAvg:0,agreeTheta:0.85},
  ];
  const slices=[80000,80000,120000,120000,200000,200000,320000,320000,500000,500000];
  let lastGrid=null;
  let attempt=0;
  while(work<budgetEnd&&attempt<24){
   const combo=combos[attempt%combos.length];
   const slice=Math.min(budgetEnd,work+slices[Math.min(attempt,slices.length-1)]);
   const o={...combo,seed:(seedBase*1000003+attempt*7919+13)>>>0};
   if(attempt>=combos.length)o.btCap=(o.btCap??40)*2;
   const r=this.solve(slice,o);
   if(r.solved)return r;
   if(r.grid)lastGrid=r.grid;
   attempt++;
   // one SA attempt in the rotation
   if(attempt===4&&work<budgetEnd){
    const rs=this.solveSA(Math.min(budgetEnd,work+250000),(seedBase*31+7)>>>0);
    if(rs.solved)return rs;
    if(rs.grid)lastGrid=rs.grid;
   }
  }
  if(lastGrid&&this.verify(lastGrid))return {grid:lastGrid,solved:true};
  const g=new Int8Array(this.N),u=new Float64Array(this.N),v=new Float64Array(this.N);
  this.bpAvg=0;
  return {grid:this.fallback(g,u,v,budgetEnd),solved:false};
 }
 totalCost(g){
  let E=0;
  for(const ln of this.lines)E+=this.lineRepairCost(g,ln);
  return E;
 }
 repairLineFree(g,ln,freeMask){
  work++;
  const L=ln.L,clue=ln.clue,k=clue.length,W1=L+1,INF=1e18;
  const costF=FcB, costG=GcB;
  const parF=new Int32Array((k+1)*W1), parG=new Int32Array((k+1)*W1);
  for(let i=0;i<(k+1)*W1;i++){costF[i]=INF;costG[i]=INF;}
  const fc=i=>freeMask[ln.cells[i]]?1:1000;
  const cur=i=>g[ln.cells[i]];
  costF[0]=0;
  for(let i=1;i<=L;i++){costF[i]=costF[i-1]+(cur(i-1)===1?fc(i-1):0);parF[i]=0;}
  for(let j=1;j<=k;j++){const b=clue[j-1],base=j*W1,pb=(j-1)*W1;
   for(let i=0;i<=L;i++){const st=i-b;
    if(st>=0&&costF[pb+st]<INF){let cst=costF[pb+st];for(let t=st;t<i;t++)if(cur(t)!==1)cst+=fc(t);costG[base+i]=cst;parG[base+i]=st;}}
   for(let i=1;i<=L;i++){const a=costF[base+i-1],bb=costG[base+i-1];
    costF[base+i]=(a<bb?a:bb)+(cur(i-1)===1?fc(i-1):0);parF[base+i]=a<=bb?0:1;}
  }
  let st=costF[k*W1+L]<=costG[k*W1+L]?0:1;
  const newLine=new Int8Array(L).fill(2);
  let j=k,i=L;
  while(i>0){
   if(st===1){const stt=parG[j*W1+i];for(let t=stt;t<i;t++)newLine[t]=1;i=stt;j--;st=0;}
   else{const p=parF[j*W1+i];newLine[i-1]=2;i--;st=p;}
  }
  let changed=false;
  for(let t=0;t<L;t++){const c=ln.cells[t];if(freeMask[c]&&g[c]!==newLine[t]){g[c]=newLine[t];changed=true;}}
  return changed;
 }
 completeSub(gSub,freeMask,budgetEnd){
  const g=gSub.slice();
  let st=this.propagate(g);
  if(st==='contra')return null;
  if(st==='solved')return g;
  const u=new Float64Array(this.N),v=new Float64Array(this.N),bel=new Float64Array(this.N);
  for(let round=0;round<200&&st==='stuck';round++){
   if(work>budgetEnd)break;
   const br=this.bp(g,u,v,round===0?30:6,0.65);
   if(br==='contra')return null;
   this.beliefs(g,u,v,bel);
   const cand=[];
   for(let c=0;c<this.N;c++)if(g[c]===0)cand.push(c);
   if(!cand.length)break;
   cand.sort((a,b)=>Math.abs(bel[b]-0.5)-Math.abs(bel[a]-0.5)||a-b);
   const batch=Math.max(1,Math.ceil(cand.length*0.04));
   for(let i=0;i<batch;i++){const c=cand[i];g[c]=bel[c]>=0.5?1:2;}
   st=this.propagate(g);
   if(st==='contra')return null;
  }
  this.beliefs(g,u,v,bel);
  for(let c=0;c<this.N;c++)if(g[c]===0)g[c]=bel[c]>=0.5?1:2;
  for(let pass=0;pass<30;pass++){
   if(this.verify(g))break;
   let changed=false;
   for(const ln of this.lines){
    if(this.lineSatisfied(g,ln))continue;
    if(this.repairLineFree(g,ln,freeMask))changed=true;
   }
   if(!changed)break;
  }
  return g;
 }
 solveLNS(budgetEnd,seed=1){
  let rngState=seed>>>0||1;
  const rnd=()=>{rngState=(rngState*1664525+1013904223)>>>0;return rngState/4294967296;};
  const u=new Float64Array(this.N),v=new Float64Array(this.N);
  let cur=this.fallback(new Int8Array(this.N),u,v,Math.min(budgetEnd,work+60000));
  if(this.verify(cur))return {grid:cur,solved:true};
  let curCost=this.totalCost(cur);
  let best=cur.slice(),bestCost=curCost;
  let stagnant=0,iter=0;
  const heights=[5,7,9,6,11,8,13,4];
  while(work<budgetEnd){
   iter++;
   // choose bad line
   const costs=[];
   for(let li=0;li<this.lines.length;li++){const cst=this.lineRepairCost(cur,this.lines[li]);if(cst>0)costs.push(li);}
   if(!costs.length){if(this.verify(cur))return {grid:cur,solved:true};break;}
   const badLi=costs[Math.floor(rnd()*costs.length)];
   const badLn=this.lines[badLi];
   const h=heights[iter%heights.length];
   const gSub=cur.slice();
   const mode=iter%3;
   if(mode===0){
    // free all cells of bad lines (subset if too many)
    let freeCount=0;
    const chosen=[];
    const shuffled=costs.slice();
    for(let i=shuffled.length-1;i>0;i--){const j=Math.floor(rnd()*(i+1));const t=shuffled[i];shuffled[i]=shuffled[j];shuffled[j]=t;}
    for(const li of shuffled){
     if(freeCount>2200)break;
     chosen.push(li); freeCount+=this.lines[li].L;
    }
    for(const li of chosen)for(const c of this.lines[li].cells)gSub[c]=0;
   }else if(mode===2){
    // rectangle neighborhood around a bad-line cell
    const cell=badLn.cells[Math.floor(rnd()*badLn.L)];
    const cx=cell%this.W, cy=(cell/this.W)|0;
    const rw=10+Math.floor(rnd()*14), rh=10+Math.floor(rnd()*14);
    const x0=Math.max(0,Math.min(this.W-rw,cx-Math.floor(rnd()*rw)));
    const y0=Math.max(0,Math.min(this.H-rh,cy-Math.floor(rnd()*rh)));
    for(let y=y0;y<Math.min(this.H,y0+rh);y++)for(let x=x0;x<Math.min(this.W,x0+rw);x++)gSub[y*this.W+x]=0;
   }else if(badLn.row){
    const y0=Math.max(0,Math.min(this.H-h,badLn.idx-Math.floor(rnd()*h)));
    for(let y=y0;y<Math.min(this.H,y0+h);y++)for(let x=0;x<this.W;x++)gSub[y*this.W+x]=0;
   }else{
    const x0=Math.max(0,Math.min(this.W-h,badLn.idx-Math.floor(rnd()*h)));
    for(let x=x0;x<Math.min(this.W,x0+h);x++)for(let y=0;y<this.H;y++)gSub[y*this.W+x]=0;
   }
   const freeMask=new Uint8Array(this.N);
   for(let c=0;c<this.N;c++)if(gSub[c]===0)freeMask[c]=1;
   const slice=Math.min(budgetEnd,work+45000);
   const r=this.solve(slice,{seed:(seed*7919+iter*104729)>>>0,initGrid:gSub,btCap:120,confThresh:0.999,batchCap:24,probeThresh:3000,trialCap:200});
   if(r.solved&&this.verify(r.grid))return {grid:r.grid,solved:true};
   let improved=false;
   const comp=this.completeSub(gSub,freeMask,Math.min(budgetEnd,work+40000));
   if(comp){
    if(this.verify(comp))return {grid:comp,solved:true};
    const nc=this.totalCost(comp);
    if(nc<curCost||(nc<=curCost+2&&rnd()<0.2)){
     cur=comp.slice();curCost=nc;improved=true;
     if(nc<bestCost){best=cur.slice();bestCost=nc;}
    }
   }
   if(improved)stagnant=0;else stagnant++;
   if(stagnant>=25){
    stagnant=0;
    const u2=new Float64Array(this.N),v2=new Float64Array(this.N);
    for(let c=0;c<this.N;c++){u2[c]=(rnd()*2-1)*1.2;v2[c]=(rnd()*2-1)*1.2;}
    cur=this.fallback(new Int8Array(this.N),u2,v2,Math.min(budgetEnd,work+60000));
    if(this.verify(cur))return {grid:cur,solved:true};
    curCost=this.totalCost(cur);
    if(curCost<bestCost){best=cur.slice();bestCost=curCost;}
   }
  }
  if(this.verify(best))return {grid:best,solved:true};
  return {grid:best,solved:false};
 }
 fallback(g0,u0,v0,budgetEnd){
  const g=g0.slice(); const u=u0.slice(), v=v0.slice();
  const bel=new Float64Array(this.N);
  let st=this.propagate(g);
  if(st==='contra'){g.fill(0);u.fill(0);v.fill(0);st=this.propagate(g);}
  if(st==='solved')return g;
  for(let round=0;round<240&&st==='stuck';round++){
   if(work>budgetEnd+120000)break;
   const br=this.bp(g,u,v,10,0.65);
   if(br==='contra')break;
   this.beliefs(g,u,v,bel);
   const cand=[];
   for(let c=0;c<this.N;c++)if(g[c]===0)cand.push(c);
   if(!cand.length)break;
   cand.sort((a,b)=>Math.abs(bel[b]-0.5)-Math.abs(bel[a]-0.5)||a-b);
   const batch=Math.max(1,Math.ceil(cand.length*0.03));
   for(let i=0;i<batch;i++){const c=cand[i];g[c]=bel[c]>=0.5?1:2;}
   st=this.propagate(g);
   if(st==='contra')break;
  }
  this.beliefs(g,u,v,bel);
  for(let c=0;c<this.N;c++)if(g[c]===0)g[c]=bel[c]>=0.5?1:2;
  for(let pass=0;pass<40;pass++){
   if(this.verify(g))break;
   let changed=false;
   for(const ln of this.lines){
    if(this.lineSatisfied(g,ln))continue;
    if(this.repairLine(g,ln))changed=true;
   }
   if(!changed)break;
  }
  return g;
 }
 lineSatisfied(g,ln){
  const clue=ln.clue;let ci=0,run=0;
  for(let i=0;i<ln.L;i++){const v=g[ln.cells[i]];if(v===1)run++;else if(run>0){if(ci>=clue.length||clue[ci++]!==run)return false;run=0;}}
  if(run>0){if(ci>=clue.length||clue[ci++]!==run)return false;}
  return ci===clue.length;
 }
 repairLine(g,ln){
  work++;
  const L=ln.L,clue=ln.clue,k=clue.length,W1=L+1;
  const INF=1e9;
  const costF=new Float64Array((k+1)*W1).fill(INF), costG=new Float64Array((k+1)*W1).fill(INF);
  const parF=new Int32Array((k+1)*W1).fill(-1), parG=new Int32Array((k+1)*W1).fill(-1);
  const cur=i=>g[ln.cells[i]];
  costF[0]=0;
  for(let i=1;i<=L;i++){costF[i]=costF[i-1]+(cur(i-1)===1?1:0);parF[i]=0;}
  for(let j=1;j<=k;j++){const b=clue[j-1],base=j*W1,pb=(j-1)*W1;
   for(let i=0;i<=L;i++){const s=i-b;
    if(s>=0&&costF[pb+s]<INF){let cst=costF[pb+s];for(let t=s;t<i;t++)if(cur(t)!==1)cst++;costG[base+i]=cst;parG[base+i]=s;}}
   for(let i=1;i<=L;i++){const a=costF[base+i-1],bb=costG[base+i-1];const m=a<bb?a:bb;
    costF[base+i]=m+(cur(i-1)===1?1:0);parF[base+i]=a<=bb?0:1;}
  }
  let endState, endCost;
  if(costF[k*W1+L]<=costG[k*W1+L]){endState=0;endCost=costF[k*W1+L];}else{endState=1;endCost=costG[k*W1+L];}
  if(endCost>=INF)return false;
  const newLine=new Int8Array(L).fill(2);
  let j=k,i=L,st=endState;
  while(i>0){
   if(st===1){const s=parG[j*W1+i];for(let t=s;t<i;t++)newLine[t]=1;i=s;j--;st=0;}
   else{const p=parF[j*W1+i]; newLine[i-1]=2; i--; st=p;}
  }
  let changed=false;
  for(let t=0;t<L;t++){const c=ln.cells[t];if(g[c]!==newLine[t]){g[c]=newLine[t];changed=true;}}
  return changed;
 }
}


// CDCL SAT solver (watched literals, VSIDS, 1-UIP, Luby restarts, LBD clause DB)
// + nonogram line automaton encoding. Deterministic: budgets in conflicts/propagations.
class SAT {
 constructor(){
  this.nVars=0;
  this.clauses=[]; // Int32Array lits; learnt flag in this.learnt[]
  this.learnt=[];
  this.lbd=[];
  this.watchers=[]; // per lit index 2*var+sign -> array of clause ids
  this.assign=new Int8Array(1024); // 0 unassigned, 1 true, 2 false (grows)
  this.level=new Int32Array(1024);
  this.reason=new Int32Array(1024);
  this.phase=new Int8Array(1024); // saved phase: 1 true, 2 false
  this.activity=new Float64Array(1024);
  this.seen=new Uint8Array(1024);
  this.trail=[];
  this.trailLim=[];
  this.qhead=0;
  this.varInc=1;
  this.heap=[]; this.heapPos=new Int32Array(1024).fill(-1);
  this.conflicts=0; this.props=0; this.decisions=0;
  this.ok=true;
  this.initPhase=null; // optional Int8Array per var (1/2)
  this.branchable=null; // optional Uint8Array: 1 if var may be branched on
 }
 ensureVar(v){
  if(v<this.assign.length)return;
  let n=this.assign.length; while(n<=v)n*=2;
  const grow=(arr,Fill)=>{const a=new arr.constructor(n);a.set(arr);if(Fill!==undefined)a.fill(Fill,arr.length);return a;};
  this.assign=grow(this.assign); this.level=grow(this.level); this.reason=grow(this.reason);
  this.phase=grow(this.phase); this.activity=grow(this.activity); this.seen=grow(this.seen);
  this.heapPos=grow(this.heapPos,-1);
 }
 newVar(){
  const v=++this.nVars;
  this.ensureVar(v+1);
  this.watchers[2*v]=[]; this.watchers[2*v+1]=[];
  this.phase[v]=this.initPhase&&this.initPhase[v]?this.initPhase[v]:2;
  this.reason[v]=-1;
  if(!this.branchable||this.branchable[v])this.heapPush(v);
  return v;
 }
 // lit helpers: lit = 2*var + (neg?1:0); lit true means var == !neg
 litVal(lit){
  const a=this.assign[lit>>1];
  if(a===0)return 0;
  const isTrue=(a===1)===((lit&1)===0);
  return isTrue?1:-1;
 }
 addClause(lits,learnt=false,lbd=0){
  if(!this.ok)return -1;
  // dedupe + tautology check for initial clauses
  if(!learnt){
   const s=new Set(lits);
   for(const l of s)if(s.has(l^1))return -1;
   lits=[...s];
   // drop lits false at level 0, check satisfied
   const out=[];
   for(const l of lits){const v=this.litVal(l);if(v===1)return -1;if(v===0)out.push(l);}
   lits=out;
   if(lits.length===0){this.ok=false;return -1;}
   if(lits.length===1){
    if(!this.enqueue(lits[0],-1))this.ok=false;
    return -1;
   }
  }
  const id=this.clauses.length;
  this.clauses.push(Int32Array.from(lits));
  this.learnt.push(learnt?1:0);
  this.lbd.push(lbd);
  this.watchers[lits[0]^1].push(id*262144+lits[1]);
  this.watchers[lits[1]^1].push(id*262144+lits[0]);
  return id;
 }
 enqueue(lit,reason){
  const v=lit>>1, val=this.litVal(lit);
  if(val!==0)return val===1;
  this.assign[v]=(lit&1)===0?1:2;
  this.level[v]=this.trailLim.length;
  this.reason[v]=reason;
  this.trail.push(lit);
  this.heapRemove(v);
  return true;
 }
 heapPush(v){
  if(this.heapPos[v]>=0)return;
  let i=this.heap.length; this.heap.push(v); this.heapPos[v]=i;
  this.heapUp(i);
 }
 heapUp(i){
  const h=this.heap;
  while(i>0){const p=(i-1)>>1;if(this.activity[h[p]]>=this.activity[h[i]])break;
   const t=h[p];h[p]=h[i];h[i]=t;this.heapPos[h[p]]=p;this.heapPos[h[i]]=i;i=p;}
 }
 heapDown(i){
  const h=this.heap,n=h.length;
  for(;;){let l=2*i+1,r=l+1,m=i;
   if(l<n&&this.activity[h[l]]>this.activity[h[m]])m=l;
   if(r<n&&this.activity[h[r]]>this.activity[h[m]])m=r;
   if(m===i)break;
   const t=h[m];h[m]=h[i];h[i]=t;this.heapPos[h[m]]=m;this.heapPos[h[i]]=i;i=m;}
 }
 heapRemove(v){
  const i=this.heapPos[v]; if(i<0)return;
  const h=this.heap,last=h[h.length-1];
  h.pop(); this.heapPos[v]=-1;
  if(i<h.length){h[i]=last;this.heapPos[last]=i;this.heapUp(i);this.heapDown(i);}
 }
 heapPopMax(){
  const h=this.heap; if(h.length===0)return -1;
  const top=h[0]; this.heapRemove(top); return top;
 }
 bumpVar(v){
  this.activity[v]+=this.varInc;
  if(this.activity[v]>1e100){for(let i=1;i<=this.nVars;i++)this.activity[i]*=1e-100;this.varInc*=1e-100;}
  if(this.heapPos[v]>=0)this.heapUp(this.heapPos[v]);
 }
 propagate(){
  let confl=-1;
  while(this.qhead<this.trail.length){
   const p=this.trail[this.qhead++];
   this.props++;
   const ws=this.watchers[p];
   let i=0,j=0;
   while(i<ws.length){
    const entry=ws[i];
    const blocker=entry&262143;
    if(this.litVal(blocker)===1){ws[j++]=entry;i++;continue;}
    const cid=Math.floor(entry/262144);
    const cl=this.clauses[cid];
    if(cl===null){i++;continue;}
    if(cl[0]===(p^1)){cl[0]=cl[1];cl[1]=p^1;}
    if(this.litVal(cl[0])===1){ws[j++]=cid*262144+cl[0];i++;continue;}
    let found=false;
    for(let k=2;k<cl.length;k++){
     if(this.litVal(cl[k])!==-1){
      const t=cl[1];cl[1]=cl[k];cl[k]=t;
      this.watchers[cl[1]^1].push(cid*262144+cl[0]);
      found=true;break;
     }
    }
    if(found){i++;continue;}
    ws[j++]=cid*262144+cl[0];i++;
    const v0=this.litVal(cl[0]);
    if(v0===-1){confl=cid;
     while(i<ws.length)ws[j++]=ws[i++];
     ws.length=j;
     this.qhead=this.trail.length;
     return confl;
    }else{
     if(!this.enqueue(cl[0],cid)){confl=cid;
      while(i<ws.length)ws[j++]=ws[i++];
      ws.length=j; this.qhead=this.trail.length; return confl;}
    }
   }
   ws.length=j;
  }
  return confl;
 }
 cancelUntil(lvl){
  if(this.trailLim.length<=lvl)return;
  const target=this.trailLim[lvl];
  for(let i=this.trail.length-1;i>=target;i--){
   const v=this.trail[i]>>1;
   this.phase[v]=this.assign[v];
   this.assign[v]=0; this.reason[v]=-1; this.level[v]=0;
   if(!this.branchable||this.branchable[v])this.heapPush(v);
  }
  this.trail.length=target;
  this.trailLim.length=lvl;
  this.qhead=Math.min(this.qhead,this.trail.length);
 }
 analyze(confl){
  const learnt=[0];
  let idx=this.trail.length-1;
  let p=-1;
  let pathC=0;
  const dl=this.trailLim.length;
  const seen=this.seen;
  const touched=[];
  let cid=confl;
  do{
   const cl=this.clauses[cid];
   // bump clause activity via lbd bookkeeping not needed; bump vars
   for(let j=(p===-1?0:1);j<cl.length;j++){
    const q=cl[j], v=q>>1;
    if(!seen[v]&&this.level[v]>0){
     seen[v]=1; touched.push(v);
     this.bumpVar(v);
     if(this.level[v]>=dl)pathC++;
     else learnt.push(q);
    }
   }
   while(idx>=0&&!seen[this.trail[idx]>>1])idx--;
   p=this.trail[idx--];
   seen[p>>1]=0;
   pathC--;
   cid=this.reason[p>>1];
  }while(pathC>0);
  learnt[0]=p^1;
  for(const v of touched)seen[v]=0;
  // backtrack level + move max-level lit to position 1
  let btLvl=0, maxI=1;
  for(let i=1;i<learnt.length;i++){
   const lv=this.level[learnt[i]>>1];
   if(lv>btLvl){btLvl=lv;maxI=i;}
  }
  if(learnt.length>1){const t=learnt[1];learnt[1]=learnt[maxI];learnt[maxI]=t;}
  // LBD
  const lvls=new Set();
  for(const l of learnt)lvls.add(this.level[l>>1]);
  return {learnt,btLvl,lbd:lvls.size};
 }
 litRedundant(lit,abstractLevels){
  // Sörensson-Bière minimization helper (iterative)
  const stack=[lit];
  const seen=this.seen;
  const touched=[];
  let ok=true;
  while(stack.length&&ok){
   const l=stack.pop();
   const cid=this.reason[l>>1];
   if(cid<0){ok=false;break;}
   const cl=this.clauses[cid];
   for(let i=1;i<cl.length;i++){
    const q=cl[i], v=q>>1;
    if(!seen[v]&&this.level[v]>0){
     if(this.reason[v]>=0&&(abstractLevels&(1<<(this.level[v]%32)))!==0){
      seen[v]=1; touched.push(v); stack.push(q);
     }else{ok=false;break;}
    }
   }
  }
  for(const v of touched)seen[v]=0;
  return ok;
 }
 minimize(learnt){
  if(learnt.length<=1)return learnt;
  let abstractLevels=0;
  for(let i=1;i<learnt.length;i++)abstractLevels|=1<<(this.level[learnt[i]>>1]%32);
  const out=[learnt[0]];
  const seen=this.seen;
  for(let i=1;i<learnt.length;i++){
   const l=learnt[i];
   seen[l>>1]=1;
   if(!this.litRedundant(l,abstractLevels))out.push(l);
   seen[l>>1]=0;
  }
  return out;
 }
 luby(i){
  // standard luby sequence
  let k;
  for(k=1;;k++){const sz=(1<<k)-1;if(i<sz)break;}
  if(i===(1<<k)-2)return 1<<(k-1);
  return this.luby(i-(1<<(k-1))+1);
 }
 reduceDB(){
  // delete half of learnt clauses with lbd>2, worst first (by lbd then size)
  const cand=[];
  for(let i=0;i<this.clauses.length;i++){
   if(this.learnt[i]&&this.clauses[i]!==null&&this.lbd[i]>2)cand.push(i);
  }
  cand.sort((a,b)=>this.lbd[b]-this.lbd[a]||this.clauses[b].length-this.clauses[a].length);
  const kill=new Set(cand.slice(0,cand.length>>1));
  // never kill a clause that is a reason for a current assignment
  for(let v=1;v<=this.nVars;v++)if(this.assign[v]!==0&&this.reason[v]>=0)kill.delete(this.reason[v]);
  for(const cid of kill)this.clauses[cid]=null;
  // rebuild watchers lazily: null clauses skipped in propagate; compact occasionally
  if(this.clauses.length>200000){
   // compact: rebuild clause list + watchers + reasons
   const map=new Map();
   const nc=[],nl=[],nb=[];
   for(let i=0;i<this.clauses.length;i++){
    if(this.clauses[i]===null)continue;
    map.set(i,nc.length); nc.push(this.clauses[i]); nl.push(this.learnt[i]); nb.push(this.lbd[i]);
   }
   this.clauses=nc; this.learnt=nl; this.lbd=nb;
   for(let v=1;v<=this.nVars;v++){if(this.reason[v]>=0)this.reason[v]=map.get(this.reason[v])??-1;}
   for(let li=0;li<this.watchers.length;li++)if(this.watchers[li])this.watchers[li].length=0;
   for(let i=0;i<nc.length;i++){this.watchers[nc[i][0]^1].push(i*262144+nc[i][1]);this.watchers[nc[i][1]^1].push(i*262144+nc[i][0]);}
  }
 }
 solve(maxConflicts,maxProps,opts={}){
  this.useLBD=opts.useLBD!==false;
  this.useTargetPhase=!!opts.useTargetPhase;
  this.varDecay=opts.varDecay??0.95;
  if(!this.ok)return 'unsat';
  let confl=this.propagate();
  if(confl>=0)return 'unsat';
  let restartI=0;
  let sinceRestart=0;
  let restartLimit=this.luby(restartI)*100;
  let sinceReduce=0;
  const lbdQueue=[]; let lbdSum=0, lbdCount=0;
  let bestTrailLen=0;
  const targetPhase=new Int8Array(this.nVars+1);
  while(this.conflicts<maxConflicts&&this.props<maxProps){
   confl=this.propagate();
   if(confl>=0){
    this.conflicts++; sinceRestart++; sinceReduce++;
    if(this.trailLim.length===0)return 'unsat';
    const {learnt,btLvl,lbd}=this.analyze(confl);
    lbdQueue.push(lbd); if(lbdQueue.length>50)lbdQueue.shift();
    lbdSum+=lbd; lbdCount++;
    const minL=this.minimize(learnt);
    this.cancelUntil(btLvl);
    if(minL.length===1){
     if(!this.enqueue(minL[0],-1))return 'unsat';
    }else{
     const cid=this.addClause(minL,true,lbd);
     this.enqueue(minL[0],cid);
    }
    this.varInc*=1/this.varDecay;
    let doRestart=false;
    if(this.useLBD){
     if(lbdQueue.length>=50){
      const avgQ=lbdQueue.reduce((a,b)=>a+b,0)/lbdQueue.length;
      const avgG=lbdSum/Math.max(1,lbdCount);
      if(avgQ>1.2*avgG)doRestart=true;
     }
    }else if(sinceRestart>=restartLimit)doRestart=true;
    if(doRestart){
     this.cancelUntil(0);
     sinceRestart=0; restartI++;
     restartLimit=this.luby(restartI)*100;
     lbdQueue.length=0;
    }
    if(sinceReduce>=2000){this.reduceDB();sinceReduce=0;}
   }else{
    // pick branching var
    let v=-1;
    while(this.heap.length){
     const cand=this.heapPopMax();
     if(this.assign[cand]===0){v=cand;break;}
    }
    if(v<0)return 'sat';
    this.decisions++;
    this.trailLim.push(this.trail.length);
    if(this.trail.length>bestTrailLen){bestTrailLen=this.trail.length;for(let vv=1;vv<=this.nVars;vv++)targetPhase[vv]=this.assign[vv]||targetPhase[vv];}
    const ph=this.useTargetPhase&&targetPhase[v]?targetPhase[v]:this.phase[v];
    const lit=2*v+(ph===1?0:1);
    this.enqueue(lit,-1);
   }
  }
  return 'unknown';
 }
 modelVal(v){return this.assign[v];}
}

// ---------- nonogram encoding ----------
function encodeNonogram(P){
 const sat=new SAT();
 const W=P.W,H=P.H,N=W*H;
 // cell vars 1..N: var = y*W+x+1 ; true = filled
 for(let i=0;i<N;i++)sat.newVar();
 const cellLit=(c,filled)=>2*(c+1)+(filled?0:1);
 function encodeLine(cells,clue){
  const L=cells.length,k=clue.length;
  const X=i=>cells[i]+1; // var id
  if(k===0){for(let i=0;i<L;i++)sat.addClause([2*X(i)+1]);return;}
  const prefix=[0]; for(let j=0;j<k;j++)prefix.push(prefix[j]+clue[j]);
  const sufFrom=new Array(k+1).fill(0);
  for(let j=k-1;j>=0;j--)sufFrom[j]=clue[j]+(j<k-1?1+sufFrom[j+1]:0);
  const minI=j=>j===0?0:prefix[j]+j-1;
  const maxI=j=>L-(j<k?sufFrom[j]-(j>0?0:0):0)-(j>0&&j<k?0:0); // A[j][i]: remaining blocks j.. need sufFrom[j] cells but separator before block j already consumed... compute below properly
  // maxI: i + (cells needed for blocks j..k-1 incl internal separators) <= L ; needed = sufFrom[j] but sufFrom counts block j start..end; cut at i means next block starts >= i, so need i + sufFrom[j] <= L when j<k... but if block j-1 ends at i, separator: block j starts >= i+? A[j][i] defined as cut where cell i-1 is separator-or-end: next block may start at i. So need i + sufFrom[j] <= L. For j=k: i<=L.
  const maxI2=j=>j>=k?L:L-sufFrom[j];
  const A=[]; // A[j] = Map i->var
  for(let j=0;j<=k;j++){A.push(new Map());for(let i=minI(j);i<=maxI2(j);i++)A[j].set(i,sat.newVar());}
  const B=[]; // B[j] Map start->var
  for(let j=0;j<k;j++){B.push(new Map());for(let i=minI(j);i+sufFrom[j]<=L;i++)B[j].set(i,sat.newVar());}
  const aLit=(j,i,neg)=>{const v=A[j].get(i);return v===undefined?null:2*v+(neg?1:0);};
  const bLit=(j,i,neg)=>{const v=B[j].get(i);return v===undefined?null:2*v+(neg?1:0);};
  const xLit=(i,neg)=>2*X(i)+(neg?1:0);
  // units
  sat.addClause([aLit(0,0,false)]);
  sat.addClause([aLit(k,L,false)]);
  for(let j=0;j<=k;j++){
   for(const i of A[j].keys()){
    const a=aLit(j,i,true); // ¬A[j][i]
    if(j<k){
     // skip: A[j][i] ∧ ¬x[i] -> A[j][i+1]
     if(i<L){
      const aNext=aLit(j,i+1,false);
      if(aNext!==null)sat.addClause([a,xLit(i,false),aNext]);
      else sat.addClause([a,xLit(i,false)]); // must start block here (or contradiction via start clause)
     }
     // start: A[j][i] ∧ x[i] -> B[j][i]
     if(i<L){
      const b=bLit(j,i,false);
      if(b!==null)sat.addClause([a,xLit(i,true),b]);
      else sat.addClause([a,xLit(i,true)]); // cell i must be empty
     }
    }else{
     // j==k: remaining cells empty
     if(i<L){sat.addClause([a,xLit(i,true)]);const aNext=aLit(k,i+1,false);if(aNext!==null)sat.addClause([a,aNext]);}
    }
    // predecessor: A[j][i] -> A[j][i-1] ∨ B[j-1][i-b_{j-1}]
    if(i>0){
     const prev=aLit(j,i-1,false);
     const bp=j>0?bLit(j-1,i-clue[j-1],false):null;
     const cl=[a];
     if(prev!==null)cl.push(prev);
     if(bp!==null)cl.push(bp);
     sat.addClause(cl);
     // A[j][i] ∧ x[i-1] -> B[j-1][i-b]
     if(j>0&&bp!==null)sat.addClause([a,xLit(i-1,true),bp]);
     if(j===0)sat.addClause([a,xLit(i-1,true)]);
    }
   }
  }
  for(let j=0;j<k;j++){
   const b=clue[j];
   for(const i of B[j].keys()){
    const bl=bLit(j,i,true);
    for(let t=i;t<i+b;t++)sat.addClause([bl,xLit(t,false)]);
    if(i>0)sat.addClause([bl,xLit(i-1,true)]);
    if(i+b<L)sat.addClause([bl,xLit(i+b,true)]);
    const aNext=aLit(j+1,i+b,false);
    if(aNext!==null)sat.addClause([bl,aNext]);
    const aCur=aLit(j,i,false);
    if(aCur!==null)sat.addClause([bl,aCur]);
   }
  }
  // cover clauses
  for(let i=0;i<L;i++){
   const cl=[xLit(i,true)];
   for(let j=0;j<k;j++){
    for(let st=Math.max(minI(j),i-clue[j]+1);st<=i;st++){
     if(B[j].has(st))cl.push(bLit(j,st,false));
    }
   }
   sat.addClause(cl);
  }
 }
 for(let y=0;y<H;y++){
  const cells=[];for(let x=0;x<W;x++)cells.push(y*W+x);
  encodeLine(cells,P.rows[y]);
 }
 for(let x=0;x<W;x++){
  const cells=[];for(let y=0;y<H;y++)cells.push(y*W+x);
  encodeLine(cells,P.cols[x]);
 }
 return sat;
}
function satSolvePuzzle(P,maxConflicts,maxProps,phaseGrid=null,opts={}){
 const sat=encodeNonogram(P);
 if(phaseGrid){
  for(let c=0;c<P.W*P.H;c++)sat.phase[c+1]=phaseGrid[c]===1?1:2;
 }
 if(opts.cellBranchOnly){
  sat.heap.length=0; sat.heapPos.fill(-1);
  for(let c=0;c<P.W*P.H;c++)sat.heapPush(c+1);
  sat.branchable=new Uint8Array(sat.nVars+1);
  for(let c=0;c<P.W*P.H;c++)sat.branchable[c+1]=1;
 }
 if(opts.cellActivity){
  for(let c=0;c<P.W*P.H;c++){sat.activity[c+1]=opts.cellActivity[c]||0; if(sat.heapPos[c+1]>=0)sat.heapUp(sat.heapPos[c+1]);}
 }
 const r=sat.solve(maxConflicts,maxProps,opts);
 if(r!=='sat')return {solved:false,sat};
 const g=new Int8Array(P.W*P.H);
 for(let c=0;c<P.W*P.H;c++)g[c]=sat.assign[c+1]===1?1:2;
 return {solved:true,grid:g,sat};
}


// ---------- driver ----------
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const TOTAL_WORK = 1200000;
let workOffset=0;
const effWork=()=>getWork()+workOffset;
function fnv(text){let h=2166136261;for(let i=0;i<text.length;i++){h^=text.charCodeAt(i);h=Math.imul(h,16777619);}return h>>>0;}
function gridText(P,g){
 const rows=[];
 for(let y=0;y<P.H;y++){let r='';for(let x=0;x<P.W;x++)r+=g[y*P.W+x]===1?'#':'.';rows.push(r);}
 return rows.join('\n')+'\n';
}
function writeSol(id,P,g){
 mkdirSync(join(OUT_DIR,id),{recursive:true});
 writeFileSync(join(OUT_DIR,id,'solution.txt'),gridText(P,g));
}
function quickFallback(S){
 const g=new Int8Array(S.N);
 let st=S.propagate(g);
 if(st==='contra'){g.fill(0);st=S.propagate(g);}
 if(st==='solved')return g;
 const u=new Float64Array(S.N),v=new Float64Array(S.N),bel=new Float64Array(S.N);
 S.bp(g,u,v,30,0.65);
 S.beliefs(g,u,v,bel);
 for(let c=0;c<S.N;c++)if(g[c]===0)g[c]=bel[c]>=0.5?1:2;
 for(let pass=0;pass<4;pass++){
  if(S.verify(g))break;
  let changed=false;
  for(const ln of S.lines){if(!S.lineSatisfied(g,ln)&&S.repairLine(g,ln))changed=true;}
  if(!changed)break;
 }
 return g;
}
const puzzles=[];
for(const id of readdirSync(IN_DIR).sort()){
 try{
  const text=readFileSync(join(IN_DIR,id,'puzzle.txt'),'utf8');
  const P=parsePuzzle(text);
  if(!(P.W>0&&P.H>0&&P.W<=128&&P.H<=128))continue;
  const S=new Solver(P);
  puzzles.push({id,P,S,seed:fnv(text),solved:false});
 }catch(e){}
}
// format-valid fallback grids first
for(const p of puzzles){
 try{writeSol(p.id,p.P,quickFallback(p.S));}catch(e){
  try{const g=new Int8Array(p.P.W*p.P.H).fill(2);writeSol(p.id,p.P,g);}catch(e2){}
 }
}
function tryWrite(p,r){
 if(r&&r.solved&&r.grid&&p.S.verify(r.grid)){writeSol(p.id,p.P,r.grid);p.solved=true;return true;}
 return false;
}
// phase 1: smallest first
const order=puzzles.slice().sort((a,b)=>a.P.W*a.P.H-b.P.W*b.P.H);
for(const p of order){
 if(effWork()>TOTAL_WORK-200000)break;
 const N=p.P.W*p.P.H;
 const slice=N<1000?50000:N<2500?150000:200000;
 try{tryWrite(p,p.S.solveMulti(Math.min(getWork()+(TOTAL_WORK-150000-effWork()),getWork()+slice),p.seed));}catch(e){}
}
// phase 2: portfolio rounds over unsolved
function transposedAttempt(p,b){
 if(!p.ST){
  const PT={W:p.P.H,H:p.P.W,rows:p.P.cols,cols:p.P.rows};
  p.ST=new Solver(PT);
 }
 const r=p.ST.solveMulti(b,(p.seed^0x27d4eb2f)>>>0);
 if(r.solved&&r.grid){
  const g=new Int8Array(p.P.W*p.P.H);
  for(let y=0;y<p.P.H;y++)for(let x=0;x<p.P.W;x++)g[y*p.P.W+x]=r.grid[x*p.P.H+y];
  return {solved:true,grid:g};
 }
 return {solved:false};
}
const attempts=[
 (p,b)=>p.S.solveMulti(b,(p.seed^0x9e3779b9)>>>0),
 (p,b)=>p.S.solveLNS(b,(p.seed^0x85ebca6b)>>>0),
 (p,b)=>p.S.solve(b,{seed:(p.seed^0xc2b2ae35)>>>0,trialCap:3000,maxCand:128,probeThresh:100000,probeRounds:2,probeByLine:1,btCap:3000,batchCap:32}),
 (p,b)=>transposedAttempt(p,b),
 (p,b)=>p.S.solve(b,{seed:(p.seed^0x165667b1)>>>0,bpFirst:60,bpAvg:1,bpWarm:4,driftTol:2e-3,btCap:400}),
 (p,b)=>p.S.solveMulti(b,(p.seed^0xd3a2646c)>>>0),
 (p,b)=>p.S.solveLNS(b,(p.seed^0xfd7046c5)>>>0),
];
const slices=[200000,250000,200000,250000,200000,300000,300000];
for(let round=0;round<attempts.length;round++){
 for(const p of order){
  if(p.solved)continue;
  const remaining=TOTAL_WORK-150000-effWork();
  if(remaining<=20000)break;
  const b=getWork()+Math.min(slices[round],remaining);
  try{tryWrite(p,attempts[round](p,b));}catch(e){}
  if(p.solved)continue;
  // SAT attempt once per puzzle in round 1
  if(round===1){
   const rem2=TOTAL_WORK-150000-effWork();
   if(rem2>120000){
    try{
     const g=new Int8Array(p.S.N); p.S.propagate(g);
     const u=new Float64Array(p.S.N),v=new Float64Array(p.S.N);
     p.S.bp(g,u,v,60,0.65);
     const bel=new Float64Array(p.S.N); p.S.beliefs(g,u,v,bel);
     const phase=new Int8Array(p.S.N); for(let c=0;c<p.S.N;c++)phase[c]=g[c]!==0?g[c]:(bel[c]>=0.5?1:2);
     const props=Math.min(4000000,Math.floor(rem2*20));
     const rs=satSolvePuzzle(p.P,200000,props,phase,{cellBranchOnly:true});
     workOffset+=Math.floor(rs.sat.props/24);
     if(rs.solved)tryWrite(p,{solved:true,grid:rs.grid});
    }catch(e){}
   }
  }
 }
}
// final fallback polish for unsolved with remaining reserve
for(const p of order){
 if(p.solved)continue;
 try{
  const g=p.S.fallback(new Int8Array(p.S.N),new Float64Array(p.S.N),new Float64Array(p.S.N),TOTAL_WORK);
  if(p.S.verify(g)){writeSol(p.id,p.P,g);p.solved=true;}
  else writeSol(p.id,p.P,g);
 }catch(e){}
}
