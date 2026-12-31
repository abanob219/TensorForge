"use strict";
// Dependency-free regression test of the exact inline demo script. Minimal
// DOM shim supports the events and node operations this page uses; this is
// not a substitute for the optional real-browser layout test.
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const vm = require("node:vm");
const {execFileSync} = require("node:child_process");
const crypto = require("node:crypto");
const root = path.resolve(__dirname,"..");
const html = fs.readFileSync(path.join(root,"docs/index.html"),"utf8");
const payload = html.match(/<script type="application\/json" id="checkpoint">([\s\S]*?)<\/script>/)[1];
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const model = JSON.parse(payload);
const checkpoint = path.join(root,"build/demo.ckpt");
assert.equal(model.source_checkpoint_sha256,crypto.createHash("sha256").update(fs.readFileSync(checkpoint)).digest("hex"));

class Node {
  constructor(tag="div"){this.tagName=tag;this.children=[];this._text="";this.value="";this.style={};this.dataset={};this.listeners={};this.attrs={};}
  append(...children){this.children.push(...children);}
  replaceChildren(...children){this.children=[...children];this._text="";}
  set textContent(v){this._text=String(v);this.children=[];}
  get textContent(){return this._text+this.children.map(c=>c.textContent).join("");}
  setAttribute(k,v){this.attrs[k]=v;}
  getAttribute(k){return this.attrs[k];}
  addEventListener(k,fn){(this.listeners[k]??=[]).push(fn);}
  trigger(k){for(const fn of this.listeners[k]||[])fn({target:this});}
}
const elements=new Map([...html.matchAll(/\bid="([\w]+)"/g)].map(([,id])=>[id,new Node()]));
elements.get("checkpoint").textContent=payload;
const document={getElementById:(id)=>elements.get(id),createElement:t=>new Node(t),createTextNode:t=>{const n=new Node();n.textContent=t;return n;}};
const context=vm.createContext({document,console});
vm.runInContext(script,context);
const el=id=>elements.get(id), change=(id,val)=>{el(id).value=String(val);el(id).trigger("change");};
assert.equal(el("prediction").textContent,"V1");
assert.equal(el("matrix").children.filter(x=>x.className?.includes("cell mask")).length,36);
assert.equal(el("matrix").children.filter(x=>x.className?.includes("cell allowed")).length,45);
change("slot1",7);assert.equal(el("prediction").textContent,"V7");
change("query",0);assert.equal(el("prediction").textContent,"V6");
change("head",2);change("row",0);assert.match(el("attentionSummary").textContent,/Row sum: 100.000000% · Masked weights: 8/);
el("matrix").children.find(c=>c.dataset.query===4&&c.dataset.key===0).trigger("click");assert.equal(el("row").value,4);
el("reset").trigger("click");assert.equal(el("prediction").textContent,"V1");
assert.equal(el("row").value,8);

const grid=vm.runInContext(`(()=>{
 let total=0,matches=0,maxRowError=0,maxMaskedWeight=0,maxProbabilityError=0;
 for(let a=0;a<8;a++)for(let b=0;b<8;b++)for(let c=0;c<8;c++)for(let q=0;q<3;q++){
  const values=[a,b,c],result=infer(makeIds(values,q)),ranked=rank(result.probabilities);
  total++;if(ranked[0].i===values[q]+5)matches++;
  maxProbabilityError=Math.max(maxProbabilityError,Math.abs(result.probabilities.reduce((a,v)=>a+v,0)-1));
  for(const h of result.attention)for(let i=0;i<9;i++){
   maxRowError=Math.max(maxRowError,Math.abs(h[i].reduce((a,v)=>a+v,0)-1));
   for(let j=i+1;j<9;j++)maxMaskedWeight=Math.max(maxMaskedWeight,Math.abs(h[i][j]));
  }
 }
 return {total,matches,maxRowError,maxMaskedWeight,maxProbabilityError};
})()`,context);
assert.equal(grid.total,1536);assert.equal(grid.matches,1536);
assert.equal(grid.maxMaskedWeight,0);assert.ok(grid.maxRowError<1e-12);assert.ok(grid.maxProbabilityError<1e-12);
const cases=[[6,1,3],[0,0,0],[7,7,7],[7,0,5],[1,2,3],[0,3,7],[4,5,6],[2,6,1]];
let maxNativeDifference=0,nativeComparisons=0;
for(const values of cases)for(let q=0;q<3;q++){
 const js=vm.runInContext(`(()=>{const ids=makeIds(${JSON.stringify(values)},${q});return {prefix:ids.map(i=>vocab[i]).join(" "),ranked:rank(infer(ids).probabilities)};})()`,context);
 const native=JSON.parse(execFileSync(path.join(root,"build/tensorforge"),["infer","--checkpoint",checkpoint,"--prefix",js.prefix,"--top-k","13"],{encoding:"utf8"}));
 assert.equal(native.answer,js.ranked[0].token);
 native.top_scores.forEach((score,i)=>{
  assert.equal(score.token,js.ranked[i].token);
  const diff=Math.abs(score.probability-js.ranked[i].p);
  maxNativeDifference=Math.max(maxNativeDifference,diff);assert.ok(diff<1e-7,`Native parity: ${js.prefix} / ${score.token}`);nativeComparisons++;
 });
}
const causalError=vm.runInContext(`(()=>{
 const a=infer(makeIds([6,1,3],1)).logits,b=infer(makeIds([6,1,7],2)).logits;
 return Math.max(...a.slice(0,6).flatMap((row,i)=>row.map((v,j)=>Math.abs(v-b[i][j]))));
})()`,context);
assert.ok(causalError<1e-12);
console.log(JSON.stringify({grid,nativeCases:24,nativeComparisons,maxNativeDifference,causalError,ui:"DOM-shim interaction checks passed (not browser/layout verification)"},null,2));
