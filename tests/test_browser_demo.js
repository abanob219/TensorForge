"use strict";
const assert = require("node:assert/strict");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { execFileSync } = require("node:child_process");
const { chromium } = require("playwright");

const root = path.resolve(__dirname, "..");
const cli = path.join(root, "build", "tensorforge");
const checkpoint = path.join(root, "build", "demo.ckpt");

(async () => {
  const browser = await chromium.launch({
    headless: true,
    ...(process.env.CHROMIUM_PATH ? {executablePath: process.env.CHROMIUM_PATH} : {})
  });
  try {
    const page = await browser.newPage({viewport:{width:1280,height:900}});
    const errors = [], requests = [];
    page.on("pageerror", e => errors.push(e.message));
    page.on("request", r => { if (!r.url().startsWith("file:")) requests.push(r.url()); });
    await page.goto(pathToFileURL(path.join(root,"docs","index.html")).href);
    assert.equal(await page.locator("#prediction").innerText(),"V1");
    assert.equal(await page.locator(".cell.mask").count(),36);
    assert.equal(await page.locator(".cell.allowed").count(),45);
    await page.selectOption("#slot1","7");
    assert.equal(await page.locator("#prediction").innerText(),"V7");
    await page.selectOption("#query","0");
    assert.equal(await page.locator("#prediction").innerText(),"V6");
    await page.selectOption("#head","2");
    await page.selectOption("#row","0");
    assert.match(await page.locator("#attentionSummary").innerText(),/Row sum: 100.000000% · Masked weights: 8/);
    await page.locator('[data-query="4"][data-key="0"]').click();
    assert.equal(await page.locator("#row").inputValue(),"4");
    await page.locator("#reset").click();
    assert.equal(await page.locator("#prediction").innerText(),"V1");
    assert.equal(await page.locator("#row").inputValue(),"8");
    const grid = await page.evaluate(() => {
      let matches = 0, total = 0, maxRowError = 0, maxMaskedWeight = 0, maxProbabilityError = 0;
      for(let a=0;a<8;a++)for(let b=0;b<8;b++)for(let c=0;c<8;c++)for(let q=0;q<3;q++){
        const values=[a,b,c],result=infer(makeIds(values,q)),ranked=rank(result.probabilities);
        total++; if(ranked[0].i===values[q]+5)matches++;
        maxProbabilityError=Math.max(maxProbabilityError,Math.abs(result.probabilities.reduce((s,v)=>s+v,0)-1));
        for(const h of result.attention)for(let i=0;i<9;i++){
          maxRowError=Math.max(maxRowError,Math.abs(h[i].reduce((s,v)=>s+v,0)-1));
          for(let j=i+1;j<9;j++)maxMaskedWeight=Math.max(maxMaskedWeight,Math.abs(h[i][j]));
        }
      }
      return {matches,total,maxRowError,maxMaskedWeight,maxProbabilityError};
    });
    assert.equal(grid.total,1536);
    assert.equal(grid.matches,1536);
    assert.equal(grid.maxMaskedWeight,0);
    assert.ok(grid.maxRowError<1e-12);
    assert.ok(grid.maxProbabilityError<1e-12);
    const cases=[[6,1,3],[0,0,0],[7,7,7],[7,0,5],[1,2,3],[0,3,7],[4,5,6],[2,6,1]];
    let maxNativeDifference=0, nativeComparisons=0;
    for(const values of cases)for(let q=0;q<3;q++){
      const js=await page.evaluate(({values,q})=>{
        const ids=makeIds(values,q);
        return {prefix:ids.map(i=>vocab[i]).join(" "),ranked:rank(infer(ids).probabilities).slice(0,3)};
      },{values,q});
      const native=JSON.parse(execFileSync(cli,["infer","--checkpoint",checkpoint,"--prefix",js.prefix],{encoding:"utf8"}));
      assert.equal(native.answer,js.ranked[0].token);
      native.top_scores.forEach((score,i)=>{
        assert.equal(score.token,js.ranked[i].token);
        const diff=Math.abs(score.probability-js.ranked[i].p);
        maxNativeDifference=Math.max(maxNativeDifference,diff);
        assert.ok(diff<1e-7,`Native parity: ${js.prefix} / ${score.token}`);
        nativeComparisons++;
      });
    }
    // Regression check: modifying only future keys/tokens cannot change earlier logits.
    const causalError=await page.evaluate(()=>{
       const a=infer(makeIds([6,1,3],1)).logits;
       const b=infer(makeIds([6,1,7],2)).logits;
       return Math.max(...a.slice(0,6).flatMap((row,i)=>row.map((v,j)=>Math.abs(v-b[i][j]))));
    });
    assert.ok(causalError<1e-12);
    await page.setViewportSize({width:390,height:844});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+1),"mobile viewport overflow");
    await page.selectOption("#slot2","4");
    await page.selectOption("#query","2");
    assert.equal(await page.locator("#prediction").innerText(),"V4");
    assert.deepEqual(errors,[]);
    assert.deepEqual(requests,[]);
    console.log(JSON.stringify({grid,nativeCases:24,nativeComparisons,maxNativeDifference,causalError,ui:"desktop and mobile interactions passed",externalNetworkRequests:requests.length},null,2));
  } finally {
    await browser.close();
  }
})().catch(error=>{console.error(error);process.exitCode=1;});
