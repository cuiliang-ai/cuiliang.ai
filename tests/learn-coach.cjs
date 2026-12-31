// 装有 Playwright 和 Edge 时：node tests/learn-coach.cjs [Hugo 输出目录]
const assert=require('node:assert/strict');
const path=require('node:path');
const {chromium}=require('playwright');
const root=process.argv[2]?path.resolve(process.argv[2]):path.join(__dirname,'..','static');
const base='http://learn.test/learn/';

async function checkConcepts(p){
 for(const [folder,id,correct,caption] of [
  ['chemistry','mole',3,'上排 6 个氧原子，下排 9 个'],['math','chain',2,'6.1 cm²/cm'],['physics','centripetal',1,'拉力提供向心力']
 ]){
  await p.goto(base+folder+'/#lesson/'+id);
  await p.click('.concept-switch button:last-child');
  assert((await p.innerText('.concept-frame:visible p')).includes(caption));
  await p.click('.concept-board summary');
  assert(await p.locator('.concept-board details p').isVisible());
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await p.click('[data-act=lessonquiz]');
  assert.equal(await p.locator('.answergrid button').count(),3);
  assert.equal(await p.locator('.law-guide,.concept-board,.retell').count(),0);
  await p.click('[data-act=hint]');
  assert.equal(await p.locator('.hintbox .formula').count(),0);
  await p.click(`[data-act=answer][data-v="${correct}"]`);
  await p.click('[data-act=judge]');
  assert.equal(await p.locator('#feedback .retell details[open]').count(),0);
  await p.click('#feedback .retell summary');
  assert(await p.locator('#feedback .retell details[open]').isVisible());
  await p.click('#feedback.positive .law-review summary');
  assert(await p.locator('#feedback .law-notes').isVisible());
  await p.click('.submitrow a');
  assert.match(await p.innerText('#testlist .subtle'),/1 \/ 3/);
  await p.click('.old-practice summary');
  await p.click(`.old-practice .qtext[data-v="${id}-1"]`);
  assert(await p.locator('#entry').isVisible());
 }
 await p.goto(base+'chemistry/#lesson/sodium');
 await p.click('.qtext[data-v="sodium-3"]');
 await p.fill('#entry','0.4');
 await p.click('.mole-bridge a');
 await p.waitForSelector('.concept-board');
 await p.goBack();await p.reload();
 assert.equal(await p.inputValue('#entry'),'0.4');
}

async function check(browser,width,height){
 const p=await browser.newPage({offline:true,reducedMotion:'reduce',viewport:{width,height}});
 const errors=[];
 p.on('pageerror',e=>errors.push(e.message));
 p.setDefaultTimeout(5000);
 await p.route('**/*',route=>{
  const u=new URL(route.request().url());
  if(!u.href.startsWith(base)){errors.push(u.href);return route.abort()}
  return route.fulfill({path:path.join(root,u.pathname.slice(1),u.pathname.endsWith('/')?'index.html':'')});
 });
 const click=(act,v)=>p.locator(`[data-act="ct${act}"]${v===undefined?'':`[data-v="${v}"]`}`).click();
 const checkLift=async()=>{
  await p.waitForSelector('#ctTime');
  assert.equal(await p.inputValue('#ctNote'),'合力向下');
  assert.equal(await p.getAttribute('.ct-pick[aria-pressed=true]','data-v'),'1');
  assert.equal(await p.locator('.ct-prompt p').count(),1);
 };
 const checkPaper=async()=>{
  assert.equal(await p.inputValue('#ctLabel'),'第 6 题');
  assert.equal(await p.inputValue('#ctTopic'),'energy');
  assert.equal(await p.inputValue('#ctNote'),'先看落差');
  assert.equal(await p.locator('.ct-prompt p').count(),3);
 };
 await p.goto(base);
 await p.click('.sc-physics .poster');
 await click('Pick',1);await p.fill('#ctNote','合力向下');await click('Hint');
 await click('Choose','paper');
 await p.selectOption('#ctTopic','energy');await p.fill('#ctLabel','第 6 题');await p.fill('#ctNote','先看落差');
 for(let i=0;i<3;i++)await click('Hint');
 const back=p.getByRole('button',{name:'返回电梯题'});
 assert(await back.isVisible(),'学校作业应有明确的返回入口');
 assert(await back.evaluate(b=>{
  const r=b.getBoundingClientRect();
  return r.top>=0&&r.bottom<=innerHeight&&r.right<=innerWidth&&b.scrollWidth<=b.clientWidth+1&&
   b.contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2));
 }),`看完提示后返回入口必须在视口内且可点击：${width}`);
 await p.goBack();await checkLift();
 await p.goForward();await p.reload();await checkPaper();
 await back.click();await checkLift();
 await click('Choose','paper');await checkPaper();
 await click('Reveal');
 await p.click('.ct-tip .law-guide summary');
 assert.match(await p.innerText('.ct-tip'),/系统.*机械能守恒/s);
 await p.click('.ct-why a');
 assert.match(p.url(),/#lesson\/energy$/);
 await p.goBack();await p.waitForSelector('.ct-why');
 await click('Edit');await checkPaper();
 await p.goBack();await p.waitForSelector('.ct-why');
 await p.goForward();await checkPaper();
 await click('Reveal');await back.click();await checkLift();
 await click('Choose','paper');await click('Done');await back.click();await checkLift();
 await p.goBack();await p.waitForSelector('.ct-end');
 await p.goForward();await checkLift();

 const saved=()=>p.evaluate(()=>localStorage.getItem('physics-roam-bj-v1'));
 const before=await saved();
 await click('Parent');await click('Trial');
 await click('Choose','energy');await p.fill('#ctNote','试用草稿');
 await click('Choose','paper');await click('Hint');
 await p.getByRole('button',{name:'返回滑道题'}).click();
 assert.equal(await p.inputValue('#ctNote'),'试用草稿');
 await click('Exit');await checkLift();
 assert.equal(await saved(),before);
 await p.goto(base+'physics/#map');
 await p.click('[data-act="formulas"]');
 await p.fill('#formulaquery','胡克定律');
 const gravity=p.locator('.law-hit').filter({has:p.locator('a[href$="lesson/gravity"]')});
 await gravity.locator('summary').click();
 assert.match(await gravity.innerText(),/N\/kg.*N\/m.*伸长或压缩/s);
 await gravity.locator('a').click();
 const guide=p.locator('.lecture .law-guide');
 assert.match(await guide.innerText(),/近地面.*19\.6 N.*3 cm.*0\.03 m.*6 N/s);
 assert(await p.locator('.support-sketch svg').isVisible());
 await p.click('.exphead a');
 await p.click('.labextra .law-guide summary');
 assert(await p.locator('.labextra dd').last().isVisible());
 await p.goBack();await p.waitForSelector('.lecture .law-guide');
 await p.click('[data-act=lessonquiz]');
 assert.equal(await p.locator('.support-sketch').count(),0);
 await p.click('[data-act=hint]');
 await p.click('.hintbox .law-guide summary');
 assert(await p.locator('.hintbox dd').first().isVisible());
 await p.getByRole('button',{name:/总是竖直向上/}).click();
 await p.click('[data-act=judge]');
 const feedback=p.locator('#feedback.negative');
 assert.match(await feedback.innerText(),/弹性形变.*支持力.*属于弹力.*光滑.*忽略摩擦.*垂直斜面/s);
 await feedback.locator('summary').click();
 assert(await feedback.locator('.support-sketch svg').isVisible());
 assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
 await p.click('.submitrow a');await p.waitForSelector('.lecture .law-guide');
 await p.goBack();await p.waitForSelector('#feedback.negative');
 await p.reload();await p.waitForSelector('#feedback .law-review');
 await p.click('[data-act=nextquiz]');
 assert.match(await p.innerText('.taskcard h1'),/圆环/);
 await checkConcepts(p);
 assert.deepEqual(errors,[]);
 await p.close();
 console.log(`${width}×${height} 作业往返、试用隔离、公式检索、三科图解与辨析、选练、错答推理和返回续答通过`);
}

(async()=>{
 const browser=await chromium.launch({channel:'msedge'});
 try{
  await check(browser,1254,800);
  await check(browser,1024,600);
  await check(browser,320,640);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
