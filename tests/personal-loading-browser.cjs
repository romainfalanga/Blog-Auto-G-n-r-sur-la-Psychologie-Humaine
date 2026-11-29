// Real Worker + in-memory D1: initial page ready at first frame, prepared navigation and persistence.
// CHROMIUM_PATH=/usr/bin/chromium node tests/personal-loading-browser.cjs
const {chromium}=require('playwright');
const {DatabaseSync}=require('node:sqlite');
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve(__dirname,'..'),out=process.env.TEST_ARTIFACTS_DIR||path.join(root,'work/chargement-pages/browser');fs.mkdirSync(out,{recursive:true});
function deferred(){let resolve;const promise=new Promise(r=>resolve=r);return {promise,resolve}}
(async()=>{
 const {default:worker}=await import(require('node:url').pathToFileURL(path.join(root,'journal/src/worker.mjs')).href);
 const db=new DatabaseSync(':memory:');for(const f of fs.readdirSync(path.join(root,'journal/migrations')).filter(f=>f.endsWith('.sql')).sort())db.exec(fs.readFileSync(path.join(root,'journal/migrations',f),'utf8'));
 function prepare(sql){let params=[];return {bind(...p){params=p;return this},async first(){return db.prepare(sql).get(...params)||null},async all(){return {results:db.prepare(sql).all(...params)}},async run(){return {meta:{changes:db.prepare(sql).run(...params).changes}}}}}
 let queue=Promise.resolve();const env={PUBLIC_ORIGIN:'https://loading.test',FREE_ACCESS_ENABLED:'true',DB:{prepare,batch(items){const task=queue.then(async()=>{db.exec('BEGIN');try{const result=[];for(const item of items)result.push(await item.run());db.exec('COMMIT');return result}catch(e){db.exec('ROLLBACK');throw e}});queue=task.catch(()=>{});return task}}};
 const tasks=[],ctx={waitUntil(p){tasks.push(p)}},errors=[],gates=new Map(),requests=[];let failure=false;
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined}),context=await browser.newContext({viewport:{width:1440,height:900}}),page=await context.newPage();page.on('pageerror',e=>errors.push(e.message));
 function hold(url,method='GET'){const gate={arrived:deferred(),release:deferred()},key=method+' '+url;gates.set(key,gate);return {arrived:gate.arrived.promise,release(){gates.delete(key);gate.release.resolve()}}}
 await page.route('https://loading.test/**',async route=>{
  const r=route.request(),url=new URL(r.url());requests.push({path:url.pathname,method:r.method(),type:r.resourceType()});
  if(!/^\/(?:api|app)\//.test(url.pathname)&&r.resourceType()!=='document')return route.fulfill({status:204,body:''});
  const gate=gates.get(r.method()+' '+url.pathname);if(gate){gate.arrived.resolve();await gate.release.promise}
  if(failure&&url.pathname==='/api/self-profile'&&r.method()==='GET'){failure=false;return route.fulfill({status:503,contentType:'application/json',body:JSON.stringify({error:'Indisponibilité de test'})})}
  const result=await worker.fetch(new Request(r.url(),{method:r.method(),headers:r.headers(),body:r.postData()||undefined}),env,ctx);await route.fulfill({status:result.status,headers:Object.fromEntries(result.headers),body:await result.text()});
 });
 async function api(url,method='GET',data){return page.evaluate(async({url,method,data})=>{const r=await fetch(url,{method,headers:data?{'Content-Type':'application/json'}:{},body:data?JSON.stringify(data):undefined});return {status:r.status,...await r.json()}},{url,method,data})}
 async function capture(name){assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);await page.screenshot({path:path.join(out,name+'.png'),fullPage:true})}
 await page.addInitScript(()=>{window.initialSnapshots=[];document.addEventListener('DOMContentLoaded',()=>{const snapshot=phase=>{const main=document.querySelector('main');window.initialSnapshots.push({phase,title:main?.querySelector('h1')?.textContent,ready:Boolean(document.querySelector('#self-profile-form,#people-editor,#events-editor')),loading:[...document.querySelectorAll('main .page-loading,main .loading,main [aria-busy=true]')].some(n=>n.getClientRects().length),presentation:document.querySelector('#self-profile-form [name=first_name]')?.value,text:main?.innerText})};setTimeout(()=>snapshot('DOMContentLoaded-settled'),0);requestAnimationFrame(()=>snapshot('first-frame'))})});
 async function noFlash(){assert.equal(await page.getByText('Connectez-vous pour ouvrir votre espace.',{exact:true}).count(),0);assert.equal(await page.getByRole('heading',{name:'Articles aimés',exact:true}).count(),0)}
 const tile=href=>page.locator('.home-tile[href="'+href+'"]');
 async function home(){
  await page.locator('.site-back[href="/accueil/"]').click();
  await tile('/mes-sujets/').locator('.home-num').waitFor();
 }
 let checks=0;const firstFrames=[];
 try{
  await page.goto('https://loading.test/mon-compte/');await page.getByRole('button',{name:'Créer mon compte',exact:true}).waitFor();
  assert.equal((await api('/api/auth/register','POST',{email:'loading@example.test',password:'Temporary test password 123',role:'member'})).status,200);
  let profile=await api('/api/self-profile');const legacy={self_description:'Présentation historique conservée',occupation:'Activité conservée',self_perception:'Ancien texte',recurring_patterns:'Ancien schéma',emotions:'Calme',current_context:'Contexte historique',what_brings_me:'Comprendre',what_helps_me:'Marcher',life_rhythm:'Régulier'};
  profile=await api('/api/self-profile','PUT',{...legacy,first_name:'Camille',expected_revision:profile.revision});assert.equal(profile.status,200);
  await api('/api/people','POST',{creation_id:'ready-person',display_name:'Camille proche',role:'friend',relationship_text:'Une relation déjà enregistrée.'});
  await api('/api/life-events','POST',{creation_id:'ready-event',title:'Un moment déjà enregistré',kind:'positive',description:'Un souvenir personnel.',date_precision:'year',date_start:'2020',people_ids:[]});
  const account=await api('/api/me');for(let index=0;index<3;index++)db.prepare("INSERT INTO monthly_usage(user_id,kind,operation_id,period_id,state) VALUES(?,'message',?,?,'consumed')").run(account.user.id,'ui-used-'+index,account.quotas.messages.period.id);
  db.prepare("INSERT INTO monthly_usage(user_id,kind,operation_id,period_id,state) VALUES(?,'review','ui-initial-review',?,'consumed')").run(account.user.id,account.quotas.reviews.period.id);
  const renewal=new Date(account.quotas.messages.renews_at).toLocaleDateString('fr-FR',{day:'numeric',month:'long',timeZone:'Europe/Paris'}).replace(/^1 /,'1ᵉʳ ');
  for(const width of [320,390,768,1440]){
   await page.setViewportSize({width,height:900});
   for(const [route,title,ready,content]of [['mon-compte','Mon compte','#self-profile-form','Camille'],['mes-proches','Mes proches','#people-editor','Camille proche'],['ma-ligne-de-vie','Ma ligne de vie','#events-editor','Un moment déjà enregistré']]){
    requests.length=0;const response=await page.goto('https://loading.test/'+route+'/',{waitUntil:'domcontentloaded'});
    assert.match(response.headers()['cache-control'],/private/);assert.match(response.headers()['cache-control'],/no-store/);
    await page.waitForFunction(()=>initialSnapshots.length===2);const snapshots=await page.evaluate(()=>initialSnapshots);firstFrames.push({route,width,snapshots});
    assert.equal(snapshots.length,2);for(const frame of snapshots){assert.equal(frame.title,title);assert.equal(frame.ready,true,route+' '+frame.phase);assert.equal(frame.loading,false);assert.ok(route==='mon-compte'?frame.presentation===content:frame.text.includes(content),route+' real content '+frame.phase)}
    const fetched=requests.filter(r=>r.path.startsWith('/api/'));
    // The appointment widget fetches its own data; the bootstrapped page data is never fetched twice.
    assert.ok(fetched.every(r=>route==='mon-compte'&&r.method==='GET'&&r.path==='/api/care/appointment')&&fetched.length<=1,'initial requests: '+JSON.stringify(fetched));
    if(route==='mon-compte'){assert.match(await page.locator('#account-progress').innerText(),/Il vous reste 97 messages et 0 bilan/);assert.ok((await page.locator('#account-progress').innerText()).includes('jusqu’au '+renewal+'.'));assert.match(await page.locator('#account-progress').innerText(),/par mois, bilan initial inclus/)}
    assert.equal(await page.locator(ready).count(),1);await noFlash();await capture(route+'-'+width+'-ready');checks++;
   }
  }
  await page.setViewportSize({width:1440,height:900});await home();
  const oldView=await page.locator('main').innerText(),held=hold('/api/self-profile');await tile('/mon-compte/').click();await held.arrived;
  assert.equal(new URL(page.url()).pathname,'/accueil/');assert.equal(await page.locator('main').innerText(),oldView);await noFlash();await capture('navigation-pending-keeps-old-page');
  held.release();await page.locator('#self-profile-form').waitFor();assert.equal(new URL(page.url()).pathname,'/mon-compte/');assert.equal(await page.locator('#self-profile-form [name=first_name]').inputValue(),'Camille');await noFlash();checks++;
  await home();await tile('/mes-proches/').click();await page.locator('#people-editor').waitFor();
  await home();const older=hold('/api/self-profile'),latest=hold('/api/life-events');await tile('/mon-compte/').click();await older.arrived;
  await tile('/ma-ligne-de-vie/').click();await latest.arrived;assert.equal(new URL(page.url()).pathname,'/accueil/');latest.release();await page.locator('#events-editor').waitFor();
  const oldResponse=page.waitForResponse(r=>new URL(r.url()).pathname==='/api/self-profile');older.release();await oldResponse;await page.evaluate(()=>new Promise(requestAnimationFrame));assert.equal(await page.locator('h1').innerText(),'Ma ligne de vie');assert.equal(new URL(page.url()).pathname,'/ma-ligne-de-vie/');assert.equal(await page.locator('#self-profile-form').count(),0);checks++;
  await home();await tile('/mon-compte/').click();await page.locator('#self-profile-form').waitFor();
  assert.equal(await page.locator('#view textarea').count(),0);assert.deepEqual(await page.locator('#self-profile-form input,#self-profile-form select,#self-profile-form textarea').evaluateAll(nodes=>nodes.map(n=>n.name)),['first_name','last_name','birth_date','gender','gender_description']);assert.equal(await page.locator('#view #mes-articles').count(),0);
  const input=page.locator('#self-profile-form [name=first_name]');assert.equal(await input.inputValue(),'Camille');await input.fill('Camille modifiée');
  await page.locator('#self-profile-form').getByRole('button',{name:'Enregistrer',exact:true}).click();await page.getByText('Informations enregistrées.',{exact:true}).waitFor();
  profile=await api('/api/self-profile');for(const [key,value]of Object.entries(legacy))assert.equal(profile.profile[key],value);assert.equal(profile.profile.first_name,'Camille modifiée');checks++;
  await input.fill('Brouillon local');profile=await api('/api/self-profile','PUT',{first_name:'Changement autre onglet',occupation:'Activité modifiée ailleurs',expected_revision:profile.revision});
  await page.locator('#self-profile-form').getByRole('button',{name:'Enregistrer',exact:true}).click();await page.getByRole('button',{name:'Comparer la version enregistrée',exact:true}).click();
  assert.equal(await input.inputValue(),'Brouillon local');await page.locator('.self-profile-saved').filter({hasText:'Prénom ou pseudonyme : Changement autre onglet'}).waitFor();assert.ok((await page.locator('.self-profile-saved').allInnerTexts()).includes('Prénom ou pseudonyme : Changement autre onglet'));
  await page.getByRole('button',{name:'Conserver mon brouillon pour un nouvel enregistrement',exact:true}).click();await page.locator('#self-profile-form').getByRole('button',{name:'Enregistrer',exact:true}).click();await page.getByText('Informations enregistrées.',{exact:true}).waitFor();profile=await api('/api/self-profile');assert.equal(profile.profile.occupation,'Activité modifiée ailleurs');assert.equal(profile.profile.first_name,'Brouillon local');checks++;
  const save=hold('/api/self-profile','PUT');await input.fill('Premier texte');await page.locator('#self-profile-form').getByRole('button',{name:'Enregistrer',exact:true}).click();await save.arrived;await input.fill('Premier texte et la suite');save.release();await page.getByText('Enregistré. Les modifications saisies pendant l’enregistrement restent à sauvegarder.',{exact:true}).waitFor();assert.equal(await input.inputValue(),'Premier texte et la suite');
  await home();await tile('/mes-proches/').click();await page.locator('#people-editor').waitFor();await page.goBack();await tile('/mon-compte/').waitFor();await page.goBack();await page.locator('#self-profile-form').waitFor();assert.equal(await input.inputValue(),'Premier texte et la suite');await page.locator('#self-profile-form').getByRole('button',{name:'Enregistrer',exact:true}).click();await page.getByText('Informations enregistrées.',{exact:true}).waitFor();await page.reload();await page.locator('#self-profile-form').waitFor();assert.equal(await input.inputValue(),'Premier texte et la suite');checks++;
  const identity={first_name:'Alex',last_name:'Martin',birth_date:'1990-05-02',gender:'self_described',gender_description:'Mes mots personnels'};
  for(const [name,value]of Object.entries(identity)){const control=page.locator('#self-profile-form [name="'+name+'"]');if(name==='gender')await control.selectOption(value);else await control.fill(value)}
  const identityRequest=page.waitForRequest(r=>new URL(r.url()).pathname==='/api/self-profile'&&r.method()==='PUT');await page.locator('#self-profile-form').getByRole('button',{name:'Enregistrer',exact:true}).click();
  const identityPayload=(await identityRequest).postDataJSON();assert.deepEqual(Object.keys(identityPayload).sort(),[...Object.keys(identity),'expected_revision'].sort());
  await page.getByText('Informations enregistrées.',{exact:true}).waitFor();profile=await api('/api/self-profile');for(const [name,value]of Object.entries(identity))assert.equal(profile.profile[name],value);
  for(const key of ['self_perception','recurring_patterns','emotions','current_context','what_brings_me','what_helps_me','life_rhythm'])assert.equal(profile.profile[key],legacy[key]);assert.equal(profile.profile.self_description,legacy.self_description);checks++;
  await page.reload();await page.locator('#self-profile-form').waitFor();for(const [name,value]of Object.entries(identity))assert.equal(await page.locator('#self-profile-form [name="'+name+'"]').inputValue(),value);
  await home();await tile('/mes-proches/').click();await page.locator('#people-editor').waitFor();await home();failure=true;await tile('/mon-compte/').click();await page.getByRole('button',{name:'Recharger mes informations',exact:true}).click();await page.locator('#self-profile-form').waitFor();assert.equal(await input.inputValue(),'Alex');checks++;
  assert.deepEqual(errors,[]);fs.writeFileSync(path.join(out,'first-frames.json'),JSON.stringify(firstFrames,null,2));console.log(checks+' ready-page/navigation/persistence scenarios passed; no JavaScript errors or overflow.');
 }finally{for(const gate of gates.values())gate.release.resolve();await browser.close();await Promise.allSettled(tasks);db.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
