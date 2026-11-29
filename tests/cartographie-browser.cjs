// Run with: PLAYWRIGHT_BROWSERS_PATH=/path/to/browsers node tests/cartographie-browser.cjs
// Browser-only integration checks; every API response is synthetic and local.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const root=path.resolve(__dirname,'..');
const data=JSON.parse(fs.readFileSync(path.join(root,'data/cartographie.json'),'utf8'));
const {childhoodHTML,symptomsHTML,asset}=require('./fixtures/built-map.cjs');
const fixture=(answers={},version=1)=>({answers,version,feedback:{},notes:{factors:{},outcomes:{}},resources:{prot_amities:1},ambre_notes:[],updated_at:1794830400,consent:true,locked:true});
const pause=()=>{let resolve;const promise=new Promise(done=>{resolve=done});return {promise,resolve}};

(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined});let passed=0;
 async function pageFor(options={}){
  const draftKey=options.symptoms?'symptomes-brouillon-v2':'cartographie-brouillon-v1';
  const document=options.symptoms?symptomsHTML:childhoodHTML;
  const context=await browser.newContext({viewport:{width:options.width||1440,height:1000},...(options.touch?{hasTouch:true,isMobile:true}:{})}),page=await context.newPage();
  const server={account:options.anonymous?null:{id:'synthetic-member'},map:options.map||null,puts:[],requests:[],meRequests:0,errors:[],beforePut:null,beforeMe:options.beforeMe||null,meFailure:Boolean(options.meFailure),beforeGet:options.beforeGet||null,getFailure:Boolean(options.getFailure),deleteFailure:false,putFailure:false,inflight:0,maxInflight:0};
  page.on('pageerror',error=>server.errors.push(error.message));page.on('dialog',dialog=>{server.errors.push('native dialog: '+dialog.message());dialog.dismiss()});
  // Confirmations are a site window now: accept each one as soon as it opens, and never expect a browser dialog.
  if(options.autoConfirm!==false)await page.addInitScript(()=>new MutationObserver(()=>{const confirm=document.querySelector('dialog.carto-confirm[open] [data-confirm]');if(confirm)confirm.click()}).observe(document,{childList:true,subtree:true,attributes:true,attributeFilter:['open']}));
  if(options.accountDraft)await page.addInitScript(draft=>localStorage.setItem('cartographie-brouillon-v1:synthetic-member',JSON.stringify(draft)),options.accountDraft);
  if(options.draft)await page.addInitScript(({draft,key})=>{if(!sessionStorage.getItem('draft-seeded')){localStorage.setItem(key,JSON.stringify(draft));sessionStorage.setItem('draft-seeded','1')}},{draft:options.draft,key:draftKey});
  const initial=options.initial;const initialText=typeof initial==='string'?initial:JSON.stringify(initial);
  const snapshotScript='<script>document.addEventListener("DOMContentLoaded",function(){function snapshot(){return {loading:document.querySelector("[data-cartographie-app]").dataset.loading,loaderVisible:!document.querySelector("[data-loading-status]").hidden,selected:Array.from(document.querySelectorAll("[data-level][aria-pressed=true]")).map(n=>[n.closest("[data-factor]").dataset.factor,n.dataset.level])};}window.cartoAtReady=snapshot();requestAnimationFrame(function(){window.cartoAtFrame=snapshot();});});</script>';
  const html=document.replace('</head>',(initialText?'<script id="cartographie-initial" type="application/json">'+initialText.replace(/</g,'\\u003c')+'</script>':'')+'</head>').replace('</body>',snapshotScript+'</body>');
  await page.route('https://carto.test/**',async route=>{
   const request=route.request(),url=new URL(request.url()),method=request.method();
   if(url.pathname==='/')return route.fulfill({contentType:'text/html',body:html});
   if(/^\/(?:css|js|data|images)\//.test(url.pathname))return asset(route,url.pathname);
   if(url.pathname==='/api/me'){server.meRequests++;if(server.beforeMe)await server.beforeMe();if(server.meFailure)return route.abort('failed');return route.fulfill({contentType:'application/json',body:JSON.stringify({user:server.account})});}
   if(url.pathname===(options.symptoms?'/api/symptomes':'/api/cartographie')){
    server.requests.push(method);
    if(method==='GET'){if(server.beforeGet)await server.beforeGet();if(server.getFailure)return route.fulfill({status:503,json:{error:'Chargement indisponible.'}});return route.fulfill({json:{cartographie:server.map}})}
    if(method==='PUT'){
     const body=request.postDataJSON();server.puts.push(body);server.inflight++;server.maxInflight=Math.max(server.maxInflight,server.inflight);
     if(server.beforePut)await server.beforePut(body);
     server.inflight--;
     if(server.putFailure)return route.fulfill({status:503,json:{error:'Connexion momentanément indisponible.'}});
     if(body.version!==(server.map?.version||0))return route.fulfill({status:409,json:{error:'Version différente.'}});
     server.map={...fixture({},(server.map?.version||0)+1),...body,version:(server.map?.version||0)+1};
     return route.fulfill({json:{cartographie:server.map}});
    }
    if(method==='DELETE'){if(server.deleteFailure)return route.fulfill({status:503,json:{error:'Suppression indisponible.'}});server.map=null;return route.fulfill({json:{cartographie:null}})}
   }
   return route.fulfill({status:404,body:''});
  });
  await page.goto('https://carto.test/');
  if(options.waitForLoad!==false){await page.waitForFunction(()=>document.querySelector('[data-cartographie-app]').dataset.loading==='false');await page.locator('.carto-theme-panel').first().waitFor();}
  return {page,context,server};
 }
 async function check(name,fn){if(process.env.CARTOGRAPHY_BROWSER_CASE&&!name.includes(process.env.CARTOGRAPHY_BROWSER_CASE))return;await fn();passed++;console.log('PASS '+name)}
 async function opened(page,id='violences'){const panel=page.locator('[data-theme="'+id+'"]');if(!await panel.evaluate(node=>node.open))await panel.locator('summary').click();return panel}
 async function select(page,id,value){const factor=data.factors.find(f=>f.id===id);await opened(page,factor.group);const button=page.locator('[data-factor="'+id+'"] [data-level="'+value+'"]');await button.click();return button}
 async function saved(page){try{await page.waitForFunction(()=>document.querySelector('[data-save]').dataset.state==='saved',{},{timeout:7000})}catch(error){console.error('Save UI:',await page.locator('[data-save]').innerText());throw error}}
 try{
  await check('on a touch screen the note window focuses its heading and never a field',async()=>{
   const map=fixture({abus_physique:2});const {page,context,server}=await pageFor({width:390,map,touch:true});await opened(page);
   await page.locator('[data-factor="abus_physique"] .carto-note-add').tap();await page.locator('[data-note-dialog]').waitFor();
   assert.equal(await page.evaluate(()=>document.activeElement.id),'carto-note-title');assert.deepEqual(server.errors,[]);await context.close();
  });
  for (const width of [320,390,768,1440]) await check('note dialog saves explicitly, cancels and restores focus at '+width+'px', async()=>{
   const map=fixture({abus_physique:2,adoption:0,controle_psychologique:'unknown'});map.notes.factors.abus_physique='Précision déjà enregistrée.';
   const {page,context,server}=await pageFor({width,map});await opened(page);
   const button=page.locator('[data-factor="abus_physique"] .carto-note-add');
   await page.locator('[data-factor="abus_physique"] .carto-see').click();await page.locator('[data-dialog-close]').click();
   await button.click();const modal=page.locator('[data-note-dialog]'),area=modal.locator('textarea');
   assert.equal(await modal.getAttribute('aria-labelledby'),'carto-note-title');
   assert.equal(await page.locator('[data-note-title]').innerText(),data.factors.find(f=>f.id==='abus_physique').label);
   // With a mouse and keyboard the field takes the focus; a touch screen gets the heading (see the touch check below).
   assert.equal(await page.evaluate(()=>document.activeElement.id),'carto-note-editor');assert.equal(await area.inputValue(),'Précision déjà enregistrée.');
   await page.keyboard.press('Tab');assert.equal(await page.locator('[data-note-cancel]').evaluate(n=>n===document.activeElement),true);await page.keyboard.press('Tab');assert.equal(await page.locator('[data-note-save]').evaluate(n=>n===document.activeElement),true);await page.keyboard.press('Tab');assert.equal(await page.evaluate(()=>document.activeElement.closest('[data-note-dialog]')!==null),true);
   await area.fill('Brouillon à annuler');await page.waitForTimeout(800);assert.equal(server.puts.length,0);
   assert.equal(await page.evaluate(()=>localStorage.getItem('cartographie-brouillon-v1:synthetic-member')),null);
   await page.keyboard.press('Escape');await modal.waitFor({state:'hidden'});assert.equal(await button.evaluate(n=>n===document.activeElement),true);
   await button.click();assert.equal(await area.inputValue(),'Précision déjà enregistrée.');await area.fill('Autre brouillon');await page.locator('[data-note-cancel]').click();await modal.waitFor({state:'hidden'});assert.equal(server.puts.length,0);
   await button.click();await area.fill('Une précision enregistrée explicitement.');
   assert.equal(await area.getAttribute('maxlength'),'1000');
   // Reduced viewport simulates the space left by a software keyboard.
   if(width<901){await page.setViewportSize({width,height:450});await area.focus();}
   const bounds=await modal.evaluate(n=>{const r=n.getBoundingClientRect(),save=n.querySelector('[data-note-save]').getBoundingClientRect();return {left:r.left,right:r.right,top:r.top,bottom:r.bottom,saveBottom:save.bottom}});
   assert.ok(bounds.left>=0&&bounds.right<=width&&bounds.top>=0&&bounds.bottom<=(width<901?450:1000),JSON.stringify(bounds));assert.ok(bounds.saveBottom<=bounds.bottom);
   assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
   await page.screenshot({path:path.resolve(root,'work/mon-enfance/note-'+width+'.png')});
   await page.locator('[data-note-save]').click();await modal.waitFor({state:'hidden'});assert.equal(await button.evaluate(n=>n===document.activeElement),true);await saved(page);
   assert.equal(server.map.notes.factors.abus_physique,'Une précision enregistrée explicitement.');assert.deepEqual(server.map.answers,map.answers);assert.deepEqual(server.map.resources,map.resources);
   assert.equal(await page.locator('[data-factor="abus_physique"] .carto-note-preview').innerText(),server.map.notes.factors.abus_physique);
   await button.click();await area.fill('');await page.locator('[data-note-save]').click();await saved(page);assert.equal(Object.hasOwn(server.map.notes.factors,'abus_physique'),false);assert.equal(await button.evaluate(n=>n===document.activeElement),true);
   assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('note save failure preserves recovery draft and retry; conflict exposes both note versions',async()=>{
   const map=fixture({abus_physique:2});map.notes.factors.abus_physique='Note initiale';
   const {page,context,server}=await pageFor({map});await opened(page);server.putFailure=true;
   const button=page.locator('[data-factor="abus_physique"] .carto-note-add'),area=page.locator('[data-note-dialog] textarea');
   await button.click();await area.fill('Note conservée après panne');await page.locator('[data-note-save]').click();await page.getByRole('button',{name:'Réessayer l’enregistrement',exact:true}).waitFor();
   assert.equal(server.map.notes.factors.abus_physique,'Note initiale');
   assert.equal(await page.evaluate(()=>JSON.parse(localStorage.getItem('cartographie-brouillon-v1:synthetic-member')).notes.factors.abus_physique),'Note conservée après panne');
   await button.click();assert.equal(await area.inputValue(),'Note conservée après panne');await page.locator('[data-note-cancel]').click();server.putFailure=false;
   await page.getByRole('button',{name:'Réessayer l’enregistrement',exact:true}).click();await saved(page);assert.equal(server.map.notes.factors.abus_physique,'Note conservée après panne');
   server.map={...server.map,version:server.map.version+1,notes:{factors:{abus_physique:'Version distante différente'},outcomes:{}}};
   await button.click();await area.fill('Version locale différente');await page.locator('[data-note-save]').click();await page.getByRole('button',{name:'Garder mes réponses affichées',exact:true}).waitFor();
   await page.locator('.carto-note-conflicts summary').click();assert.match(await page.locator('.carto-note-conflicts').innerText(),/Version locale différente/);assert.match(await page.locator('.carto-note-conflicts').innerText(),/Version distante différente/);
   await button.click();assert.equal(await area.inputValue(),'Version locale différente');await page.keyboard.press('Escape');
   await page.getByRole('button',{name:'Garder mes réponses affichées',exact:true}).click();await saved(page);assert.equal(server.map.notes.factors.abus_physique,'Version locale différente');assert.equal(server.map.answers.abus_physique,2);assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('folded results show descriptions, distinct detail, generous spacing and editable outcome notes',async()=>{
   const {page,context,server}=await pageFor({width:390,map:fixture({abus_physique:2,abus_emotionnel:1})});await page.locator('[data-tab="results"]').click();
   const card=page.locator('article.carto-card').first(),id=await card.getAttribute('data-outcome');
   assert.equal(await card.locator('.carto-card-body').count(),0);assert.ok((await card.locator(':scope > .carto-desc').innerText()).length>20);
   const spacing=await card.evaluate(n=>n.querySelector('.carto-feedback .carto-fb').getBoundingClientRect().top-n.querySelector('.carto-from-line').getBoundingClientRect().bottom);assert.ok(spacing>=28,spacing);
   await card.locator('.carto-detail').click();assert.equal(await card.locator('.carto-desc').count(),1);assert.ok((await card.locator('.carto-link-text').first().innerText()).length>30);
   assert.doesNotMatch(await page.locator('[data-results]').innerText(),/Ces rapprochements ne décrivent|Seul un professionnel peut évaluer/);
   await card.locator('.carto-note-add').click();await page.locator('[data-note-dialog] textarea').fill('Ma manifestation au quotidien');await page.locator('[data-note-save]').click();await saved(page);assert.equal(server.map.notes.outcomes[id],'Ma manifestation au quotidien');
   await card.locator('.carto-detail').click();assert.equal(await card.locator('.carto-card-body').count(),0);await card.locator('.carto-note-add').click();assert.equal(await page.locator('[data-note-dialog] textarea').inputValue(),'Ma manifestation au quotidien');await page.keyboard.press('Escape');assert.equal(await card.locator('.carto-note-add').evaluate(n=>n===document.activeElement),true);
   await card.locator('.carto-note-add').click();await page.locator('[data-note-dialog] textarea').fill('');await page.locator('[data-note-save]').click();await saved(page);assert.equal(await card.locator('.carto-note-add').count(),0);assert.equal(await card.locator('.carto-detail').evaluate(n=>n===document.activeElement),true);
   await card.getByRole('button',{name:'Pas moi',exact:true}).click();await page.locator('[data-focus="row:'+id+'"]').click();
   assert.ok(await page.locator('.carto-row-description').count());assert.deepEqual(server.errors,[]);await context.close();
  });
  for(const anonymous of [false,true])await check('bootstrap '+(anonymous?'anonymous':'member')+' is ready at DOMContentLoaded without initial API roundtrips',async()=>{
   const map=fixture({critique:2});const initial={page:'/cartographie/',responses:{'/api/me':{status:200,body:{user:anonymous?null:{id:'synthetic-member'}}},'/api/cartographie':{status:200,body:{cartographie:map}}}};
   const {page,context,server}=await pageFor({anonymous,map,initial,draft:{answers:{abus_physique:1}}});
   await page.waitForFunction(()=>window.cartoAtFrame);const ready=await page.evaluate(()=>window.cartoAtReady);assert.equal(ready.loading,'false');assert.equal(ready.loaderVisible,false);assert.deepEqual(await page.evaluate(()=>window.cartoAtFrame),ready);assert.deepEqual(ready.selected,anonymous?[['abus_physique','1']]:[['critique','1']]);assert.equal(server.meRequests,0);assert.deepEqual(server.requests,[]);
   if(!anonymous){server.map=fixture({abus_sexuel:1},2);await select(page,'critique',0);await page.getByRole('button',{name:'Charger la version enregistrée',exact:true}).click();await saved(page);assert.deepEqual(server.requests,['PUT','GET']);assert.equal(await page.locator('[data-factor="abus_sexuel"] [data-level="1"]').getAttribute('aria-pressed'),'true');}
   assert.deepEqual(server.errors,[]);await context.close();
  });
  for(const initial of ['{broken',{page:'/wrong/',responses:{'/api/me':{status:200,body:{user:null}}}}])await check('invalid bootstrap falls back to ordinary session and map requests '+(typeof initial),async()=>{
   const {page,context,server}=await pageFor({initial,map:fixture({critique:2})});assert.equal(server.meRequests,1);assert.deepEqual(server.requests,['GET']);assert.equal(await page.locator('[data-factor="critique"] [data-level="1"]').getAttribute('aria-pressed'),'true');assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('bootstrap map errors remain errors and a retry consumes no stale bootstrap',async()=>{
   const initial={page:'/cartographie/',responses:{'/api/me':{status:200,body:{user:{id:'synthetic-member'}}},'/api/cartographie':{status:503,body:{error:'indisponible'}}}};
   const {page,context,server}=await pageFor({initial,map:fixture({critique:2})});assert.equal(server.meRequests,0);assert.deepEqual(server.requests,[]);await page.getByRole('button',{name:'Réessayer le chargement',exact:true}).click();await saved(page);assert.deepEqual(server.requests,['GET']);assert.equal(await page.locator('[data-factor="critique"] [data-level="1"]').getAttribute('aria-pressed'),'true');assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('bootstrap session errors do not pretend the visitor is verified anonymous',async()=>{
   const initial={page:'/cartographie/',responses:{'/api/me':{status:503,body:{error:'indisponible'}}}};
   const {page,context,server}=await pageFor({initial});assert.match(await page.locator('[data-save]').innerText(),/Connexion non vérifiée/);assert.equal(server.meRequests,0);assert.deepEqual(server.requests,[]);assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('six independent closed accordions, anonymous local-only answers and stable focus',async()=>{
   const {page,context,server}=await pageFor({anonymous:true});assert.equal(await page.locator('.carto-theme-panel').count(),6);assert.equal(await page.locator('.carto-theme-panel[open]').count(),0);assert.equal(await page.locator('[data-theme="ressources"]').count(),0);assert.equal(await page.locator('input[type=checkbox]').count(),0);
   const button=await select(page,'abus_physique',1);assert.equal(await button.evaluate(node=>node===document.activeElement),true);await opened(page,'negligence');assert.equal(await page.locator('.carto-theme-panel[open]').count(),2);assert.equal(await button.getAttribute('aria-pressed'),'true');
   const row=page.locator('[data-factor="abus_physique"]');await row.locator('.carto-note-add').click();const note=page.locator('[data-note-dialog] textarea');await note.fill('Une précision personnelle synthétique.');await page.waitForTimeout(900);assert.equal(await note.evaluate(node=>node===document.activeElement),true);assert.equal(server.puts.length,0);assert.equal(server.requests.length,0);assert.equal(await page.evaluate(()=>JSON.parse(localStorage.getItem('cartographie-brouillon-v1')).answers.abus_physique),1);assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('connected first answer autosaves with consent and explicit Non survives a reload',async()=>{
   const {page,context,server}=await pageFor();await select(page,'abus_physique',0);await saved(page);assert.equal(server.puts.length,1);assert.equal(server.puts[0].consent,true);assert.equal(server.map.answers.abus_physique,0);assert.equal(await page.locator('.carto-card').count(),0);await page.reload();await page.locator('.carto-theme-panel').first().waitFor();await opened(page);assert.equal(await page.locator('[data-factor="abus_physique"] [data-level="0"]').getAttribute('aria-pressed'),'true');assert.equal(await page.locator('.carto-theme-panel[open]').count(),1);assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('stored retired feedback and notes survive editing without moving to a new card',async()=>{
   const map=fixture({abus_physique:1});map.feedback={att_desorganise:'oui',icd_6b81:'oui',pat_migration_adjustment:'non'};map.notes.outcomes={att_desorganise:'Mon vécu adulte enregistré.'};
   const {page,context,server}=await pageFor({map});await select(page,'abus_physique',0);await saved(page);
   assert.deepEqual(server.map.feedback,map.feedback);assert.deepEqual(server.map.notes,map.notes);
   assert.equal(Object.hasOwn(server.map.feedback,'att_desorganisation_enfant'),false);assert.equal(Object.hasOwn(server.map.feedback,'icd_6b81_boulimie'),false);
   assert.equal(await page.locator('[data-focus="feedback:att_desorganise:oui"]').count(),0);
   await page.reload();await saved(page);assert.deepEqual(server.map.feedback,map.feedback);assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('anonymous drafts retain historical identifiers and unlinked experiences show an honest empty state',async()=>{
   const draft={answers:{},feedback:{att_desorganise:'oui'},notes:{factors:{},outcomes:{att_desorganise:'Ancienne note.'}},resources:{}};
   const {page,context,server}=await pageFor({anonymous:true,draft});await select(page,'migration',1);
   const stored=await page.evaluate(()=>JSON.parse(localStorage.getItem('cartographie-brouillon-v1')));
   assert.deepEqual(stored.feedback,draft.feedback);assert.deepEqual(stored.notes,draft.notes);assert.equal(stored.answers.migration,1);
   assert.equal(await page.locator('.carto-card').count(),0);assert.match(await page.locator('[data-results]').innerText(),/Aucun rapprochement suffisamment documenté/);
   assert.equal(server.puts.length,0);assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('reselecting a saved answer creates no pending draft or conflict after reload',async()=>{
   const {page,context,server}=await pageFor({map:fixture({critique:1})});await select(page,'critique',1);assert.equal(await page.evaluate(()=>localStorage.getItem('cartographie-brouillon-v1:synthetic-member')),null);await page.reload();await saved(page);await page.waitForTimeout(900);assert.equal(server.puts.length,0);assert.equal(await page.getByRole('button',{name:'Garder mes réponses affichées',exact:true}).count(),0);assert.equal(server.map.answers.critique,1);assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('edits made during PUT are serialized and existing hidden resources retained',async()=>{
   const {page,context,server}=await pageFor({map:fixture({abus_physique:1})});const first=pause(),release=pause();server.beforePut=async()=>{if(server.puts.length===1){first.resolve();await release.promise}};await select(page,'abus_physique',0);await first.promise;await select(page,'abus_sexuel',1);assert.equal(server.puts.length,1);release.resolve();await saved(page);assert.equal(server.puts.length,2);assert.equal(server.maxInflight,1);assert.equal(server.puts[1].version,2);assert.equal(server.map.answers.abus_sexuel,1);assert.deepEqual(server.map.resources,{prot_amities:1});assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('409 never overwrites silently and explicit local choice keeps current stored resources',async()=>{
   const {page,context,server}=await pageFor({map:fixture({abus_physique:1})});server.map=fixture({critique:2},2);server.map.resources={prot_famille:1};await select(page,'abus_physique',0);await page.getByRole('button',{name:'Garder mes réponses affichées',exact:true}).waitFor();await page.waitForTimeout(900);assert.equal(server.puts.length,1);assert.equal(server.map.answers.critique,2);assert.equal(await page.locator('[data-factor="abus_physique"] [data-level="0"]').getAttribute('aria-pressed'),'true');await page.getByRole('button',{name:'Garder mes réponses affichées',exact:true}).click();await saved(page);assert.equal(server.map.answers.abus_physique,0);assert.deepEqual(server.map.resources,{prot_famille:1});assert.equal(server.puts.length,2);assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('loading the remote conflict version changes the view without another PUT',async()=>{
   const {page,context,server}=await pageFor({map:fixture({abus_physique:1})});server.map=fixture({critique:2},2);await select(page,'abus_physique',0);await page.getByRole('button',{name:'Charger la version enregistrée',exact:true}).click();await saved(page);assert.equal(server.puts.length,1);assert.equal(await page.locator('[data-factor="abus_physique"] [aria-pressed="true"]').count(),0);await opened(page,'climat');assert.equal(await page.locator('[data-factor="critique"] [data-level="1"]').getAttribute('aria-pressed'),'true');assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('save errors retain input and retry succeeds without losing focus while typing',async()=>{
   const {page,context,server}=await pageFor();server.putFailure=true;await select(page,'abus_physique',1);await page.getByRole('button',{name:'Réessayer l’enregistrement',exact:true}).waitFor();assert.equal(server.puts.length,1);assert.equal(await page.locator('[data-factor="abus_physique"] [data-level="1"]').getAttribute('aria-pressed'),'true');server.putFailure=false;await page.getByRole('button',{name:'Réessayer l’enregistrement',exact:true}).click();await saved(page);assert.equal(server.puts.length,2);assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('a remote deletion during editing requires a deliberate conflict choice',async()=>{
   const {page,context,server}=await pageFor({map:fixture({abus_physique:1})});server.map=null;await select(page,'abus_physique',0);await page.getByRole('button',{name:'Charger la version enregistrée',exact:true}).waitFor();assert.equal(server.puts.length,1);assert.equal(server.map,null);await page.getByRole('button',{name:'Charger la version enregistrée',exact:true}).click();await page.waitForFunction(()=>document.querySelector('[data-save]').dataset.state==='deleted');assert.equal(await page.locator('[data-level][aria-pressed="true"]').count(),0);assert.equal(server.map,null);await page.waitForTimeout(900);assert.equal(server.puts.length,1);assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('the results page has no crisis banner or saved-map deletion button',async()=>{
   const {page,context,server}=await pageFor({map:fixture({abus_physique:1,abus_sexuel:1})});assert.ok(await page.locator('.carto-card').count()>0);assert.equal(await page.locator('.carto-note-urgent,[data-delete]').count(),0);assert.equal(await page.getByRole('button',{name:'Supprimer ma cartographie',exact:true}).count(),0);assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('slow session and map never paint the anonymous draft or an empty member map',async()=>{
   const session=pause(),map=pause();let mapRequested=false;const draft={answers:{abus_physique:1},notes:{factors:{abus_physique:'ANONYMOUS DRAFT MUST NOT FLASH'},outcomes:{}}};
   const {page,context,server}=await pageFor({width:390,draft,map:fixture({critique:2}),beforeMe:()=>session.promise,beforeGet:()=>{mapRequested=true;return map.promise},waitForLoad:false});
   for(let i=0;i<2;i++){assert.equal(await page.locator('[data-cartographie-app]').getAttribute('aria-busy'),'true');assert.equal(await page.locator('.carto-theme-panel').count(),0);assert.equal(await page.locator('[data-tab="results"]').isDisabled(),true);assert.equal(await page.locator('[data-loading-status]').isVisible(),true);assert.equal(await page.getByText('ANONYMOUS DRAFT MUST NOT FLASH').count(),0);if(!i){session.resolve();for(let n=0;n<100&&!mapRequested;n++)await page.waitForTimeout(10);assert.ok(mapRequested)}}
   const artifacts=path.join(root,'work','cartographie-chargement');fs.mkdirSync(artifacts,{recursive:true});await page.screenshot({path:path.join(artifacts,'attente-390.png'),fullPage:true});
   map.resolve();await saved(page);assert.equal(await page.locator('[data-cartographie-app]').getAttribute('aria-busy'),'false');await opened(page,'climat');assert.equal(await page.locator('[data-factor="critique"] [data-level="1"]').getAttribute('aria-pressed'),'true');assert.equal(await page.locator('[data-factor="abus_physique"] [aria-pressed="true"]').count(),0);assert.equal(server.puts.length,0);assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('account drafts are revealed only with their account and require an explicit conflict choice',async()=>{
   const map=pause(),draft={answers:{abus_physique:1},notes:{factors:{abus_physique:'ACCOUNT DRAFT'},outcomes:{}}};const {page,context,server}=await pageFor({accountDraft:draft,map:fixture({critique:1}),beforeGet:()=>map.promise,waitForLoad:false});assert.equal(await page.getByText('ACCOUNT DRAFT').count(),0);assert.equal(await page.locator('.carto-theme-panel').count(),0);map.resolve();await page.getByRole('button',{name:'Garder mes réponses affichées',exact:true}).waitFor();await opened(page);assert.equal(await page.locator('[data-factor="abus_physique"] .carto-note-preview').innerText(),'ACCOUNT DRAFT');assert.equal(server.puts.length,0);await page.getByRole('button',{name:'Garder mes réponses affichées',exact:true}).click();await saved(page);assert.equal(server.map.answers.abus_physique,1);assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('offline session checking releases the anonymous draft without loading or saving an account',async()=>{
   const draft={answers:{critique:'unknown'},notes:{factors:{},outcomes:{}}};const {page,context,server}=await pageFor({meFailure:true,draft});assert.match(await page.locator('[data-save]').innerText(),/Connexion non vérifiée/);await select(page,'critique',1);assert.equal(await page.evaluate(()=>JSON.parse(localStorage.getItem('cartographie-brouillon-v1')).answers.critique),1);assert.equal(server.requests.length,0);assert.equal(server.puts.length,0);assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('typing during a retry GET keeps local edits and requires an explicit conflict choice',async()=>{
   const {page,context,server}=await pageFor({getFailure:true,map:fixture({critique:1})});const pending=pause();server.beforeGet=()=>pending.promise;server.getFailure=false;await page.getByRole('button',{name:'Réessayer le chargement',exact:true}).click();await select(page,'abus_physique',1);pending.resolve();await page.getByRole('button',{name:'Garder mes réponses affichées',exact:true}).waitFor();assert.equal(server.puts.length,0);assert.equal(await page.locator('[data-factor="abus_physique"] [data-level="1"]').getAttribute('aria-pressed'),'true');assert.equal(await page.locator('.carto-theme-panel[open]').count(),1);assert.equal(await page.locator('[data-factor="abus_physique"] [data-level="1"]').evaluate(node=>node===document.activeElement),true);assert.deepEqual(server.errors,[]);await context.close();
  });
  for(const symptoms of [false,true])await check((symptoms?'Symptoms':'Childhood')+' draft survives a failed load and transfers only after confirmation',async()=>{
   const factor=symptoms?require('../data/symptomes_interface.json').factors[0].id:'critique';
   const draft={answers:{[factor]:1},notes:{factors:{[factor]:'LOCAL DRAFT'},outcomes:{}}};
   const {page,context,server}=await pageFor({draft,getFailure:true,autoConfirm:false,symptoms});
   const key=symptoms?'symptomes-brouillon-v2':'cartographie-brouillon-v1';
   const transfer=page.getByRole('button',{name:'Reprendre mon brouillon de cet appareil'});
   assert.equal(await transfer.count(),0);
   server.getFailure=false;
   await page.getByRole('button',{name:'Réessayer le chargement',exact:true}).click();
   await transfer.waitFor();
   assert.equal(await page.locator('[data-level][aria-pressed="true"]').count(),0);
   assert.equal(await page.getByText('LOCAL DRAFT').count(),0);
   assert.equal(server.puts.length,0);
   await transfer.click();
   await page.locator('dialog[open]').getByRole('button',{name:'Annuler'}).click();
   assert.equal(server.puts.length,0);
   assert.equal(await page.getByText('LOCAL DRAFT').count(),0);
   server.putFailure=true;
   await transfer.click();
   await page.getByRole('button',{name:'Ajouter à mon compte',exact:true}).click();
   await page.getByRole('button',{name:'Réessayer l’enregistrement'}).waitFor();
   assert.deepEqual(await page.evaluate(key=>JSON.parse(localStorage.getItem(key)),key),draft);
   server.putFailure=false;
   await page.getByRole('button',{name:'Réessayer l’enregistrement'}).click();
   await saved(page);
   assert.equal(server.map.notes.factors[factor],'LOCAL DRAFT');
   assert.equal(await page.evaluate(key=>localStorage.getItem(key),key),null);
   assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('keeping the server version after an import conflict preserves the anonymous draft',async()=>{
   const draft={answers:{critique:1}};
   const {page,context,server}=await pageFor({draft});
   server.map=fixture({migration:1});
   await page.getByRole('button',{name:'Reprendre mon brouillon de cet appareil'}).click();
   await page.getByRole('button',{name:'Charger la version enregistrée',exact:true}).click();
   await saved(page);
   await select(page,'abus_physique',1);await saved(page);
   assert.deepEqual(server.map.answers,{migration:1,abus_physique:1});
   assert.deepEqual(await page.evaluate(()=>JSON.parse(localStorage.getItem('cartographie-brouillon-v1'))),draft);
   assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('a different account can use its map without importing or clearing a local anonymous draft',async()=>{
   const draft={answers:{critique:1},notes:{factors:{critique:'ANONYMOUS NOTE'},outcomes:{}}};
   const {page,context,server}=await pageFor({draft,map:fixture({migration:1})});
   await saved(page);
   assert.equal(await page.getByRole('button',{name:'Reprendre mon brouillon de cet appareil'}).count(),0);
   await select(page,'abus_physique',1);await saved(page);
   assert.deepEqual(server.map.answers,{migration:1,abus_physique:1});
   assert.deepEqual(await page.evaluate(()=>JSON.parse(localStorage.getItem('cartographie-brouillon-v1'))),draft);
   server.account={id:'other-synthetic-member'};server.map=null;
   await page.reload();
   await page.getByRole('button',{name:'Reprendre mon brouillon de cet appareil'}).waitFor();
   await select(page,'migration',0);await saved(page);
   assert.deepEqual(server.map.answers,{migration:0});
   assert.deepEqual(await page.evaluate(()=>JSON.parse(localStorage.getItem('cartographie-brouillon-v1'))),draft);
   assert.deepEqual(server.errors,[]);await context.close();
  });
  await check('failed initial GET blocks upload and exposes a working reload action',async()=>{
   const {page,context,server}=await pageFor({getFailure:true});await select(page,'abus_physique',1);await page.waitForTimeout(900);assert.equal(server.puts.length,0);server.getFailure=false;await page.getByRole('button',{name:'Réessayer le chargement',exact:true}).click();await saved(page);assert.equal(server.puts.length,1);assert.equal(server.map.answers.abus_physique,1);assert.deepEqual(server.errors,[]);await context.close();
  });
  for(const width of [1440,390,320])await check('left-aligned choices, associations ordered by experiences and sources at '+width+'px',async()=>{
   const {page,context,server}=await pageFor({width,anonymous:true});assert.equal(await page.evaluate(()=>window.scrollY),0,'the page does not scroll on load');if(width<901){await page.locator('[data-tab="results"]').click();assert.equal(await page.evaluate(()=>window.scrollY),0,'switching tab at the top does not scroll');await page.locator('[data-tab="form"]').click();assert.equal(await page.evaluate(()=>window.scrollY),0)}await select(page,'critique',1);await select(page,'abus_sexuel',1);await select(page,'abus_physique',1);const edges=await page.locator('[data-factor="abus_physique"]').evaluate(row=>['.carto-factor-label','.carto-choices','.carto-factor-links .carto-note-add'].map(selector=>Math.round(row.querySelector(selector).getBoundingClientRect().x)));assert.ok(Math.max(...edges)-Math.min(...edges)<2,'the question, its answers and the explanation button share one left edge: '+edges);assert.equal(await page.locator('.carto-filters').count(),0);assert.equal(await page.locator('.carto-domain-bar').count(),0);assert.equal(await page.locator('.carto-answer-help,.carto-home-intro,.carto-lead,.carto-reading-guide,.carto-coverage,.carto-mobile-bar').count(),0);if(width<901)await page.locator('[data-tab="results"]').click();assert.equal(await page.locator('.carto-summary-title').count(),0);assert.equal(await page.locator('[data-tab="results"]').innerText(),'Ce qui en ressort');assert.ok(await page.locator('.carto-card').count()>0);const counts=await page.locator('article.carto-card').evaluateAll(nodes=>nodes.map(node=>Number(node.dataset.associated)));assert.ok(Math.max(...counts)>1,'several experiences can be associated with one subject');const contextual=new Set(data.outcomes.filter(o=>o.contextual_only).map(o=>o.label));const titles=await page.locator('.carto-card-title').allInnerTexts();assert.ok(!titles.some(t=>contextual.has(t)),'contextual subjects are not displayed');const shown=await page.locator('article.carto-card[data-section="top"]').evaluateAll(nodes=>nodes.map(node=>node.dataset.outcome));const expected=await page.evaluate(()=>{const d=window.CartographieEnfance;return window.Cartographie.compute(d,{critique:1,abus_sexuel:1,abus_physique:1},{}).sections.top.map(r=>r.outcome.id)});assert.deepEqual(shown,expected,'the five first cards follow the shared ranking');assert.equal(await page.locator('.carto-rank-note').count(),1);assert.equal(await page.getByText('Repère de contexte').count(),0);assert.equal(await page.locator('.carto-tier-title').count(),0);assert.equal(await page.locator('details.carto-tier').count(),0);await page.locator('.carto-detail').first().click();assert.equal(await page.locator('[data-results] .carto-sources,[data-results] .carto-kind').count(),0);assert.ok(await page.locator('.carto-link-text').count()>0);assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),true);await page.evaluate(()=>window.scrollTo(0,0));await page.screenshot({path:path.resolve(root,'../cartographie-review-'+width+'.png'),fullPage:true});assert.deepEqual(server.errors,[]);await context.close();
  });
  console.log(passed+' browser scenarios passed.');
 }finally{await browser.close()}
})().catch(error=>{console.error(error);process.exitCode=1});
