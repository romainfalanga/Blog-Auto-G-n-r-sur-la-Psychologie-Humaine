import test from 'node:test';
import assert from 'node:assert/strict';
import {careSetup} from './care-helper.mjs';
import {loadCareContext} from '../src/care-context.mjs';
const setup=t=>{const s=careSetup();t.after(()=>s.close());return s};
function review(s,id='review',user='a'){s.raw.prepare("INSERT INTO ambre_reviews(id,user_id,kind,status,content,idempotency_key,created_at,completed_at) VALUES(?,?,'point','ready','Bilan',?,?,?)").run(id,user,id,s.now(),s.now());}
function archive(s){s.raw.prepare('INSERT INTO chat_settings(user_id,consent) VALUES(?,1) ON CONFLICT(user_id) DO UPDATE SET consent=1').run('a');review(s);const payload={sections:{people:[{display_name:'Partagé'}],memory:[{summary:'MEMORY_SECRET'}],symptoms:[{answers:{secret:1}}],plan:[{revision:1,document_json:{goals:[],steps:[],trials:[],instructions:[{text:'PRIVATE_INSTRUCTION'}]}}],event_notes:[{text:'HIDDEN_EVENT'}],future_secret:[{text:'FUTURE_SECRET'}]}};s.raw.prepare("INSERT INTO review_snapshots(review_id,user_id,captured_at,schema_version,payload,assessment,source_stamp) VALUES('review','a',?,1,?,?,'stamp')").run(s.now(),JSON.stringify(payload),JSON.stringify({private:'ASSESSMENT_SECRET'}));}
test('account appointment finds nearest future session, excludes other accounts and reflects revisions in Ambre',async t=>{const s=setup(t);s.session('past',s.now()-100);s.session('far',s.now()+9000);s.session('next',s.now()+1000);s.session('other',s.now()+100,'b');let r=await s.call('/api/care/appointment');assert.equal(r.appointment.id,'next');assert.equal((await loadCareContext(s.env,'a',s.now())).next_session_at,s.now()+1000);assert.equal((await s.call('/api/care/sessions/next','PUT',{session_at:s.now()+2000,revision:1})).httpStatus,200);assert.equal((await s.call('/api/care/sessions/next','PUT',{session_at:s.now()+3000,revision:1})).httpStatus,409);assert.equal((await s.call('/api/care/appointment','GET',undefined,'b')).appointment.id,'other');assert.equal((await s.call('/api/care/appointment','GET',undefined,'pro')).httpStatus,403);});
test('professional conclusions require explicit scope, authorship, own shared review and are idempotent and attributed',async t=>{const s=setup(t),link=await s.share(['diagnoses','reviews']);review(s);review(s,'foreign','b');const path=`/api/care/dossiers/${link.id}/diagnoses`,data={review_id:'review',conclusion:'Conclusion personnelle du professionnel.',confirmed:true,idempotency_key:'request_1234'};assert.equal((await s.call(path,'POST',data)).httpStatus,403);assert.equal((await s.call(path,'POST',data,'other')).httpStatus,404);assert.equal((await s.call(path,'POST',{...data,review_id:'foreign'},'pro')).httpStatus,404);assert.equal((await s.call(path,'POST',{...data,confirmed:false},'pro')).code,'confirmation_required');const made=await s.call(path,'POST',data,'pro');assert.equal(made.httpStatus,201);assert.equal((await s.call(path,'POST',data,'pro')).id,made.id);assert.equal((await s.call(path,'POST',{...data,conclusion:'Autre texte'},'pro')).httpStatus,409);const owner=await s.call('/api/care/diagnoses?review_id=review');assert.equal(owner.diagnoses.length,1);assert.equal(owner.diagnoses[0].professional_name,'Professionnel pro');assert.equal((await s.call('/api/care/diagnoses','GET',undefined,'b')).diagnoses.length,0);assert.match((await loadCareContext(s.env,'a',s.now())).professional_conclusions.items[0].conclusion,/Conclusion/);assert.equal((await s.care.exportData(s.env,'a')).professional_assessments.length,1);await s.call(`/api/care/links/${link.id}`,'DELETE',{revision:link.revision});assert.equal((await s.call(path,'POST',{...data,idempotency_key:'request_new'},'pro')).httpStatus,404);assert.equal((await s.call('/api/care/diagnoses')).diagnoses.length,1,'owner retains attributed statement after link revocation');s.raw.prepare("DELETE FROM ambre_reviews WHERE id='review'").run();assert.equal((await s.call('/api/care/diagnoses')).diagnoses.length,0);});
test('shared snapshots filter current scopes, redact private plan fields and fail closed on revocation during read',async t=>{const s=setup(t);archive(s);const link=await s.share(['reviews','people','plan']),path=`/api/care/dossiers/${link.id}/reviews/review/snapshot`;const r=await s.call(path,'GET',undefined,'pro');assert.equal(r.httpStatus,200);assert.equal(r.assessment,null);assert.deepEqual(r.sections.map(x=>x.id).sort(),['people','plan']);assert.equal(r.scope_limited,true);assert.equal((await s.call(path+'?section=memory','GET',undefined,'pro')).httpStatus,404);const plan=await s.call(path+'?section=plan','GET',undefined,'pro');assert.doesNotMatch(JSON.stringify(plan),/PRIVATE_INSTRUCTION|MEMORY_SECRET|ASSESSMENT_SECRET|HIDDEN_EVENT|FUTURE_SECRET/);assert.equal((await s.call(path,'GET',undefined,'other')).httpStatus,404);let changed=false;s.setHook(({sql,phase})=>{if(!changed&&phase==='after'&&sql==='SELECT * FROM review_snapshots WHERE review_id=? AND user_id=?'){changed=true;s.raw.prepare("UPDATE care_links SET status='revoked',revision=revision+1 WHERE id=?").run(link.id);}});assert.equal((await s.call(path+'?section=people','GET',undefined,'pro')).httpStatus,404);});
test('memory is shared only when explicitly chosen, and is labelled as AI interpretation',async t=>{const s=setup(t);s.raw.prepare("INSERT INTO chat_memory(user_id,summary,updated_at) VALUES('a',?,?)").run(JSON.stringify({summary:'Mémoire interprétée'}),s.now());const no=await s.share(['reviews']),yes=await s.share(['memory']);assert.equal((await s.call(`/api/care/dossiers/${no.id}/memory`,'GET',undefined,'pro')).httpStatus,404);const r=await s.call(`/api/care/dossiers/${yes.id}/memory`,'GET',undefined,'pro');assert.match(r.data.provenance,/Ambre/);assert.equal(r.data.summary.summary,'Mémoire interprétée');});
for(const mutation of ['remove_snapshot','withdraw_consent','invalidate_review'])test('shared archive fails closed when '+mutation+' happens after reading its contents',async t=>{
 const s=setup(t);archive(s);const link=await s.share(['reviews','people']);let changed=false;
 s.setHook(({sql,phase})=>{if(!changed&&phase==='after'&&sql==='SELECT * FROM review_snapshots WHERE review_id=? AND user_id=?'){changed=true;if(mutation==='remove_snapshot')s.raw.prepare("DELETE FROM review_snapshots WHERE review_id='review'").run();if(mutation==='withdraw_consent')s.raw.prepare("UPDATE chat_settings SET consent=0 WHERE user_id='a'").run();if(mutation==='invalidate_review')s.raw.prepare("UPDATE ambre_reviews SET status='failed',content='' WHERE id='review'").run();}});
 const result=await s.call(`/api/care/dossiers/${link.id}/reviews/review/snapshot?section=people`,'GET',undefined,'pro');assert.equal(changed,true);assert.equal(result.httpStatus,404);assert.doesNotMatch(JSON.stringify(result),/Partagé/);
});
test('professional conclusions need both scopes, including idempotent replays and atomic insert',async t=>{
 const s=setup(t);review(s);const data={review_id:'review',conclusion:'Une conclusion attribuée.',confirmed:true,idempotency_key:'scope_test_1234'};
 for(const scopes of [['diagnoses'],['reviews']]){const link=await s.share(scopes);assert.equal((await s.call(`/api/care/dossiers/${link.id}/diagnoses`,'POST',data,'pro')).httpStatus,404);}
 const link=await s.share(['diagnoses','reviews']),path=`/api/care/dossiers/${link.id}/diagnoses`;assert.equal((await s.call(path,'POST',data,'pro')).httpStatus,201);
 s.raw.prepare("UPDATE care_links SET scopes='[\"diagnoses\"]',revision=revision+1 WHERE id=?").run(link.id);assert.equal((await s.call(path,'POST',data,'pro')).httpStatus,404);
 s.raw.prepare("UPDATE care_links SET scopes='[\"diagnoses\",\"reviews\"]',revision=revision+1 WHERE id=?").run(link.id);let changed=false;s.setHook(({sql,phase})=>{if(!changed&&phase==='before'&&sql.startsWith('INSERT INTO professional_assessments')){changed=true;s.raw.prepare("UPDATE care_links SET scopes='[\"diagnoses\"]',revision=revision+1 WHERE id=?").run(link.id);}});
 assert.equal((await s.call(path,'POST',{...data,idempotency_key:'scope_race_1234'},'pro')).httpStatus,404);assert.equal(changed,true);assert.equal(s.raw.prepare('SELECT count(*) AS n FROM professional_assessments').get().n,1);
});
test('Ambre receives dated hypotheses separately from professional statements and drops them after consent withdrawal',async t=>{const s=setup(t);review(s);s.raw.prepare("INSERT INTO chat_settings(user_id,consent) VALUES('a',1) ON CONFLICT(user_id) DO UPDATE SET consent=1").run();const assessment={rules_version:'test',outcomes:[{outcome_id:'example',label:'Hypothèse datée',hypothesis_state:'criterion_signals'}]};s.raw.prepare("INSERT INTO review_snapshots(review_id,user_id,captured_at,schema_version,payload,assessment,source_stamp) VALUES('review','a',?,1,'{}',?,'fixture')").run(s.now()-86400,JSON.stringify(assessment));const context=await loadCareContext(s.env,'a',s.now());assert.equal(context.last_archived_assessment.captured_at,s.now()-86400);assert.equal(context.last_archived_assessment.hypotheses[0].label,'Hypothèse datée');assert.match(context.last_archived_assessment.provenance,/pas un diagnostic confirmé/);s.raw.prepare("UPDATE chat_settings SET consent=0 WHERE user_id='a'").run();assert.equal((await loadCareContext(s.env,'a',s.now())).last_archived_assessment,undefined);});

test('a shared dossier header loads only the scheduling context; clinical details use the selected sections',async t=>{
 const s=setup(t);
 archive(s);
 s.session('next',s.now()+3600);
 const all=await s.share(['reviews','diagnoses']);
 const written=await s.call(`/api/care/dossiers/${all.id}/diagnoses`,'POST',{review_id:'review',conclusion:'Conclusion fictive privée',idempotency_key:'fixture_clinical',confirmed:true},'pro');
 assert.equal(written.httpStatus,201);
 const limited=await s.share(['people'],'a','other');
 const details=await s.call(`/api/care/dossiers/${all.id}/diagnoses`,'GET',undefined,'pro');
 assert.equal(details.data[0].conclusion,'Conclusion fictive privée');
 for(const [link,viewer] of [[all,'pro'],[limited,'other']]){
  const sqlRead=[];
  s.setHook(({phase,sql})=>{if(phase==='before')sqlRead.push(sql)});
  const overview=await s.call(`/api/care/dossiers/${link.id}`,'GET',undefined,viewer);
  s.setHook(null);
  assert.equal(overview.httpStatus,200);
  assert.deepEqual(overview.care,{has_psychologist:null,frequency_days:null,last_session_at:null,next_session_at:s.now()+3600});
  assert.ok(sqlRead.every(sql=>!sql.includes('professional_assessments')&&!sql.includes('review_snapshots')));
 }
 assert.equal((await s.call(`/api/care/dossiers/${limited.id}/diagnoses`,'GET',undefined,'other')).httpStatus,404);
 assert.equal((await s.call('/api/care')).care.professional_conclusions.items[0].conclusion,'Conclusion fictive privée');
});

test('archived and current feedback prevent resurfacing a hypothesis the member dismissed',async t=>{
 const s=setup(t);
 review(s);
 s.readyGeneration();
 s.raw.prepare("INSERT INTO chat_settings(user_id,consent) VALUES('a',1) ON CONFLICT(user_id) DO UPDATE SET consent=1").run();
 const outcomes=['new_no','old_no','current_no','kept'].map(outcome_id=>({outcome_id,label:outcome_id,hypothesis_state:'criterion_signals',...(outcome_id==='new_no'?{member_feedback:'non'}:{})}));
 const payload={sections:{symptoms:[{feedback:{old_no:'non'}}]}};
 s.raw.prepare("INSERT INTO review_snapshots(review_id,user_id,captured_at,schema_version,payload,assessment,source_stamp) VALUES('review','a',?,1,?,?,'fixture')").run(s.now(),JSON.stringify(payload),JSON.stringify({outcomes}));
 s.raw.prepare("UPDATE symptom_maps SET feedback=? WHERE user_id='a'").run(JSON.stringify({current_no:'non',kept:'oui'}));
 const care=await loadCareContext(s.env,'a',s.now());
 assert.deepEqual(care.last_archived_assessment.hypotheses.map(o=>o.id),['kept']);
});

test('a pre-session brief projects declared account fields before the model call',async t=>{
 const s=setup(t);
 s.readyGeneration();
 const link=await s.share(['portrait']);
 s.session('next',s.now()+3600);
 s.raw.prepare("UPDATE profiles SET self_data=json_set(self_data,'$.first_name','Maëlle','$.last_name','NomCivilFictif','$.birth_date','1990-03-05','$.self_description','Je prépare un atelier.','$.future_private','InconnuFictif') WHERE user_id='a'").run();
 const portrait={schema_version:2,summary:'Une synthèse fictive.',citations:[{source_id:'memory:a',quote:'CitationPriveeFictive'}]};
 s.raw.prepare("INSERT INTO user_portraits(user_id,portrait,analyzed_version) SELECT user_id,?,version FROM profiles WHERE user_id='a'").run(JSON.stringify(portrait));
 const dossier=await s.call(`/api/care/dossiers/${link.id}/portrait`,'GET',undefined,'pro');
 assert.equal(dossier.httpStatus,200);
 assert.equal(dossier.data.synthesis.summary,portrait.summary);
 assert.equal(dossier.data.declared.last_name,'NomCivilFictif');
 assert.doesNotMatch(JSON.stringify(dossier),/CitationPriveeFictive|InconnuFictif/);
 const result=await s.call('/api/care/briefs','POST',{link_id:link.id,session_id:'next'});
 assert.equal(result.httpStatus,202);
 assert.equal(s.calls.length,1);
 assert.doesNotMatch(s.calls[0].user,/CitationPriveeFictive/);
 const source=JSON.parse(s.calls[0].user).sources.find(x=>x.id==='portrait');
 assert.ok(source);
 const declared=JSON.parse(source.text);
 assert.equal(declared.age,36);
 assert.equal(declared.self_description,'Je prépare un atelier.');
 assert.equal(declared.first_name,'Maëlle');
 assert.doesNotMatch(source.text,/last_name|birth_date|NomCivilFictif|1990-03-05|InconnuFictif/);
});
