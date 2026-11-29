import test from 'node:test';
import assert from 'node:assert/strict';
import worker from '../src/worker.mjs';
import { accountExportBlob } from '../src/ui.mjs';
import { setup } from './v4-R-helper.mjs';

async function fixture(t) {
  const s = setup();
  t.after(() => s.raw.close());
  const cookies = {};
  for (const [token, owner] of [['first', 'a'], ['replacement', 'a'], ['foreign', 'b']]) {
    const hash = Buffer.from(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(token))).toString('hex');
    s.raw.prepare('INSERT INTO sessions(token_hash,user_id,expires_at) VALUES(?,?,?)').run(hash, owner, 4000000000);
    cookies[token] = '__Host-dte_session=' + token;
  }
  s.raw.prepare("INSERT INTO chat_settings(user_id,consent) VALUES('a',1)").run();
  async function get(path, session='first') {
    const res = await worker.fetch(new Request('https://example.test' + path, {headers:{Cookie:cookies[session]}}), s.env);
    const data = await res.json();
    if (!res.ok) throw Object.assign(new Error(data.error), {status:res.status, code:data.code});
    return data;
  }
  const review = s.raw.prepare("INSERT INTO ambre_reviews(id,user_id,kind,status,content,idempotency_key,created_at,completed_at) VALUES(?,'a','point',?,'Bilan de test',?,?,?)");
  const snapshot = s.raw.prepare("INSERT INTO review_snapshots(review_id,user_id,captured_at,schema_version,payload,assessment,source_stamp) VALUES(?,'a',?,1,?,'{\"source\":\"évaluation fictive\"}','fixture')");
  function add(id, payload, status='ready') {
    review.run(id, status, id, s.now(), s.now());
    snapshot.run(id, s.now(), JSON.stringify(payload));
  }
  return {...s, get, add};
}

test('the export button keeps the ordinary JSON and assembles every archive of a large account with its other data', async t => {
  const s = await fixture(t), calls = [];
  const get = path => {calls.push(path); return s.get(path)};
  s.add('r00', {sections:{profile:[{self_data:{first_name:'Camille'}}]}}, 'running');
  const small = JSON.parse(await (await accountExportBlob(get, 'a')).text());
  assert.deepEqual(small, await s.get('/api/export'));
  assert.deepEqual(calls, ['/api/export']);
  const payload = {sections:{people_notes:Array.from({length:600}, (_,i) => ({id:String(i),text:'Note fictive. '.repeat(50)}))}};
  for(let i=1;i<=40;i++) s.add('r'+String(i).padStart(2,'0'), payload);
  calls.length = 0;
  const result = JSON.parse(await (await accountExportBlob(get, 'a')).text());
  assert.deepEqual(result.user, small.user);
  assert.equal(result.review_snapshots.length, 41);
  assert.equal(result.review_snapshots[0].review_status,'running');
  assert.equal(result.review_snapshots[0].assessment,null);
  assert.deepEqual(result.review_snapshots[0].payload, small.review_snapshots[0].payload);
  for (const item of result.review_snapshots.slice(1)) {
    assert.deepEqual(item.payload,payload);
    assert.equal(item.assessment.source,'évaluation fictive');
  }
  assert.deepEqual(result.self_profile,small.self_profile);
  assert.equal(calls.filter(path=>path.includes('part=archive')).length,41);
  assert.ok(calls.at(-1).includes('part=account'));
});

test('the browser abandons an incomplete download when the connection or immutable archive set changes', async t => {
  const s = await fixture(t);
  s.add('rev', {sections:{people:[]}});
  const overflow = Object.assign(new Error('Taille'), {status:413, code:'snapshot_too_large'});
  await assert.rejects(s.get('/api/export?part=archive&review_id=rev','foreign'), {status:404});
  for (const session of ['foreign','replacement']) {
    const read = path => {
      if(path === '/api/export') throw overflow;
      return s.get(path, path.includes('part=archive') ? session : 'first');
    };
    await assert.rejects(accountExportBlob(read,'a'));
  }
  const read = path => {
    if(path === '/api/export') throw overflow;
    if(path.includes('part=account')) s.raw.prepare("UPDATE chat_settings SET consent=0,revision=revision+1 WHERE user_id='a'").run();
    return s.get(path);
  };
  await assert.rejects(accountExportBlob(read,'a'), {code:'export_sources_changed'});
  await assert.rejects(s.get('/api/export?part=archive&review_id=rev'), {status:404});
  await assert.rejects(accountExportBlob(async path => {
    if(path === '/api/export') throw overflow;
    if(path.includes('part=manifest')) return {owner_id:'a',session_tag:'fixture',stamp:'fixture',review_ids:['rev']};
    throw new Error('Transfert interrompu');
  },'a'), /Transfert interrompu/);
});
