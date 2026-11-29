import test from 'node:test';
import assert from 'node:assert/strict';
import { careSetup } from './care-helper.mjs';
import { readReviewSnapshot, snapshotPage } from '../src/review-snapshot.mjs';

function archivedReview(t) {
  const s = careSetup();
  t.after(() => s.close());
  const sections = {
    symptoms: [{answers: {factor_a: 1}, notes: {factors: {factor_a: 'Note de test'}}}],
    personal_memory: [{text: 'Précision privée de test', proposal: 'Brouillon de test'}],
    conversation: [
      {id: 'a', content: 'Message de test', response: {content: 'Réponse de test', cartography_notes: ['Annexe de test']}},
      {id: 'b', content: 'Ancien message', response: 'Ancienne réponse'},
      {id: 'c', content: 'Autre message', response: JSON.stringify({content: 'Réponse enregistrée', cartography_notes: ['Annexe de test']})}
    ],
    memory: [
      {summary: {goals: ['Objectif de test']}, through_turn: 'Lien privé de test'},
      {summary: JSON.stringify({summary: 'Résumé historique', source: 'Lien privé de test'})}
    ],
    portrait: [{portrait: {
      summary: 'Synthèse de test', axes: [{label: 'Ressource', why: 'Observation de test', evidence: ['Source de test']}],
      citations: [{quote: 'Extrait personnel de test'}],
      psychological_map: [{observation: 'Observation', interactions: [{explanation: 'Lien', evidence: ['Source de test']}]}]
    }}]
  };
  const assessment = {
    diagnostic_status: 'not_diagnostic', counts: {current: 1}, rules_version: 'fixture',
    outcomes: [{
      outcome_id: 'sujet', label: 'Piste de test', hypothesis_state: 'criterion_signals',
      evidence: {current_window: [{answer: 1, note_excerpt: 'Note de test', factor_id: 'factor_a'}]},
      product_gates: {current_window: true, required_factor_ids: ['factor_a']},
      member_feedback: 'non', member_feedback_ref: 'sections.symptoms[0].feedback.sujet',
      dimensions: {duration: 'unknown', nested_field: {more: 'Donnée réservée'}},
      future_field: {note: 'Donnée réservée'}
    }]
  };
  s.raw.prepare("INSERT INTO ambre_reviews(id,user_id,kind,status,content,idempotency_key,created_at,completed_at) VALUES('rev','a','point','ready','Bilan de test','rev',?,?)").run(s.now(), s.now());
  s.raw.prepare("INSERT INTO chat_settings(user_id,consent) VALUES('a',1)").run();
  s.raw.prepare("INSERT INTO review_snapshots(review_id,user_id,captured_at,schema_version,payload,assessment,source_stamp) VALUES('rev','a',?,1,?,?,'fixture')").run(s.now(), JSON.stringify({sections}), JSON.stringify(assessment));
  return s;
}

test('the assessment summary and its source details follow the current independent sharing choices', async t => {
  const s = archivedReview(t);
  const link = await s.share(['reviews', 'diagnoses', 'symptoms']);
  const path = '/api/care/dossiers/' + link.id + '/reviews/rev/snapshot';
  const full = await s.call(path, 'GET', undefined, 'pro');
  assert.equal(full.httpStatus, 200);
  assert.equal(full.assessment.outcomes[0].evidence.current_window[0].note_excerpt, 'Note de test');
  assert.equal(full.assessment.outcomes[0].member_feedback, 'non');

  const edit = await s.call('/api/care/links/' + link.id, 'PUT', {revision: link.revision, accepted: true, scopes: ['reviews', 'diagnoses', 'conversation']});
  assert.equal(edit.httpStatus, 200);
  for (const suffix of ['', '?section=conversation&limit=1']) {
    const summary = await s.call(path + suffix, 'GET', undefined, 'pro');
    assert.equal(summary.httpStatus, 200);
    assert.equal(summary.assessment.outcomes[0].label, 'Piste de test');
    assert.equal(summary.assessment.outcomes[0].dimensions.duration, 'unknown');
    assert.equal(summary.assessment.diagnostic_status, 'not_diagnostic');
    assert.doesNotMatch(JSON.stringify(summary), /Note de test|factor_a|member_feedback|product_gates|Donnée réservée/);
  }
  assert.equal((await s.call(path + '?section=symptoms', 'GET', undefined, 'pro')).httpStatus, 404);

  const symptomsOnly = await s.share(['reviews', 'symptoms']);
  const symptomPage = await s.call('/api/care/dossiers/' + symptomsOnly.id + '/reviews/rev/snapshot?section=symptoms', 'GET', undefined, 'pro');
  assert.equal(symptomPage.assessment, null);
  assert.equal(symptomPage.items[0].answers[0].note, 'Note de test');
});

test('shared memory, portrait and conversation project their own published content, including older replies', async t => {
  const s = archivedReview(t);
  const link = await s.share(['reviews', 'memory', 'conversation', 'portrait']);
  const path = '/api/care/dossiers/' + link.id + '/reviews/rev/snapshot';
  const get = section => s.call(path + '?section=' + section, 'GET', undefined, 'pro');
  const overview = await s.call(path, 'GET', undefined, 'pro');
  assert.equal(overview.httpStatus, 200);
  assert.deepEqual(overview.sections.map(section => section.id).sort(), ['conversation', 'memory', 'portrait']);
  const conversation = await get('conversation'), memory = await get('memory'), portrait = await get('portrait');
  assert.deepEqual(conversation.items.map(item => item.response), [{content: 'Réponse de test'}, 'Ancienne réponse', {content: 'Réponse enregistrée'}]);
  assert.deepEqual(memory.items[0].summary.goals, ['Objectif de test']);
  assert.deepEqual(memory.items[1].summary, {summary: 'Résumé historique'});
  assert.equal(portrait.items[0].portrait.summary, 'Synthèse de test');
  assert.equal(portrait.items[0].portrait.psychological_map[0].interactions[0].explanation, 'Lien');
  assert.doesNotMatch(JSON.stringify([conversation, memory, portrait]), /Annexe de test|Lien privé de test|Source de test|Extrait personnel de test/);
  assert.equal((await get('personal_memory')).httpStatus, 404);

  const owner = await readReviewSnapshot(s.env, 'a', 'rev');
  assert.equal(snapshotPage(owner, {section: 'personal_memory'}).items[0].text, 'Précision privée de test');
  assert.equal(snapshotPage(owner, {section: 'portrait'}).items[0].portrait.citations[0].quote, 'Extrait personnel de test');
});
