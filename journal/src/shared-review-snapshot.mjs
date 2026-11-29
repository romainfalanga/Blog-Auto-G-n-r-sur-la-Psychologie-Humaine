import { snapshotPage } from './review-snapshot.mjs';
import { serializeSharedPlan } from './change-plan.mjs';
import { PERSON_P2_FIELDS, EVENT_P2_FIELDS, SELF_P2_FIELDS } from './context-fields.mjs';

// A personal memory note is distinct from the synthesis of Ambre that the member can share.
const SCOPES = {
  profile: 'portrait', portrait: 'portrait', childhood: 'cartography', symptoms: 'symptoms',
  people: 'people', people_notes: 'people', observations: 'people', events: 'life_events',
  event_notes: 'life_events', event_people: 'life_events', conversation: 'conversation',
  previous_reviews: 'reviews', plan: 'plan', memory: 'memory', professional_assessments: 'diagnoses'
};

// Archive versions may carry source excerpts or extra internal fields alongside display data.
// Only the named scalar fields and nested structures are projected to the professional.
const scalarMap = Symbol('declared answers by identifier');
const fields = (...names) => Object.fromEntries(names.map(name => [name, true]));
function project(value, shape) {
  if (value == null) return value;
  if (shape === true) return typeof value === 'object' ? undefined : value;
  if (Array.isArray(shape)) {
    if (!Array.isArray(value)) return undefined;
    return value.map(item => project(item, shape[0])).filter(item => item !== undefined);
  }
  if (typeof value !== 'object' || Array.isArray(value)) return undefined;
  if (shape === scalarMap) {
    return Object.fromEntries(Object.entries(value).filter(([, item]) => item != null && typeof item !== 'object'));
  }
  const result = {};
  for (const [key, childShape] of Object.entries(shape)) {
    if (!Object.hasOwn(value, key)) continue;
    const projected = project(value[key], childShape);
    if (projected !== undefined) result[key] = projected;
  }
  return result;
}

const PORTRAIT = {
  ...fields('schema_version', 'analysis_version', 'summary'),
  axes: [fields('label', 'why', 'claim_type', 'confidence')], strengths: [fields('text')],
  uncertainties: [true], current_state: fields('summary'), evolution: fields('summary'),
  reading_preferences: {preferred: [fields('label')], avoid: [fields('label')]},
  psychological_map: [{
    ...fields('pattern_id', 'status', 'observation', 'possible_function', 'next_question'),
    alternatives: [true],
    influence: {...fields('level', 'rationale'), contexts: [true]},
    interactions: [fields('pattern_id', 'kind', 'explanation')]
  }]
};
// Some early captures keep serialized JSON in a field that later archives decoded.
function decodeStoredObject(value) {
  if (typeof value === 'string') {
    try {
      const decoded = JSON.parse(value);
      if (decoded && typeof decoded === 'object') return decoded;
    } catch { /* Plain-text historical values retain their original wording. */ }
  }
  return value;
}
export function sharedPortraitSynthesis(portrait) {
  return project(decodeStoredObject(portrait), PORTRAIT) ?? null;
}

const DIAGNOSIS = {
  ...fields('outcome_id', 'label', 'kind', 'coverage_status', 'hypothesis_state'),
  dimensions: fields('manifestations', 'duration', 'contemporaneity', 'impairment', 'onset', 'exclusions', 'differential'),
  rule_refs: [true]
};
const EVIDENCE = fields('factor_id', 'label', 'answer', 'note', 'note_ref', 'note_excerpt', 'note_excerpted', 'source_ref', 'provenance', 'strength', 'overlap_group');
const GATES = {...fields('type', 'current_window', 'historical'), required_factor_ids: [true]};
const DIAGNOSIS_WITH_SYMPTOMS = {
  ...DIAGNOSIS, ...fields('member_feedback', 'member_feedback_ref'),
  evidence: {current_window: [EVIDENCE], historical: [EVIDENCE], denied: [EVIDENCE], unknown: [EVIDENCE]},
  missing_fact_ids: [true], context_gates: GATES, product_gates: GATES
};
function sharedAssessment(assessment, allowed) {
  if (!allowed.has('diagnoses')) return null;
  return project(assessment, {
    ...fields('schema_version', 'rules_version', 'snapshot_id', 'review_id', 'captured_at', 'dataset_version', 'dataset_sha256', 'period', 'method', 'diagnostic_status'),
    counts: fields('outcomes', 'associations', 'current', 'historical'),
    outcomes: [allowed.has('symptoms') ? DIAGNOSIS_WITH_SYMPTOMS : DIAGNOSIS]
  }) ?? null;
}

const MAP_ROW = {
  ...fields('updated_at', 'locked_at', 'version'), answers: scalarMap, feedback: scalarMap,
  notes: {factors: scalarMap, outcomes: scalarMap}
};
const SECTION_FIELDS = {
  profile: {self_data: fields('first_name', 'last_name', 'birth_date', 'gender', 'gender_description', 'occupation', 'self_description', 'self_perception', 'recurring_patterns', 'emotions', 'current_context', ...SELF_P2_FIELDS)},
  symptoms: MAP_ROW,
  childhood: {...MAP_ROW, resources: scalarMap, ambre_notes: [fields('id', 'target', 'target_id', 'text', 'created_at')]},
  people: fields('id', 'display_name', 'role', 'custom_role', 'relationship_text', 'period_start', 'period_end', 'meeting_date_precision', 'meeting_date_start', 'meeting_date_end', 'meeting_age_text', 'created_at', 'updated_at', ...PERSON_P2_FIELDS),
  events: fields('id', 'title', 'kind', 'description', 'meaning_now', 'date_precision', 'date_start', 'date_end', 'age_text', 'current_importance', 'significance', 'created_at', 'updated_at', ...EVENT_P2_FIELDS),
  event_people: fields('event_id', 'person_id'),
  people_notes: fields('id', 'person_id', 'text', 'created_at', 'updated_at'),
  event_notes: fields('id', 'event_id', 'text', 'created_at', 'updated_at'),
  observations: fields('id', 'person_id', 'axis', 'quote', 'origin', 'created_at'),
  previous_reviews: fields('id', 'kind', 'content', 'created_at', 'completed_at'),
  professional_assessments: fields('id', 'review_id', 'professional_name', 'conclusion', 'created_at')
};
const MEMORY_SUMMARY = {
  ...fields('safety_seen', 'summary'),
  ...Object.fromEntries(['goals', 'facts', 'hypotheses', 'tried', 'alliance', 'safety', 'closed', 'session', 'safety_history', 'key_facts', 'style', 'reported_beliefs'].map(key => [key, [true]]))
};

export function sharedDeclaredProfile(profile) {
  return project(decodeStoredObject(profile), SECTION_FIELDS.profile.self_data) ?? {};
}

export function sharedAmbreMemory(summary) {
  const decoded = decodeStoredObject(summary);
  return typeof decoded === 'string' ? decoded : project(decoded, MEMORY_SUMMARY) ?? {};
}

// Old snapshots may contain a JSON-encoded reply instead of its decoded envelope.
function sharedReply(response) {
  const decoded = decodeStoredObject(response);
  return typeof decoded === 'string' ? decoded : project(decoded, fields('content'));
}

function sharedRows(key, rows) {
  if (key === 'plan') return rows.map(row => serializeSharedPlan({
    document: {goals: [], steps: [], trials: [], ...row.document_json},
    revision: row.revision, updated_at: row.updated_at
  }));
  if (key === 'profile') return rows.map(row => ({self_data: sharedDeclaredProfile(row.self_data)}));
  if (key === 'portrait') return rows.map(row => ({
    ...project(row, fields('updated_at', 'analyzed_version')), portrait: sharedPortraitSynthesis(row.portrait)
  }));
  if (key === 'conversation') return rows.map(row => ({
    ...project(row, fields('id', 'created_at', 'content')),
    response: sharedReply(row.response)
  }));
  if (key === 'memory') return rows.map(row => ({
    ...project(row, fields('updated_at')), summary: sharedAmbreMemory(row.summary)
  }));
  return project(rows, [SECTION_FIELDS[key]]);
}

export function sharedSnapshotPage(row, scopes, options = {}) {
  const allowed = new Set(scopes), sections = {};
  for (const [key, rows] of Object.entries(row.payload.sections || {})) {
    if (!Object.hasOwn(SCOPES, key) || !allowed.has(SCOPES[key])) continue;
    if (key === 'event_people' && !allowed.has('people')) continue;
    sections[key] = sharedRows(key, rows);
  }
  const result = snapshotPage({
    ...row,
    payload: {...row.payload, sections},
    assessment: sharedAssessment(row.assessment, allowed)
  }, options);
  return {...result, complete: false, scope_limited: true, sharing_scopes: [...allowed], archive_complete: true};
}
