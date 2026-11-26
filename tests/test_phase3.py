import asyncio
import json
from unittest.mock import AsyncMock

from src.generator import JSONLCache, ReportGenerator, SYSTEM, _morphology, _select_leads
from src.report_evaluator import evaluate_reports
from src.verifier import verify_report


def test_fair_cap_is_weighted_and_counts_unique_leads():
    classes = {
        'MI': {'probability': .9, 'top_leads': [{'lead': lead, 'score': score} for lead, score in
                                              [('I', .8), ('II', .7), ('III', .5), ('V4', .4)]]},
        'CD': {'probability': .4, 'top_leads': [{'lead': lead, 'score': score} for lead, score in
                                              [('V1', 1), ('I', .9), ('V2', .8), ('V3', .7)]]},
    }
    single, _ = _select_leads(classes, ['MI'])
    assert [item['lead'] for item in single['MI']] == ['I', 'II', 'III']
    both, owners = _select_leads(classes, ['MI', 'CD'])
    assert list(owners) == ['I', 'II', 'III', 'V1']
    assert [item['lead'] for item in both['CD']] == ['V1', 'I']


def test_borderline_st_is_soft_while_agreeing_t_is_checked(monkeypatch):
    local = {'st_j40_mv': .095, 'st_polarity': 'isoelectric', 't_wave_mv': -.17, 't_polarity': 'inverted'}
    global_lead = {**local, 'st_j40_mv': .101, 'st_polarity': 'elevated'}
    record = {'q_morph': .88, 'reliability': 'high', 'rate_reliable': False, 'leads': {'V2': global_lead},
              'qrs_duration_ms': None, 'sokolow_lyon_mv': None}
    monkeypatch.setattr('src.generator.measure_window', lambda *_: {
        'q_morph': .82, 'window_sec': [2., 5.], 'complete_beats': 3, 'leads': {'V2': local}})
    evidence = {'classifier': {'MI': {'positive': True}}, 'morphology': _morphology(
        record, {'classes': {'MI': {'window_sec': [2., 5.]}}}, ['MI'], {'V2': 'MI'})}
    measured = evidence['morphology']['lead_measurements']
    assert measured['V2']['st_reliability'] == 'low' and 'st_j40_mv' not in measured['V2']
    assert measured['V2']['t_reliability'] == 'high' and measured['V2']['t_wave_mv'] == -.17
    report = {'primary_diagnoses': ['MI'], 'abnormal_leads': ['V2'], 'morphological_findings': [
        {'lead': 'V2', 'feature': 'ST', 'polarity': 'depressed', 'value_mv': None},
        {'lead': 'V2', 'feature': 'T', 'polarity': 'upright', 'value_mv': None}],
        'rhythm_and_rate': '', 'clinical_report': 'Myocardial infarction.', 'evidence_trace': []}
    assert [v['detail'] for v in verify_report(report, evidence)] == ['V2 T: upright vs inverted']
    result = evaluate_reports([{'ecg_id': 1, 'gold_diagnoses': ['MI'], 'scp_diagnostic_codes': {}}],
                              [report], {1: record}, morphology_gates={1: measured})
    assert result['high_confidence_morphology']['claims'] == 1
    assert result['high_confidence_morphology']['correct'] == 0


def test_paired_g7_reuses_g6_and_requires_no_second_api_call(tmp_path):
    assert "If primary_diagnoses is ['NORM'] or empty, set abnormal_leads and morphological_findings to []." in SYSTEM
    raw = json.dumps({'primary_diagnoses': ['NORM'], 'abnormal_leads': [], 'morphological_findings': [],
                      'rhythm_and_rate': '', 'clinical_report': 'Normal ECG.', 'evidence_trace': []})
    client = type('Client', (), {'identity': 'test', 'complete': AsyncMock(
        return_value={'raw': raw, 'response_id': 'first'})})()
    g6 = ReportGenerator(client, JSONLCache(tmp_path / 'G6.jsonl'))
    g7 = ReportGenerator(client, JSONLCache(tmp_path / 'G7.jsonl'))
    evidence = {'classifier': {'NORM': {'positive': True}}}

    async def run():
        before = await g6.generate('G6', evidence, case_key='test:1')
        after = await g7.generate('G7', evidence, case_key='test:1', initial=before)
        assert after['verified'] and after['report'] == before['report']
        assert after['rounds'][0]['calls'][0]['response_id'] == 'first'
        assert after['rounds'][0]['calls'][0]['paired_reuse']

    asyncio.run(run())
    client.complete.assert_awaited_once()
