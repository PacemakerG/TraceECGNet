"""Phase 2 scientific and end-to-end artifact checks."""

from collections import Counter
from importlib import import_module
import json

import numpy as np
import pytest

from src.dataset import CACHE_DIR, LEAD_NAMES, ROOT, read_500hz, read_metadata, split_mask
from src.generator import JSONLCache, build_evidence, conditional_guidelines, parse_report
from src.morph_probe import measure_waveform, measure_window, physical_window
from src.report_evaluator import evaluate_reports, extract_diagnoses
from src.report_text import lead_names, polarities
from src.verifier import verify_report

dry_run = import_module('scripts.06_dry_run_phase2')


@pytest.fixture
def clean_ecg():
    seconds = np.arange(5000) / 500
    phase = (seconds - .50 + .40) % .80 - .40

    def wave(center, width):
        return np.exp(-((phase - center) / width) ** 2)

    qrs = wave(0, .014) - .23 * wave(.034, .011) - .16 * wave(-.027, .009)
    st = (np.tanh((phase - .055) / .01) - np.tanh((phase - .16) / .013)) / 2
    ecg = np.tile(qrs + .18 * st + .20 * wave(.225, .049), (12, 1))
    ecg[6] = .15 * qrs - .62 * wave(.031, .018) - .08 * st - .29 * wave(.21, .05)
    ecg[10] = 1.7 * qrs + .15 * wave(.225, .05)
    return ecg


@pytest.fixture
def report():
    return {'primary_diagnoses': ['MI'], 'abnormal_leads': ['V2'],
            'morphological_findings': [{'lead': 'V2', 'feature': 'ST', 'polarity': 'elevated', 'value_mv': .18}],
            'rhythm_and_rate': '', 'clinical_report': 'Myocardial infarction pattern. ST elevation in V2.',
            'evidence_trace': ['classifier', 'morphology']}


@pytest.fixture
def evidence():
    return {'classifier': {'NORM': {'positive': False}, 'MI': {'positive': True}},
            'morphology': {'allowed_leads': ['V2'], 'q_morph': .91,
                           'lead_measurements': {'V2': {'q_morph': .91, 'st_polarity': 'elevated',
                                                        'st_j40_mv': .18, 't_polarity': 'inverted',
                                                        't_wave_mv': -.20}}}}


def issues(report, evidence, **kwargs):
    return {item['type'] for item in verify_report(report, evidence, **kwargs)}


def test_probe_measures_physical_units_and_reuses_full_ecg(clean_ecg):
    measured = measure_waveform(clean_ecg, retain_beats=True)
    assert list(measured['leads']) == list(LEAD_NAMES)
    assert measured['heart_rate_bpm'] == pytest.approx(75)
    assert measured['rr_cv'] == pytest.approx(0)
    assert measured['qrs_duration_ms'] == pytest.approx(105, abs=15)
    assert measured['sokolow_lyon_mv'] == pytest.approx(2.3, abs=.18)
    assert measured['leads']['I']['st_j40_mv'] == pytest.approx(.18, abs=.02)
    assert measured['leads']['I']['st_polarity'] == 'elevated'
    assert measured['leads']['I']['t_polarity'] == 'upright'
    assert measured['leads']['V1']['st_polarity'] == 'depressed'
    assert measured['leads']['V1']['t_polarity'] == 'inverted'
    local = measure_window(measured, (5, 5.5))
    assert local == measure_waveform(clean_ecg, (5, 5.5))
    assert local['window_sec'] == [4, 6.5]
    assert local['complete_beats'] >= 2 and local['reliability'] == 'high'
    assert local['heart_rate_bpm'] == measured['heart_rate_bpm']
    assert physical_window((.1, .4)) == (0, 2.5)
    assert physical_window((9.7, 9.9)) == (7.5, 10)
    with pytest.raises(ValueError):
        measure_waveform(clean_ecg, (3, 2))


def test_probe_grade_for_absent_beats(clean_ecg):
    blank = measure_waveform(np.zeros_like(clean_ecg))
    assert blank['reliability'] == 'low'
    assert blank['heart_rate_bpm'] is None and blank['rr_cv'] is None
    assert not blank['rate_reliable']
    assert blank['leads']['V3']['st_j40_mv'] is None
    noisy = measure_waveform(np.random.default_rng(0).normal(size=clean_ecg.shape))
    assert noisy['q_morph'] < .70 and not noisy['rate_reliable']


def test_polarity_bin_boundaries(clean_ecg):
    measured = measure_waveform(clean_ecg, retain_beats=True)
    for beat in measured['beats']:
        beat['st_j40_mv'][:3] = [.10, -.05, .099]
        beat['t_high_mv'][:3] = [.10, 0, .099]
        beat['t_low_mv'][:3] = [0, -.10, -.099]
    result = measure_window(measured)
    assert [result['leads'][lead]['st_polarity'] for lead in LEAD_NAMES[:3]] == [
        'elevated', 'depressed', 'isoelectric']
    assert [result['leads'][lead]['t_polarity'] for lead in LEAD_NAMES[:3]] == [
        'upright', 'inverted', 'flat_or_biphasic']


def test_real_500hz_cache_matches_wfdb():
    archive = json.loads((CACHE_DIR / 'morph_500hz_fold9.json').read_text())
    meta = read_metadata(columns=('ecg_id', 'strat_fold', 'benchmark_eligible', 'filename_hr'))
    rows = meta.loc[split_mask(meta, 'val')]
    assert archive['units'] == 'mV' and archive['sample_rate_hz'] == 500 and archive['query_fold'] == 9
    assert len(archive['records']) == len(rows) == 2155
    assert {record['ecg_id'] for record in archive['records']} == set(rows['ecg_id'])
    record = archive['records'][0]
    wave = read_500hz(rows.loc[rows.ecg_id == record['ecg_id']].iloc[0])
    actual = measure_waveform(wave, retain_beats=True)
    assert {k: v for k, v in record.items() if k != 'ecg_id'} == actual


def test_guide_hyp_and_conditional_card_scope():
    config = json.loads((ROOT / 'configs' / 'guidelines_5class.json').read_text())
    hyp = config['cards']['HYP']
    assert hyp['name'] == 'Hypertrophy'
    assert {'LVH', 'RVH', 'Sokolow–Lyon'} <= set(hyp['interpretation'].replace('.', '').split())
    assert 'hypertension' not in json.dumps(hyp).lower()
    assert set(conditional_guidelines(['NORM'])['cards']) == {'NORM'}
    assert set(conditional_guidelines(['NORM', 'HYP', 'MI'])['cards']) == {'HYP', 'MI'}
    assert len(conditional_guidelines([], static=True)['cards']) == 5


def test_verifier_diagnoses_and_diagnosis_only(report, evidence):
    assert not issues(report, evidence)
    report['clinical_report'] = 'No myocardial infarction. Atrial fibrillation is documented. LVH in V6.'
    assert {'diagnosis_contradiction', 'unsupported_diagnosis', 'lead_whitelist'} <= issues(report, evidence)
    report['primary_diagnoses'] = ['CD']
    assert {'diagnosis_set', 'unsupported_diagnosis'} <= issues(report, evidence, diagnosis_only=True)
    assert 'lead_whitelist' not in issues(report, evidence, diagnosis_only=True)
    report['primary_diagnoses'] = ['MI']
    report['clinical_report'] = 'Possible myocardial infarction. Unable to define infarct territory.'
    assert not issues(report, evidence)
    report['clinical_report'] = 'No specific infarct location can be determined.'
    assert issues(report, evidence) == {'diagnosis_missing_in_text'}


def test_norm_coflags_and_free_text_leads(report, evidence):
    evidence['classifier']['NORM']['positive'] = True
    report['primary_diagnoses'].append('NORM')
    report['clinical_report'] = 'Myocardial infarction pattern. NORM threshold also crossed.'
    assert not issues(report, evidence)
    report['clinical_report'] += ' Normal ECG.'
    assert 'normal_and_disease' in issues(report, evidence)
    evidence['classifier']['MI']['positive'] = False
    report.update(primary_diagnoses=['NORM'], abnormal_leads=[], morphological_findings=[],
                  clinical_report='Normal ECG. No ST elevation in V2–4.')
    assert [item['detail'] for item in verify_report(report, evidence) if item['type'] == 'lead_whitelist'] == [
        'V2', 'V3', 'V4']
    assert lead_names('Lead I, aVR, and V3–V5') == {'I', 'AVR', 'V3', 'V4', 'V5'}


@pytest.mark.parametrize('text', ['ST depression in V2.', 'V2 shows depressed ST.',
                                 'In V2, ST is depressed.', 'T waves are upright in V2.'])
def test_hard_polarity_in_free_text(report, evidence, text):
    report['clinical_report'] = 'Myocardial infarction pattern. ' + text
    assert 'morphology_polarity' in issues(report, evidence)


def test_mixed_polarities_associate_to_correct_leads():
    assert set(polarities('V2 shows depressed ST and V3 shows inverted T.')) == {
        ('V2', 'ST', 'depressed'), ('V3', 'T', 'inverted')}
    assert set(polarities('ST elevation in V2–4 with T inversion in V5.')) == {
        ('V2', 'ST', 'elevated'), ('V3', 'ST', 'elevated'), ('V4', 'ST', 'elevated'), ('V5', 'T', 'inverted')}
    assert set(polarities('ST depression and T inversion in V2.')) == {
        ('V2', 'ST', 'depressed'), ('V2', 'T', 'inverted')}
    assert set(polarities('Lead III shows an isoelectric ST segment with a flat or biphasic T wave.')) == {
        ('III', 'ST', 'isoelectric'), ('III', 'T', 'flat_or_biphasic')}


def test_soft_gate_permits_qualitative_uncertainty_but_blocks_voltage(report, evidence):
    evidence['morphology'].update(q_morph=.69, lead_measurements={'V2': {'q_morph': .69}})
    report['morphological_findings'][0].update(polarity='depressed', value_mv=None)
    report['clinical_report'] = 'Myocardial infarction pattern. Possible ST depression in V2.'
    assert not issues(report, evidence)
    report['morphological_findings'][0]['value_mv'] = -.2
    report['clinical_report'] += ' ST depression of -0.2 mV in V2.'
    violations = verify_report(report, evidence)
    assert {i['type'] for i in violations} == {'unsupported_voltage'}
    assert len(violations) == 2 and all(i['repair'] for i in violations)


def test_blocks_wrong_sign_or_value_even_with_high_confidence(report, evidence):
    report['morphological_findings'][0].update(polarity='depressed', value_mv=-.18)
    assert {'morphology_polarity', 'unsupported_voltage'} == issues(report, evidence)


def test_experiment_payloads_are_isolated():
    morph, baseline, trace, thresholds, _ = dry_run.fold9_caches()
    picked = next(case for case in dry_run.select_cases(morph) if case['reliability'] == 'low')
    index = picked['ecg_id']
    groups = {f'G{n}': build_evidence(f'G{n}', baseline[index], trace[index], morph[index], thresholds) for n in range(1, 8)}
    assert set(groups['G1']) == {'classifier'}
    assert set(groups['G2']) == {'classifier', 'input_x_gradient_leads', 'guidelines'}
    assert set(groups['G3']) == {'classifier', 'similar_ecg_reports'}
    assert set(groups['G4']) == {'classifier', 'similar_ecg_reports', 'guidelines', 'heart_rate_bpm'}
    assert set(groups['G5']) == {'classifier', 'tracenet_leads', 'morphology', 'guidelines'}
    assert groups['G6'] == groups['G7']
    assert all(ref.startswith('[STYLE REFERENCE ONLY') for ref in groups['G6']['style_references'])
    for item in groups['G7']['morphology']['lead_measurements'].values():
        assert item['reliability'] == 'low'
        assert not any(field.endswith('_mv') for field in item)
    assert 'sokolow_lyon_mv' not in groups['G7']['morphology']['global']


def test_external_evaluator_counts_gold_independently(report, clean_ecg):
    report['clinical_report'] = 'Myocardial infarction. No conduction block.'
    assert extract_diagnoses(report) == {'MI'}
    case = {'ecg_id': 1, 'gold_diagnoses': ['MI'], 'scp_diagnostic_codes': {'IMI': 100}}
    measure = measure_waveform(clean_ecg)
    result = evaluate_reports([case], [report], {1: measure})
    leads = result['anatomical_lead_consistency']
    assert (leads['tp'], leads['fp'], leads['fn']) == (0, 1, 3)
    assert result['lead_hallucination_rate'] == 1
    assert result['high_confidence_morphology']['fidelity'] == 1


def test_strict_json_and_resume(report, tmp_path):
    assert parse_report(json.dumps(report)) == report
    bad = {**report, 'rhythm_and_rate': None}
    with pytest.raises(ValueError):
        parse_report(json.dumps(bad))
    bad = json.dumps(report).replace('"value_mv": 0.18', '"value_mv": NaN')
    with pytest.raises(ValueError):
        parse_report(bad)
    with pytest.raises(ValueError):
        parse_report('{"primary_diagnoses":[],"primary_diagnoses":[]}')
    path = tmp_path / 'responses.jsonl'
    JSONLCache(path).put('first', {"response_id": "original"})
    with path.open('a') as handle:
        handle.write('{"incomplete":')
    resumed = JSONLCache(path)
    assert resumed.items == {'first': {'response_id': 'original'}}
    resumed.put('second', {'response_id': 'next'})
    assert len(JSONLCache(path).items) == 2


def test_fold10_cache_coverage_and_training_only_neighbors():
    meta = read_metadata(columns=('ecg_id', 'strat_fold', 'benchmark_eligible'))
    train_ids = set(meta.loc[split_mask(meta, 'train'), 'ecg_id'])
    for fold, split, count in ((9, 'val', 2155), (10, 'test', 2163)):
        ids = set(meta.loc[split_mask(meta, split), 'ecg_id'])
        morph = json.loads((CACHE_DIR / f'morph_500hz_fold{fold}.json').read_text())
        baseline = json.loads((CACHE_DIR / f'phase2_baseline_evidence_fold{fold}.json').read_text())
        assert morph['query_fold'] == baseline['query_fold'] == fold
        assert len(morph['records']) == len(baseline['records']) == count
        assert ids == {r['ecg_id'] for r in morph['records']} == {r['ecg_id'] for r in baseline['records']}
        assert all(tuple(r['leads']) == LEAD_NAMES and 0 <= r['q_morph'] <= 1 for r in morph['records'])
        assert all(len(r['neighbors']) == 5 and {n['ecg_id'] for n in r['neighbors']} <= train_ids
                   for r in baseline['records'])
    trace = json.loads((CACHE_DIR / 'phase1_evidence_xresnet1d101_fold9.json').read_text())
    assert all({n['ecg_id'] for n in row['neighbors']} <= train_ids for row in trace['records'])


def test_dry_run_artifact_has_real_cloud_and_m5_local():
    result = json.loads(dry_run.OUTPUT.read_text())
    assert result['query_fold'] == 9 and result['retrieval_index_folds'] == list(range(1, 9))
    assert Counter(case['stratum'] for case in result['cases']) == dry_run.QUOTAS
    assert len({case['patient_id'] for case in result['cases']}) == 20
    assert {case['reliability'] for case in result['cases']} == {'low', 'high'}
    ids = set()
    for case in result['cases']:
        assert set(case['cloud']) == set(dry_run.CLOUD_GROUPS)
        for group, value in case['cloud'].items():
            assert parse_report(json.dumps(value['report'])) == value['report']
            assert value['verification_enabled'] == (group == 'G7')
            assert 1 <= len(value['rounds']) <= (3 if group == 'G7' else 1)
            for turn in value['rounds']:
                for call in turn['calls']:
                    assert call['response_model'] == 'deepseek-flash'
                    assert call['response_id'] and call['response_id'] not in ids
                    assert call['latency_seconds'] > 0 and call['usage']['total_tokens'] > 0
                    ids.add(call['response_id'])
    assert len(ids) >= 80
    local = result['local_mlx']
    assert local['chip'] == 'Apple M5' and local['architecture'] == 'arm64'
    assert len(local['records']) == 5 and 'Qwen2.5-7B' in local['model']
    assert len({row['ecg_id'] for row in local['records']}) == 5
    assert all(r['rounds'][0]['calls'][0]['generation_tps'] > 0 for r in local['records'])
    assert result['evaluation']['bertscore_runtime']['pairs'] == 80
    assert result['evaluation']['bertscore_runtime']['device'] == 'mps'
