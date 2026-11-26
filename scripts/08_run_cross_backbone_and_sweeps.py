"""Run Inception1D cloud generation and both prespecified Fig. 4 sweeps."""

import argparse
import asyncio
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.causal_ablation import file_hash, frozen_path
from src.dataset import CACHE_DIR, LEAD_NAMES, PTBXL_DIR, ROOT, SUPERCLASSES, read_metadata, read_waveform, split_mask
from src.generator import JSONLCache
from src.morph_probe import RELIABILITY_THRESHOLD, measure_window
from src.morph_probe_100hz import measure_100hz
from src.phase3 import (CLOUD_CACHE, N, SCHEMA_ATTEMPTS, api_metrics, baseline_path, calls_for, cohort_metrics,
                        evidence_payloads, exclusive, load_inputs, protocol, read_json, run_cloud,
                        verifier_counts, write_json)
from src.phase3_metrics import score_experiment, score_texts
from src.report_text import MORPHOLOGY_FEATURES

BACKBONE = 'inception1d'
GROUPS = ('G1', 'G2', 'G6', 'G7')
SEED = 42
QUOTAS = {'NORM': 40, 'localized_MI': 55, 'CD': 40, 'STTC': 35, 'HYP': 25, 'multimorbidity': 55}
TAUS = (0.0, .50, .60, .70, .80, .90)
SUBSET = CACHE_DIR / 'fold10_stratified_250.json'
SWEEP_DIR = CLOUD_CACHE / 'fig4_topk'


def extract_inception_baseline():
    """Use the Phase 2 Input×Grad recipe with the locked Inception1D checkpoints."""
    import torch

    from src.dataset import PTBXLDataset
    from src.evaluation import load_frozen_checkpoint
    from src.phase1_models import verify_lock
    from src.rag_index import build_train_index

    path = baseline_path(BACKBONE)
    if path.exists():
        return
    start_time = perf_counter()
    verify_lock()
    phase1 = import_module('scripts.04_eval_table1_table2')
    phase2 = import_module('scripts.05_extract_morph_500hz')
    train, test = (PTBXLDataset(split, columns=('ecg_id', 'report')) for split in ('train', 'test'))
    train_arrays, arrays = (phase1.cache_arrays(BACKBONE, split) for split in ('train', 'test'))
    train_ids = train.metadata['ecg_id'].to_numpy()
    ids = test.metadata['ecg_id'].to_numpy()
    if not np.array_equal(train_ids, train_arrays['ecg_id']) or not np.array_equal(ids, arrays['ecg_id']):
        raise ValueError('Inception1D baseline dataset and frozen output IDs differ')
    index = build_train_index(train_arrays['global_feat'], train_ids,
                              CACHE_DIR / 'phase2_frozen_global_inception1d.index')
    model, checkpoint = load_frozen_checkpoint(frozen_path(BACKBONE), 'mps')
    thresholds = np.asarray(checkpoint['thresholds'])
    positive = arrays['probs'] >= thresholds
    gradient = np.zeros((N, len(SUPERCLASSES), len(LEAD_NAMES)), dtype=np.float32)
    for start in range(0, N, phase1.RECORD_BATCH):
        end = min(N, start + phase1.RECORD_BATCH)
        pairs = np.argwhere(positive[start:end, 1:])
        if len(pairs):
            pairs[:, 1] += 1
            gradient[start + pairs[:, 0], pairs[:, 1]] = phase1.gradient_scores(
                model, phase1.rows_of_signals(test, start, end), pairs, phase1.GRAD_METHODS[0],
                arrays['windows_sec'][start:end])
    if not np.isfinite(gradient).all():
        raise ValueError('Non-finite Inception1D Input×Grad')
    order = phase1.ranked(gradient)
    neighbors = phase2._neighbors(train.metadata, index, arrays['global_feat'])
    records = [{'ecg_id': int(ecg_id), 'classes': {
        code: {'probability': float(arrays['probs'][i, cls]), 'positive': bool(positive[i, cls]),
               'top_leads': [{'lead': LEAD_NAMES[lead], 'score': float(gradient[i, cls, lead])}
                             for lead in order[i, cls, :4]] if cls and positive[i, cls] else []}
        for cls, code in enumerate(SUPERCLASSES)}, 'neighbors': neighbors[i]} for i, ecg_id in enumerate(ids)]
    torch.mps.synchronize()
    write_json(path, {'backbone': BACKBONE, 'query_fold': 10, 'index_folds': list(range(1, 9)),
                      'class_order': SUPERCLASSES, 'thresholds': dict(zip(SUPERCLASSES, thresholds.tolist(), strict=True)),
                      'checkpoint_sha256': file_hash(frozen_path(BACKBONE)), 'attribution': phase1.GRAD_METHODS[0],
                      'elapsed_seconds': perf_counter() - start_time, 'records': records})
    print(f'Inception1D Input×Grad cached for {len(records)} Fold 10 records', flush=True)


def stratified_subset(data):
    cases, morph, *_ = data
    anatomy = read_json(ROOT / 'configs/anatomical_leads.json')
    mi_codes = {code for row in anatomy['groups'] for code in row['codes'] if code.endswith('MI')}
    pools = {name: [] for name in QUOTAS}
    for case in cases:
        diagnosed = case['gold_diagnoses']
        if case['disease_count'] >= 2:
            name = 'multimorbidity'
        elif diagnosed == ['MI'] and any(code in mi_codes and likelihood >= anatomy['likelihood_min']
                                        for code, likelihood in case['scp_diagnostic_codes'].items()):
            name = 'localized_MI'
        elif len(diagnosed) == 1 and diagnosed[0] in QUOTAS:
            name = diagnosed[0]
        else:
            continue
        quality = morph[case['ecg_id']]['q_morph']
        pools[name].append({'ecg_id': case['ecg_id'], 'patient_id': case['patient_id'], 'stratum': name,
                            'q_morph': quality, 'reliability': 'high' if quality >= RELIABILITY_THRESHOLD else 'low'})
    rng = np.random.default_rng(SEED)
    sampled, patients = [], set()
    for name, quota in QUOTAS.items():
        pool = [pools[name][i] for i in rng.permutation(len(pools[name]))]
        chosen = []
        for reliability in ('low', 'high'):
            row = next((candidate for candidate in pool if candidate['patient_id'] not in patients
                        and candidate['reliability'] == reliability), None)
            if row is not None:
                chosen.append(row)
                patients.add(row['patient_id'])
        for row in pool:
            if len(chosen) == quota:
                break
            if row['patient_id'] not in patients:
                patients.add(row['patient_id'])
                chosen.append(row)
        if len(chosen) != quota:
            raise ValueError(f'Insufficient distinct Fold 10 patients in {name}')
        sampled.extend(chosen)
    sample = {'fold': 10, 'n': len(sampled), 'seed': SEED, 'quotas': QUOTAS, 'records': sampled,
              'quality_counts': {name: dict(Counter(c['reliability'] for c in sampled if c['stratum'] == name))
                                 for name in QUOTAS}}
    if len(sampled) != 250 or len(patients) != 250 or {c['reliability'] for c in sampled} != {'high', 'low'}:
        raise ValueError('The fixed 250-case cohort is incomplete')
    if SUBSET.exists() and read_json(SUBSET) != sample:
        raise ValueError('Existing Fig. 4 cohort differs from the fixed sample')
    if not SUBSET.exists():
        write_json(SUBSET, sample)
    return sample


def _measure_native(row):
    return {'ecg_id': int(row['ecg_id']), **measure_100hz(read_waveform(PTBXL_DIR / row['filename_lr'], 100))}


def native_cache(ids):
    path = CACHE_DIR / 'morph_100hz_fold10.json'
    signature = file_hash(ROOT / 'src/morph_probe_100hz.py')
    if not path.exists():
        metadata = read_metadata(columns=('ecg_id', 'strat_fold', 'benchmark_eligible', 'filename_lr'))
        records = metadata.loc[split_mask(metadata, 'test')].to_dict('records')
        cache = JSONLCache(path.with_suffix('.jsonl'))
        missing = [row for row in records if f'{signature}:{row["ecg_id"]}' not in cache.items]
        start = perf_counter()
        with ProcessPoolExecutor(max_workers=6) as pool:
            for row in pool.map(_measure_native, missing, chunksize=12):
                cache.put(f'{signature}:{row["ecg_id"]}', row)
        write_json(path, {'fold': 10, 'sampling_rate_hz': 100, 'units': 'mV', 'probe_sha256': signature,
                          'elapsed_seconds': perf_counter() - start,
                          'records': [cache.items[f'{signature}:{row["ecg_id"]}'] for row in records]})
    stored = read_json(path)
    record_map = {row['ecg_id']: row for row in stored['records']}
    if (stored['probe_sha256'] != signature or stored['sampling_rate_hz'] != 100
            or len(stored['records']) != N or set(record_map) != ids):
        raise ValueError('Native 100 Hz waveform cache is incomplete or stale')
    return record_map


def sweep_b(data, payloads):
    from src.generator import _select_leads

    cases, reference, _, traces, _, _ = data
    ids = [c['ecg_id'] for c in cases]
    native = native_cache(set(ids))
    opposing_polarities = {'ST': {'elevated', 'depressed'}, 'T': {'upright', 'inverted'}}
    noise = {ecg_id for ecg_id in ids if min(reference[ecg_id]['quality_components'][key]
                                            for key in ('baseline_snr', 'hf_snr')) < .70}
    if not noise:
        raise ValueError('Expected nonempty high-noise subset')
    lead_data = {100: [], 500: []}
    for ecg_id in ids:
        trace = traces[ecg_id]['classes']
        diseases = [code for code, info in payloads[ecg_id]['G7']['classifier'].items()
                    if code != 'NORM' and info['positive']]
        _, owners = _select_leads(trace, diseases)
        for rate, archive in ((100, native), (500, reference)):
            record = archive[ecg_id]
            windows = {code: measure_window(record, trace[code]['window_sec']) for code in set(owners.values())}
            for lead, code in owners.items():
                window = windows[code]
                local = window['leads'][lead]
                whole = record['leads'][lead]
                for feature, (polarity, voltage) in MORPHOLOGY_FEATURES.items():
                    lead_data[rate].append((ecg_id, lead, feature, min(record['q_morph'], window['q_morph']),
                                            local[polarity], whole[polarity],
                                            local[voltage] is not None and whole[voltage] is not None))
    if [r[:3] for r in lead_data[100]] != [r[:3] for r in lead_data[500]]:
        raise ValueError('Unequal 100 Hz/500 Hz sweep eligibility')

    def rates(count, denominator):
        return {'count': count, 'denominator': denominator, 'rate': count / denominator if denominator else None}

    points = []
    for tau in TAUS:
        point = {'tau': tau, 'measurements': {}, 'polarity_vs_500hz': {}}
        passed = {}
        for rate, archive in ((100, native), (500, reference)):
            passing_records = {i for i in ids if archive[i]['complete_beats'] > 0 and archive[i]['q_morph'] >= tau}
            passed[rate] = {r[:3]: r[4] for r in lead_data[rate] if r[3] >= tau and r[4] == r[5] and r[6]}
            point['measurements'][str(rate)] = {
                'record_coverage': rates(len(passing_records), len(ids)),
                'lead_feature_coverage': rates(len(passed[rate]), len(lead_data[rate])),
                'high_noise_interception': rates(len(noise - passing_records), len(noise)),
            }
        for feature in MORPHOLOGY_FEATURES:
            # A 100 Hz accepted local claim is tested against the paired measured whole-record 500 Hz polarity.
            comparables = [(polarity, reference[ecg_id]['leads'][lead][MORPHOLOGY_FEATURES[feature][0]])
                           for (ecg_id, lead, key), polarity in passed[100].items() if key == feature
                           and reference[ecg_id]['leads'][lead][MORPHOLOGY_FEATURES[feature][1]] is not None]
            reverse = sum({x, y} == opposing_polarities[feature] for x, y in comparables)
            disagree = sum(x != y for x, y in comparables)
            point['polarity_vs_500hz'][feature] = {
                'reversal_false_positive': rates(reverse, len(comparables)),
                'any_polarity_disagreement': rates(disagree, len(comparables)),
            }
        points.append(point)
    return {'n': len(ids), 'thresholds': list(TAUS), 'high_noise_n': len(noise), 'points': points,
            'high_noise_rule': 'min of 500 Hz baseline_snr and hf_snr < 0.70',
            'coverage_rule': 'record has a complete beat and q >= tau; selected feature additionally requires '
                             'measurable local/global agreement and min(local, global q) >= tau',
            'reversal_reference': '500 Hz full-record median polarity; denominator is 100 Hz accepted '
                                  'lead-feature pairs with a measurable 500 Hz reference',
            'probe_100hz_sha256': file_hash(ROOT / 'src/morph_probe_100hz.py')}


def subset_main_ledger(path, ids, group):
    # The main ledger already validated schema and G6/G7 pairing across all records.
    cache = JSONLCache(path / f'{group}_results.jsonl')
    rows = {int(row['case_key'].rsplit(':', 1)[-1]): row for row in cache.items.values()
            if row['case_key'].startswith('xresnet1d101:')}
    if len(rows) != N or not set(ids) <= rows.keys():
        raise ValueError(f'Table III {group} must finish before reusing its cases')
    return {ecg_id: rows[ecg_id] for ecg_id in ids}


def sweep_a(data, subset, digest, concurrency, schema_attempts):
    cases, morph, baseline, trace, thresholds, hashes = data
    ids = [r['ecg_id'] for r in subset['records']]
    cases_by_id = {case['ecg_id']: case for case in cases}
    cohort = [cases_by_id[ecg_id] for ecg_id in ids]
    restricted = cohort, morph, baseline, trace, thresholds, hashes
    early = subset_main_ledger(CLOUD_CACHE, ids, 'G5')
    standard = subset_main_ledger(CLOUD_CACHE, ids, 'G7')
    rows = {i: {'k0': early[i], 'k3': standard[i]} for i in ids}
    calls = []
    elapsed = 0.
    for k in (1, 5):
        payloads = evidence_payloads(restricted, ('G7',), rag_k=k)
        result, seconds = asyncio.run(run_cloud(payloads, ('G7',), SWEEP_DIR / f'k{k}', f'fig4:k{k}',
                                                digest + file_hash(SUBSET) + str(hashes), concurrency,
                                                schema_attempts=schema_attempts))
        for ecg_id in ids:
            rows[ecg_id][f'k{k}'] = result[ecg_id]['G7']
        calls.extend(calls_for(result[ecg_id]['G7'] for ecg_id in ids))
        elapsed += seconds
    keys = ('k0', 'k1', 'k3', 'k5')
    bert, scores = score_texts(cohort, rows, keys)
    reference = evidence_payloads(restricted, ('G7',))
    gates = {i: reference[i]['G7']['morphology']['lead_measurements'] for i in ids}
    metrics = {key: {**cohort_metrics(cohort, [rows[i][key]['report'] for i in ids], morph, gates, scores[key]),
                     'verification': verifier_counts([rows[i][key] for i in ids]),
                     'api': api_metrics(calls_for(rows[i][key] for i in ids) if key in ('k1', 'k5') else [])}
               for key in keys}
    return {'n': len(ids), 'ecg_ids': ids, 'k': [0, 1, 3, 5], 'reuse': {'k0': 'Table III G5', 'k3': 'Table III G7'},
            'points': metrics, 'bertscore': bert, 'api_new_calls': api_metrics(calls), 'cloud_invocation_seconds': elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part', choices=('prepare', 'cross', 'sweeps', 'all'), default='all')
    parser.add_argument('--concurrency', type=int, default=24)
    parser.add_argument('--schema-attempts', type=int, default=SCHEMA_ATTEMPTS,
                        help='Increase only to resume exhausted requests with identical prompts')
    args = parser.parse_args()
    if args.concurrency < 1 or args.schema_attempts < SCHEMA_ATTEMPTS:
        parser.error(f'Use positive concurrency and at least {SCHEMA_ATTEMPTS} schema attempts')
    digest = protocol()
    with exclusive(CLOUD_CACHE / '.cross_sweeps.lock'):
        results = ROOT / 'results'
        if args.part in ('prepare', 'cross', 'all'):
            extract_inception_baseline()
        if args.part in ('cross', 'all'):
            cross = load_inputs(BACKBONE)
            payloads = evidence_payloads(cross, GROUPS)
            cache = CLOUD_CACHE / BACKBONE
            print(f'Inception1D begins on {len(payloads)} records, concurrency {args.concurrency}', flush=True)
            runs, seconds = asyncio.run(run_cloud(payloads, GROUPS, cache, BACKBONE, digest + str(cross[-1]),
                                                  args.concurrency, schema_attempts=args.schema_attempts))
            summary, breakdown, _ = score_experiment(cross, runs, GROUPS, payloads, cache, seconds, digest)
            write_json(results / 'table4_cross_backbone_cloud.json', {**summary, 'backbone': BACKBONE,
                                                                      'subgroups': breakdown})
        if args.part in ('prepare', 'all', 'sweeps'):
            main_data = load_inputs('xresnet1d101')
            sample = stratified_subset(main_data)
            deterministic = results / 'fig4_sensitivity_data.json'
            payloads = evidence_payloads(main_data, ('G7',))
            subset_hash = file_hash(SUBSET)
            probe_hash = file_hash(ROOT / 'src/morph_probe_100hz.py')
            output = read_json(deterministic) if deterministic.exists() else {}
            if (output.get('protocol_sha256') != digest or output.get('subset_sha256') != subset_hash
                    or output.get('sweep_b', {}).get('probe_100hz_sha256') != probe_hash):
                b = sweep_b(main_data, payloads)
                output = {'protocol_sha256': digest, 'subset_sha256': subset_hash, 'sweep_b': b,
                          'sweep_a': {'status': 'pending_cloud_reports'}}
                write_json(deterministic, output)
            if args.part in ('all', 'sweeps'):
                output['sweep_a'] = sweep_a(main_data, sample, digest, args.concurrency, args.schema_attempts)
                write_json(deterministic, output)


if __name__ == '__main__':
    main()
