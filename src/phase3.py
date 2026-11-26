"""Locked Phase 3A cohorts, resumable generation, and measurement utilities."""

import asyncio
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import fcntl
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.causal_ablation import file_hash, frozen_path
from src.dataset import CACHE_DIR, ROOT, SUPERCLASSES, read_metadata, split_mask
from src.generator import CLOUD_MODEL, GROUPS, DeepSeekClient, JSONLCache, ReportGenerator, build_evidence
from src.report_evaluator import evaluate_reports, external_leads

LOCK = CACHE_DIR / 'phase3_protocol_lock.json'
DRY = ROOT / 'results/dry_run_20_fold9_phase3a.json'
CLOUD_CACHE = CACHE_DIR / 'fold10_cloud_reports'
N = 2163
LOCALIZED = 853
SCHEMA_ATTEMPTS = 8
LOCKED_FILES = (
    'src/generator.py', 'src/verifier.py', 'src/report_evaluator.py', 'src/report_text.py',
    'src/morph_probe.py', 'configs/anatomical_leads.json', 'configs/guidelines_5class.json',
    'scripts/06_dry_run_phase2.py', 'tests/test_phase3.py',
)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    temporary.replace(path)


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def protocol(*, create=False):
    hashes = {name: file_hash(ROOT / name) for name in LOCKED_FILES}
    if create:
        if LOCK.exists():
            raise FileExistsError(LOCK)
        dry = read_json(DRY)
        for name, digest in dry['input_sha256'].items():
            source = ROOT / name if '/' in name else CACHE_DIR / name
            if file_hash(source) != digest:
                raise ValueError(f'Fold 9 dry-run input changed: {name}')
        if (dry['query_fold'] != 9 or len(dry['cases']) != 20 or 'evaluation' not in dry
                or any(item['valid_reports'] != 20 for item in dry['evaluation']['groups'].values())
                or len(dry['local_mlx']['records']) != 5):
            raise ValueError('Complete the real Fold 9 cloud and local checks before locking')
        for case in dry['cases']:
            g6, g7 = case['cloud']['G6'], case['cloud']['G7']
            assert_pair(g6, g7)
            for group in case['cloud'].values():
                validate_empty_norm(group['report'])
        for result in dry['local_mlx']['records']:
            if result['report'] is None:
                raise ValueError('A Fold 9 local smoke sample has no valid report')
            validate_empty_norm(result['report'])
        write_json(LOCK, {'locked_at_utc': datetime.now(timezone.utc).isoformat(), 'validation_fold': 9,
                          'holdout_fold': 10, 'index_folds': list(range(1, 9)), 'source_sha256': hashes,
                          'fold9_input_sha256': dry['input_sha256'], 'fold9_result_sha256': file_hash(DRY),
                          'cloud': {'model': CLOUD_MODEL, 'reasoning_effort': 'none', 'temperature': .2,
                                    'response_format': 'json_object', 'rag_k': 3, 'max_repair_rounds': 2,
                                    'schema_attempts': SCHEMA_ATTEMPTS}})
    lock = read_json(LOCK)
    if lock['source_sha256'] != hashes or lock['fold9_result_sha256'] != file_hash(DRY):
        raise ValueError('Phase 3A source or Fold 9 result changed after protocol lock')
    return file_hash(LOCK)


def validate_empty_norm(report):
    if report['primary_diagnoses'] in ([], ['NORM']) and (report['abnormal_leads'] or report['morphological_findings']):
        raise ValueError('Fold 9 report violated the pure-normal/empty diagnosis arrays instruction')


def assert_pair(g6, g7):
    first = g7['rounds'][0]
    if (g6['prompt_sha256'] != g7['prompt_sha256'] or g6['report'] != first['report']
            or [(c['response_id'], c['raw']) for c in g6['rounds'][0]['calls']]
            != [(c['response_id'], c['raw']) for c in first['calls']]
            or not all(c.get('paired_reuse') for c in first['calls'])
            or (not first['violations'] and len(g7['rounds']) != 1)):
        raise ValueError(f'G6/G7 paired initial response differs: {g6["case_key"]}')


def baseline_path(backbone):
    name = 'phase2_baseline_evidence_fold10.json' if backbone == 'xresnet1d101' else (
        'phase2_baseline_evidence_inception1d_fold10.json')
    return CACHE_DIR / name


def load_inputs(backbone):
    from src.phase1_models import verify_lock

    lock = verify_lock()
    metadata = read_metadata(columns=('ecg_id', 'patient_id', 'strat_fold', 'benchmark_eligible',
                                     'scp_diagnostic_codes', 'report', *SUPERCLASSES))
    train = set(metadata.loc[split_mask(metadata, 'train'), 'ecg_id'])
    anatomy = read_json(ROOT / 'configs/anatomical_leads.json')
    cases = []
    for row in metadata.loc[split_mask(metadata, 'test')].to_dict('records'):
        diagnoses = [name for name in SUPERCLASSES if row[name]]
        scp = json.loads(row['scp_diagnostic_codes'])
        diseases = set(diagnoses) - {'NORM'}
        cases.append({'ecg_id': row['ecg_id'], 'patient_id': row['patient_id'], 'gold_diagnoses': diagnoses,
                      'scp_diagnostic_codes': scp, 'reference_report': row['report'],
                      'localized': bool(external_leads(scp, anatomy)), 'disease_count': len(diseases)})
    ids = {row['ecg_id'] for row in cases}
    if (len(cases) != N or len(ids) != N or sum(row['localized'] for row in cases) != LOCALIZED
            or not all(isinstance(row['reference_report'], str) for row in cases)):
        raise ValueError('Fold 10 cohort, reference text, or 853-case external subset failed validation')
    paths = (CACHE_DIR / 'morph_500hz_fold10.json', baseline_path(backbone),
             CACHE_DIR / f'phase1_evidence_{backbone}.json')
    archives = [read_json(path) for path in paths]
    morph, baseline, trace = archives
    if (morph['sample_rate_hz'] != 500 or morph['units'] != 'mV'
            or morph['probe_sha256'] != file_hash(ROOT / 'src/morph_probe.py')
            or baseline['checkpoint_sha256'] != file_hash(frozen_path(backbone))
            or trace['model_sha256'] != lock['checkpoints'][f'tracenet_{backbone}_full.pt']):
        raise ValueError('Fold 10 evidence provenance or thresholds disagree')
    keyed = []
    for archive in archives:
        rows = {row['ecg_id']: row for row in archive['records']}
        if archive['query_fold'] != 10 or len(archive['records']) != N or rows.keys() != ids:
            raise ValueError('Fold 10 evidence has missing, foreign, or duplicate IDs')
        if archive is not morph:
            if archive['backbone'] != backbone or archive['index_folds'] != list(range(1, 9)):
                raise ValueError('Fold 10 retrieval index is not train-only')
            if any(len(row['neighbors']) != 5 or not {n['ecg_id'] for n in row['neighbors']} <= train
                   for row in rows.values()):
                raise ValueError('Invalid train-neighbor provenance')
        keyed.append(rows)
    for ecg_id in ids:
        baseline_classes, trace_classes = (rows[ecg_id]['classes'] for rows in keyed[1:])
        if any(baseline_classes[code]['probability'] != trace_classes[code]['probability']
               or trace_classes[code]['positive'] != (baseline_classes[code]['probability'] >= baseline['thresholds'][code])
               for code in SUPERCLASSES):
            raise ValueError(f'Baseline and TraceNet upstream probabilities differ for {ecg_id}')
    return cases, *keyed, baseline['thresholds'], {path.name: file_hash(path) for path in paths}


def evidence_payloads(data, groups, *, rag_k=3):
    cases, morph, baseline, trace, thresholds, _ = data
    return {case['ecg_id']: {group: build_evidence(group, baseline[case['ecg_id']], trace[case['ecg_id']],
                                                  morph[case['ecg_id']], thresholds, rag_k=rag_k)
                             for group in groups} for case in cases}


class Phase3CloudClient(DeepSeekClient):
    unavailable_status = None

    async def complete(self, messages):
        if self.unavailable_status is not None:
            raise RuntimeError(f'DeepSeek unavailable (HTTP {self.unavailable_status})')
        try:
            return await super().complete(messages)
        except Exception as error:
            status = getattr(error, 'status_code', None)
            if status in (401, 402, 403):
                self.unavailable_status = status
            raise


async def run_cloud(payloads, groups, path, namespace, context_hash, concurrency, *, schema_attempts=SCHEMA_ATTEMPTS):
    """Keep a raw call cache and a completed result ledger for each group."""
    client = Phase3CloudClient(concurrency=concurrency)
    engines = {g: ReportGenerator(client, JSONLCache(path / f'{g}.jsonl'), schema_attempts=schema_attempts)
               for g in groups}
    ledgers = {g: JSONLCache(path / f'{g}_results.jsonl') for g in groups}
    started = perf_counter()
    counts = Counter()
    errors = {}
    active = asyncio.Semaphore(concurrency * 3)

    async def generate(ecg_id, group, evidence, initial=None):
        case_key = f'{namespace}:{ecg_id}'
        key = sha256(json.dumps([context_hash, client.identity, case_key, group, evidence]).encode()).hexdigest()
        result = ledgers[group].items.get(key)
        if result is None:
            async with active:
                result = await engines[group].generate(group, evidence, case_key=case_key, initial=initial)
            if result['report'] is None:
                raise ValueError(f'{group} ECG {ecg_id} exhausted schema retries')
            ledgers[group].put(key, result)
        if initial is not None:
            assert_pair(initial, result)
        counts[group] += 1
        if counts[group] % 100 == 0 or counts[group] == len(payloads):
            print(f'{namespace} {group}: {counts[group]}/{len(payloads)}', flush=True)
        return result

    async def batch(ecg_id, evidence):
        async def one(group):
            if group == 'G7' and 'G6' in tasks:
                initial = await tasks['G6']
                if initial is None:
                    return None
            else:
                initial = None
            try:
                return await generate(ecg_id, group, evidence[group], initial)
            except Exception as error:
                errors[ecg_id, group] = f'{type(error).__name__}: {error}'
                if len(errors) <= 12:
                    print(f'{namespace} {group} ECG {ecg_id}: {errors[ecg_id, group]}', flush=True)
                return None

        tasks = {group: asyncio.create_task(one(group)) for group in groups}
        values = await asyncio.gather(*tasks.values())
        return ecg_id, dict(zip(groups, values, strict=True))

    try:
        rows = {}
        records = list(payloads.items())
        chunk_size = concurrency * 4
        for start in range(0, len(records), chunk_size):
            rows.update(await asyncio.gather(*(batch(ecg_id, evidence)
                                               for ecg_id, evidence in records[start:start + chunk_size])))
            if client.unavailable_status is not None:
                break
    finally:
        await client.close()
    if errors or any(counts[g] != len(payloads) for g in groups):
        write_json(path / 'errors.json', {f'{ecg_id}:{group}': value for (ecg_id, group), value in errors.items()})
        raise RuntimeError(f'{namespace} incomplete: {dict(counts)}. See {path / "errors.json"}')
    return rows, perf_counter() - started


def verifier_counts(results):
    first_pass = sum(not r['rounds'][0]['violations'] for r in results)
    final_pass = sum(r['verified'] is True for r in results)
    n = len(results)
    return {'n': n, 'first_pass': first_pass, 'first_pass_rate': first_pass / n,
            'triggered': n - first_pass, 'trigger_rate': 1 - first_pass / n, 'final_pass': final_pass,
            'final_pass_rate': final_pass / n, 'repair_rounds': sum(len(r['rounds']) - 1 for r in results),
            'initial_violation_types': dict(Counter(v['type'] for r in results for v in r['rounds'][0]['violations']))}


def calls_for(results):
    return [call for result in results for turn in result['rounds'] for call in turn['calls']
            if not call.get('paired_reuse')]


def api_metrics(calls):
    prompt = hit = output = wire = 0
    cost_units = 0
    latencies, timestamps = [], []
    ids = set()
    for call in calls:
        response_id = call['response_id']
        if response_id in ids:
            raise ValueError(f'Duplicate billed API response {response_id}')
        ids.add(response_id)
        usage = call['usage']
        p, o = usage['prompt_tokens'], usage['completion_tokens']
        h, m = usage['prompt_cache_hit_tokens'], usage['prompt_cache_miss_tokens']
        if p != h + m or p + o != usage['total_tokens'] or min(h, m, o) < 0:
            raise ValueError(f'Inconsistent provider usage: {response_id}')
        created = datetime.fromisoformat(call['provider_created_utc'])
        requested = datetime.fromisoformat(call['requested_at_utc'])
        if abs((created - requested).total_seconds()) > 120:
            raise ValueError(f'Provider timestamp disagrees with actual request: {response_id}')
        peak = created.weekday() < 5 and created.hour in (1, 2, 3, 6, 7, 8, 9)
        # Amount in billionths of a dollar, before account-level credits. The run dates have no CN holidays.
        cost_units += (3 * h + 150 * m + 600 * o) * (2 if peak else 1)
        prompt += p
        output += o
        hit += h
        wire += call['wire_attempts']
        latencies.append(call['latency_seconds'])
        timestamps.append((requested, created))
    return {'responses': len(calls), 'wire_attempts': wire, 'prompt_tokens': prompt,
            'cache_hit_prompt_tokens': hit, 'cache_miss_prompt_tokens': prompt - hit,
            'completion_tokens': output, 'total_tokens': prompt + output, 'public_tariff_usd': cost_units / 1e9,
            'schema_failures': sum(c['schema_error'] is not None for c in calls),
            'mean_latency_seconds': float(np.mean(latencies)) if calls else None,
            'p95_latency_seconds': float(np.quantile(latencies, .95)) if calls else None,
            'summed_latency_seconds': sum(latencies),
            'first_request_utc': min(t[0] for t in timestamps).isoformat() if calls else None,
            'last_provider_created_utc': max(t[1] for t in timestamps).isoformat() if calls else None,
            'model_aliases': dict(Counter(c['response_model'] for c in calls))}


def cohort_metrics(cases, reports, morph, gates, scores):
    if len(cases) != len(scores) or not np.isfinite(scores).all():
        raise ValueError('Missing/non-finite BERTScore values')
    return {'n': len(cases), **evaluate_reports(cases, reports, morph, morphology_gates=gates),
            'bertscore_f1': float(np.mean(scores))}
