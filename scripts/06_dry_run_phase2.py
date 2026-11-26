"""Run Phase 2 on the prespecified stratified Fold 9 sample only."""

import argparse
import asyncio
from collections import Counter
from importlib import import_module
import json
import logging
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.causal_ablation import CACHE_DIR, ROOT, file_hash
from src.dataset import SUPERCLASSES, read_metadata, split_mask
from src.generator import DeepSeekClient, JSONLCache, LocalMLXClient, ReportGenerator, build_evidence

OUTPUT = ROOT / 'results' / 'dry_run_20_fold9.json'
CLOUD_GROUPS = ('G1', 'G2', 'G6', 'G7')
QUOTAS = {'NORM': 3, 'localized_MI': 5, 'CD': 4, 'STTC': 3, 'HYP': 2, 'multimorbidity': 3}
SEED = 42


def fold9_caches():
    archives = [CACHE_DIR / name for name in ('morph_500hz_fold9.json', 'phase2_baseline_evidence_fold9.json',
                                               'phase1_evidence_xresnet1d101_fold9.json')]
    morph, baseline, trace = (json.loads(path.read_text()) for path in archives)
    if any(archive['query_fold'] != 9 or len(archive['records']) != 2155 for archive in (morph, baseline, trace)):
        raise ValueError('Phase 2 dry-run requires the full eligible Fold 9 archives only')
    if any(archive['index_folds'] != list(range(1, 9)) for archive in (baseline, trace)):
        raise ValueError('Phase 2 dry-run requires train-only indexes')
    if baseline['thresholds'] != trace['thresholds'] or morph['probe_sha256'] != file_hash(ROOT / 'src/morph_probe.py'):
        raise ValueError('Fold 9 archives disagree on locked thresholds or are stale')
    keyed = [{item['ecg_id']: item for item in archive['records']} for archive in (morph, baseline, trace)]
    if set(keyed[0]) != set(keyed[1]) or set(keyed[0]) != set(keyed[2]):
        raise ValueError('Fold 9 archives disagree on record identity')
    return *keyed, baseline['thresholds'], {p.name: file_hash(p) for p in archives}


def select_cases(morph):
    meta = read_metadata(columns=('ecg_id', 'patient_id', 'strat_fold', 'benchmark_eligible',
                                  'scp_diagnostic_codes', 'report', *SUPERCLASSES))
    fold9 = meta.loc[split_mask(meta, 'val')]
    if set(fold9['ecg_id']) != set(morph):
        raise ValueError('Morphology IDs do not match the eligible Fold 9 cohort')
    anatomy = json.loads((ROOT / 'configs' / 'anatomical_leads.json').read_text())
    mi_groups = {code for item in anatomy['groups'] for code in item['codes'] if code.endswith('MI')}
    pools = {name: [] for name in QUOTAS}
    for row in fold9.to_dict('records'):
        gold = [code for code in SUPERCLASSES if row[code]]
        scp = json.loads(row['scp_diagnostic_codes'])
        if len(set(gold) - {'NORM'}) >= 2:
            stratum = 'multimorbidity'
        elif gold == ['MI']:
            if not any(code in mi_groups and score >= anatomy['likelihood_min'] for code, score in scp.items()):
                continue
            stratum = 'localized_MI'
        elif len(gold) == 1 and gold[0] in pools:
            stratum = gold[0]
        else:
            continue
        pools[stratum].append({'ecg_id': row['ecg_id'], 'patient_id': row['patient_id'],
                               'stratum': stratum, 'gold_diagnoses': gold, 'scp_diagnostic_codes': scp,
                               'reference_report': row['report'], 'q_morph': morph[row['ecg_id']]['q_morph'],
                               'reliability': morph[row['ecg_id']]['reliability']})
    rng = np.random.default_rng(SEED)
    cases, patients = [], set()
    for stratum, quota in QUOTAS.items():
        pool = pools[stratum]
        order = rng.permutation(len(pool)).tolist()
        # Guarantee real low-confidence examples before filling the rest of each quota.
        order.sort(key=lambda i: pool[i]['reliability'] != 'low')
        filled = 0
        for index in order:
            candidate = pool[index]
            if candidate['patient_id'] in patients:
                continue
            patients.add(candidate['patient_id'])
            cases.append(candidate)
            filled += 1
            if filled == quota:
                break
        if filled != quota:
            raise ValueError(f'Insufficient unique patients in {stratum}')
    if Counter(c['stratum'] for c in cases) != QUOTAS or {c['reliability'] for c in cases} != {'high', 'low'}:
        raise ValueError('Stratified validation cohort incomplete')
    return cases


async def run_cloud(cases, payloads, output_path, output, concurrency, write_json, *, phase3=False):
    client = DeepSeekClient(concurrency=concurrency)
    phase = 'phase3a' if phase3 else 'phase2'
    engine = ReportGenerator(client, JSONLCache(CACHE_DIR / f'{phase}_deepseek_fold9.jsonl'),
                             schema_attempts=8 if phase3 else 3)
    start = perf_counter()

    async def one(case, group, paired=None):
        ecg_id = case['ecg_id']
        initial = (await paired)[2] if paired is not None else None
        result = await engine.generate(group, payloads[ecg_id][group], case_key=f'fold9:{ecg_id}', initial=initial)
        print(f'Cloud {ecg_id} {group}: {len(result["rounds"])} clinical round(s), '
              f'schema={result["report"] is not None}, verified={result["verified"]}', flush=True)
        return ecg_id, group, result

    tasks = []
    for case in cases:
        case_tasks = {}
        for group in CLOUD_GROUPS:
            paired = case_tasks.get('G6') if phase3 and group == 'G7' else None
            case_tasks[group] = asyncio.create_task(one(case, group, paired))
        tasks.extend(case_tasks.values())
    by_id = {case['ecg_id']: case for case in output['cases']}
    try:
        for task in asyncio.as_completed(tasks):
            ecg_id, group, result = await task
            by_id[ecg_id]['cloud'][group] = result
            write_json(output_path, output, indent=None)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await client.close()
    output['cloud_wall_seconds'] = perf_counter() - start
    write_json(output_path, output, indent=None)
    if not all(case['cloud'][group]['report'] is not None for case in output['cases'] for group in CLOUD_GROUPS):
        raise RuntimeError('At least one of the 80 cloud reports failed the JSON schema')


async def run_local(cases, payloads, output_path, output, write_json, *, phase3=False):
    client = LocalMLXClient()
    # Capture the first response as the smoke-test validity result, including any schema failure.
    phase = 'phase3a' if phase3 else 'phase2'
    engine = ReportGenerator(client, JSONLCache(CACHE_DIR / f'{phase}_mlx_fold9.jsonl'),
                             schema_attempts=5 if phase3 else 1)
    smoke = [next(c for c in cases if c['stratum'] == name)
             for name in ('NORM', 'localized_MI', 'CD', 'STTC', 'multimorbidity')]
    output['local_mlx'] = {'model': client.model, 'load_attempts': client.load_attempts,
                           'chip': subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip(),
                           'architecture': platform.machine(), 'group': 'G6', 'records': []}
    for case in smoke:
        ecg_id = case['ecg_id']
        result = await engine.generate('G6', payloads[ecg_id]['G6'], case_key=f'fold9:{ecg_id}')
        output['local_mlx']['records'].append({'ecg_id': ecg_id, **result})
        call = result['rounds'][0]['calls'][0]
        print(f'Local {ecg_id}: {call["generation_tps"]:.2f} tok/s, first_schema={call["schema_error"] is None}, '
              f'final_schema={result["report"] is not None}', flush=True)
        write_json(output_path, output, indent=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('all', 'cloud', 'local', 'score'), default='all')
    parser.add_argument('--concurrency', type=int, default=8)
    parser.add_argument('--phase3', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.concurrency < 1:
        parser.error('--concurrency must be positive')
    morph, baseline, trace, thresholds, inputs = fold9_caches()
    cases = select_cases(morph)
    inputs.update({path: file_hash(ROOT / path) for path in
                   ('configs/guidelines_5class.json', 'configs/anatomical_leads.json', 'src/generator.py',
                    'src/verifier.py', 'src/report_text.py', 'scripts/06_dry_run_phase2.py')})
    payloads = {c['ecg_id']: {group: build_evidence(group, baseline[c['ecg_id']], trace[c['ecg_id']],
                                                   morph[c['ecg_id']], thresholds) for group in CLOUD_GROUPS}
                for c in cases}
    output_path = OUTPUT.with_name('dry_run_20_fold9_phase3a.json') if args.phase3 else OUTPUT
    output = json.loads(output_path.read_text()) if output_path.exists() else {
        'query_fold': 9, 'retrieval_index_folds': list(range(1, 9)), 'sample_seed': SEED, 'stratum_quotas': QUOTAS,
        'input_sha256': inputs, 'cases': [{**c, 'cloud': {}} for c in cases],
    }
    if output['input_sha256'] != inputs or [c['ecg_id'] for c in output['cases']] != [c['ecg_id'] for c in cases]:
        raise RuntimeError('Dry-run protocol and saved result disagree')
    write_json = import_module('scripts.04_eval_table1_table2').write_json
    if args.stage in ('all', 'cloud'):
        asyncio.run(run_cloud(cases, payloads, output_path, output, args.concurrency, write_json, phase3=args.phase3))
    if args.stage in ('all', 'local'):
        asyncio.run(run_local(cases, payloads, output_path, output, write_json, phase3=args.phase3))
    if args.stage in ('all', 'score'):
        from src.report_evaluator import evaluate_dry_run

        gates = {i: e['G7']['morphology']['lead_measurements'] for i, e in payloads.items()} if args.phase3 else None
        output['evaluation'] = evaluate_dry_run(output, morph, morphology_gates=gates)
        write_json(output_path, output, indent=None)
        print('Independent Fold 9 evaluation saved', flush=True)


if __name__ == '__main__':
    main()
