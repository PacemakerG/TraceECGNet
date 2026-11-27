"""Export unbiased 910-case paired DeepSeek-V4.1-Flash (G1-G6) metrics from local cache.

Strictly takes the common valid intersection across G1-G6 without filtering on G7
completion, avoiding survivorship bias from the HTTP 402 cutoff. Makes zero external
API calls and reads already-cached MPS xlm-roberta-large BERTScores.
"""

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.causal_ablation import file_hash
from src.dataset import CACHE_DIR, ROOT
from src.generator import JSONLCache, SYSTEM, parse_report
from src.phase3 import (
    CLOUD_CACHE,
    api_metrics,
    calls_for,
    cohort_metrics,
    evidence_payloads,
    load_inputs,
    protocol,
    read_json,
    verifier_counts,
    write_json,
)
from src.phase3_metrics import score_texts, stratified_indices
from src.verifier import verify_report

DEEPSEEK_GROUPS = ('G1', 'G2', 'G3', 'G4', 'G5', 'G6')
SUBSET_250_PATH = CACHE_DIR / 'fold10_stratified_250.json'
OUTPUT_PATH = ROOT / 'results' / 'table4_deepseek_unbiased.json'


def _expected_prompt_sha256(evidence):
    messages = [
        {'role': 'system', 'content': SYSTEM},
        {'role': 'user', 'content': json.dumps(evidence, ensure_ascii=False, separators=(',', ':'))},
    ]
    return sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()


def _load_cached_group(path, group, valid_ids):
    ledger = JSONLCache(path / f'{group}_results.jsonl')
    records = {}
    for row in ledger.items.values():
        namespace, case_str = row['case_key'].rsplit(':', 1)
        ecg_id = int(case_str)
        if namespace != 'xresnet1d101' or ecg_id not in valid_ids:
            raise ValueError(f'Unexpected DeepSeek cache entry: {row["case_key"]}')
        if ecg_id in records:
            raise ValueError(f'Duplicate DeepSeek cache entry for {group}:{ecg_id}')
        if row.get('report') is None:
            continue
        # Validate schema strictly without rewriting anything.
        parse_report(json.dumps(row['report'], ensure_ascii=False))
        records[ecg_id] = row
    return records


def _audit_g6_verifier(ids, g6_records, payloads, g7_ids):
    first_pass_ids = []
    triggered_ids = []
    violation_types = Counter()
    total_violations = 0
    for ecg_id in ids:
        issues = verify_report(g6_records[ecg_id]['report'], payloads[ecg_id]['G6'], diagnosis_only=False)
        if issues:
            triggered_ids.append(ecg_id)
            total_violations += len(issues)
            for issue in issues:
                violation_types[issue['type']] += 1
        else:
            first_pass_ids.append(ecg_id)
    n = len(ids)
    g7_in_cohort = sorted(set(ids) & g7_ids)
    return {
        'n': n,
        'first_pass': len(first_pass_ids),
        'first_pass_rate': len(first_pass_ids) / n if n else None,
        'triggered': len(triggered_ids),
        'trigger_rate': len(triggered_ids) / n if n else None,
        'total_violations': total_violations,
        'violation_types': dict(violation_types),
        'g7_completed_in_cohort': len(g7_in_cohort),
        'g7_completed_matches_g6_first_pass': set(g7_in_cohort) == set(first_pass_ids),
        'selection_bias_note': (
            'G7_results.jsonl only contains zero-violation G6 pass-through records because repair API calls '
            'stopped on HTTP 402; therefore G7 is excluded from this unbiased paired intersection.'
        ),
    }


def _evaluate_cohort(cohort, ledgers, payloads, morph, scores_by_group, g7_ids):
    ids = [case['ecg_id'] for case in cohort]
    gates = {ecg_id: payloads[ecg_id]['G6']['morphology']['lead_measurements'] for ecg_id in ids}
    reports = {g: [ledgers[g][ecg_id]['report'] for ecg_id in ids] for g in DEEPSEEK_GROUPS}

    subgroups = {'counts': {}, 'groups': {g: {} for g in DEEPSEEK_GROUPS}}
    for name, indices in stratified_indices(cohort).items():
        subgroups['counts'][name] = int(len(indices))
        sub_cases = [cohort[i] for i in indices]
        for g in DEEPSEEK_GROUPS:
            sub_reports = [reports[g][i] for i in indices]
            sub_scores = scores_by_group[g][indices]
            metrics = cohort_metrics(sub_cases, sub_reports, morph, gates, sub_scores)
            if g in ('G4', 'G5') and len(indices):
                metrics['verification'] = verifier_counts([ledgers[g][ids[i]] for i in indices])
            subgroups['groups'][g][name] = metrics

    per_group = {}
    all_calls = []
    for g in DEEPSEEK_GROUPS:
        group_calls = calls_for([ledgers[g][ecg_id] for ecg_id in ids])
        all_calls.extend(group_calls)
        entry = {
            **subgroups['groups'][g]['all'],
            'valid_reports': len(ids),
            'api': api_metrics(group_calls),
        }
        per_group[g] = entry

    g6_audit = _audit_g6_verifier(ids, ledgers['G6'], payloads, g7_ids)
    per_group['G6']['verifier_audit_on_unverified_output'] = {
        'first_pass': g6_audit['first_pass'],
        'first_pass_rate': g6_audit['first_pass_rate'],
        'triggered': g6_audit['triggered'],
        'trigger_rate': g6_audit['trigger_rate'],
        'violation_types': g6_audit['violation_types'],
    }
    return per_group, subgroups, g6_audit, api_metrics(all_calls)


def main():
    digest = protocol()
    data = load_inputs('xresnet1d101')
    cases, morph, _, _, _, input_hashes = data
    cases_by_id = {case['ecg_id']: case for case in cases}
    valid_ids = set(cases_by_id)
    payloads = evidence_payloads(data, DEEPSEEK_GROUPS)

    ledgers = {g: _load_cached_group(CLOUD_CACHE, g, valid_ids) for g in DEEPSEEK_GROUPS}
    g7_ledger = _load_cached_group(CLOUD_CACHE, 'G7', valid_ids)
    g7_ids = set(g7_ledger)

    raw_counts = {g: len(ledgers[g]) for g in DEEPSEEK_GROUPS}
    raw_counts['G7'] = len(g7_ids)

    inter_set = set.intersection(*(set(ledgers[g]) for g in DEEPSEEK_GROUPS))
    # Preserve canonical Fold 10 case ordering.
    cohort_910 = [case for case in cases if case['ecg_id'] in inter_set]
    inter_ids = [case['ecg_id'] for case in cohort_910]

    # Verify 100% prompt_sha256 and client_identity provenance across all 910 x 6 records.
    raw_identities = set()
    response_models = set()
    for ecg_id in inter_ids:
        for g in DEEPSEEK_GROUPS:
            row = ledgers[g][ecg_id]
            expected_hash = _expected_prompt_sha256(payloads[ecg_id][g])
            if row['prompt_sha256'] != expected_hash:
                raise ValueError(f'Prompt hash mismatch for {g} ECG {ecg_id}')
            raw_identities.add(row['client_identity'])
            for turn in row['rounds']:
                for call in turn['calls']:
                    response_models.add(call['response_model'])

    if response_models != {'deepseek-flash'}:
        raise ValueError(f'Unexpected cached DeepSeek response_models: {sorted(response_models)}')

    rows_910 = {ecg_id: {g: ledgers[g][ecg_id] for g in DEEPSEEK_GROUPS} for ecg_id in inter_ids}
    bert_runtime, scores_910 = score_texts(cohort_910, rows_910, DEEPSEEK_GROUPS)
    if bert_runtime['newly_computed_pairs'] != 0:
        raise RuntimeError(
            f"Expected all 910x6 DeepSeek BERTScores to be cached, but computed {bert_runtime['newly_computed_pairs']} new pairs"
        )

    per_group_910, subgroups_910, g6_audit_910, api_910 = _evaluate_cohort(
        cohort_910, ledgers, payloads, morph, scores_910, g7_ids
    )

    # Cross-check overlap with the fixed 250-case stratified cohort.
    subset_250 = read_json(SUBSET_250_PATH)
    subset_records = subset_250['records']
    overlap_records = [rec for rec in subset_records if rec['ecg_id'] in inter_set]
    overlap_ids = [rec['ecg_id'] for rec in overlap_records]
    cohort_overlap = [cases_by_id[ecg_id] for ecg_id in overlap_ids]
    index_in_910 = {ecg_id: idx for idx, ecg_id in enumerate(inter_ids)}
    overlap_indices = np.array([index_in_910[ecg_id] for ecg_id in overlap_ids], dtype=int)
    scores_overlap = {g: scores_910[g][overlap_indices] for g in DEEPSEEK_GROUPS}
    per_group_overlap, subgroups_overlap, g6_audit_overlap, api_overlap = _evaluate_cohort(
        cohort_overlap, ledgers, payloads, morph, scores_overlap, g7_ids
    )

    result = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'client_identity': 'deepseek-flash',
        'raw_client_identity': sorted(raw_identities)[0] if len(raw_identities) == 1 else sorted(raw_identities),
        'model_display_name': 'DeepSeek-V4.1-Flash',
        'backbone': 'xresnet1d101',
        'fold': 10,
        'selection_policy': 'strict_G1_to_G6_intersection_without_G7_filtering',
        'protocol_sha256': digest,
        'evidence_sha256': input_hashes,
        'cached_counts_before_intersection': raw_counts,
        'n': len(inter_ids),
        'external_localization_n': subgroups_910['counts']['external_localization'],
        'pure_norm_n': subgroups_910['counts']['pure_norm'],
        'ecg_ids': inter_ids,
        'groups': per_group_910,
        'g6_verifier_audit': g6_audit_910,
        'subgroups': subgroups_910,
        'bertscore': bert_runtime,
        'api': api_910,
        'stratified_250_overlap': {
            'subset_file': str(SUBSET_250_PATH.relative_to(ROOT)),
            'subset_sha256': file_hash(SUBSET_250_PATH),
            'n': len(overlap_ids),
            'external_localization_n': subgroups_overlap['counts']['external_localization'],
            'pure_norm_n': subgroups_overlap['counts']['pure_norm'],
            'stratum_counts': dict(Counter(rec['stratum'] for rec in overlap_records)),
            'ecg_ids': overlap_ids,
            'groups': per_group_overlap,
            'g6_verifier_audit': g6_audit_overlap,
            'subgroups': subgroups_overlap,
            'api': api_overlap,
        },
    }
    write_json(OUTPUT_PATH, result)

    print(f'Wrote {OUTPUT_PATH} (n={len(inter_ids)}, localized={result["external_localization_n"]}, '
          f'stratified_250_overlap={len(overlap_ids)})')
    print('\n=== DeepSeek-V4.1-Flash Unbiased Paired Intersection (N=910, G1-G6) ===')
    header = f"{'Group':<6} {'ClinF1':>7} {'LeadP':>7} {'LeadR':>7} {'LeadF1':>7} {'LeadHR':>7} {'NormHR':>7} {'MorphF':>7} {'BERTF1':>7}"
    print(header)
    for g in DEEPSEEK_GROUPS:
        m = per_group_910[g]
        leads = m['anatomical_lead_consistency']
        morph_f = m['high_confidence_morphology']['fidelity']
        fmt = lambda v: f'{v:.4f}' if v is not None else '   --  '
        print(f"{g:<6} {fmt(m['clinical_macro_f1']):>7} {fmt(leads['precision']):>7} {fmt(leads['recall']):>7} "
              f"{fmt(leads['f1']):>7} {fmt(m['lead_hallucination_rate']):>7} {fmt(m['pure_norm_abnormal_lead_rate']):>7} "
              f"{fmt(morph_f):>7} {fmt(m['bertscore_f1']):>7}")
    print(f"\nG6 Verifier Audit (N=910): first_pass={g6_audit_910['first_pass']}/{g6_audit_910['n']} "
          f"({g6_audit_910['first_pass_rate']:.4f}), triggered={g6_audit_910['triggered']}/{g6_audit_910['n']} "
          f"({g6_audit_910['trigger_rate']:.4f}), violations={g6_audit_910['violation_types']}")
    print(f"Stratified-250 Overlap: {len(overlap_ids)}/250, strata={result['stratified_250_overlap']['stratum_counts']}")


if __name__ == '__main__':
    main()
