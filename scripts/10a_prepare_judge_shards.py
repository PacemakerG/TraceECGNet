"""Prepare 1,000 strictly blinded pairwise clinical evaluation shards for Fig. 3.

Samples N=100 distinct Fold 10 patients stratified from fold10_stratified_250.json:
  NORM=12, localized_MI=26, CD=18, STTC=14, HYP=10, multimorbidity=20 (seed=42).
Builds two matchups (G7 vs G2, G7 vs G3) x 5 counterbalanced randomized A/B rounds
= 1,000 blinded pairs split across 10 balanced shards (100 pairs/shard):
  - data/cache/judge_shards/judge_shard{0..9}.json  (strictly blinded; zero group labels)
  - data/cache/judge_shards/blind_key.json          (unblinding map for 10b_eval_judge.py)

Strips `evidence_trace` from reports to prevent method-name leakage (e.g., TraceNet vs
InputxGrad) and supplies unbiased full 12-lead 500Hz ground-truth morphology when q>=0.7.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import __name__ as _pkg  # noqa: F401
from src.causal_ablation import file_hash
from src.dataset import CACHE_DIR, LEAD_NAMES, ROOT
from src.morph_probe import RELIABILITY_THRESHOLD
from src.phase3 import protocol, read_json, write_json
from src.report_evaluator import external_leads

# Import trajectory assembler from 09c so G7 uses final Round-2 verified reports.
from importlib import import_module

_MOD_09C = import_module('scripts.09c_verify_and_eval_hydrogen')

SUBSET_250_PATH = CACHE_DIR / 'fold10_stratified_250.json'
DEFAULT_OUTPUTS_DIR = CACHE_DIR / 'hydrogen_outputs'
DEFAULT_JUDGE_SHARDS_DIR = CACHE_DIR / 'judge_shards'
DEFAULT_JUDGE_OUTPUTS_DIR = CACHE_DIR / 'judge_outputs'

JUDGE_SEED = 42
JUDGE_QUOTAS = {
    'NORM': 12,
    'localized_MI': 26,
    'CD': 18,
    'STTC': 14,
    'HYP': 10,
    'multimorbidity': 20,
}
NUM_ROUNDS = 5
NUM_SHARDS = 10
MATCHUPS = (
    ('G7_vs_G2', 'xresnet_G7', 'xresnet_G2', 'G7', 'G2'),
    ('G7_vs_G3', 'xresnet_G7', 'xresnet_G3', 'G7', 'G3'),
)
LEAK_RE = re.compile(r'tracenet|input[_\s]*x[_\s]*gradient|grad[- ]?cam|style reference|\bG[1-7]\b', re.I)

JUDGE_RUBRIC = (
    'You are an expert cardiologist conducting a strictly blinded pairwise clinical evaluation of two '
    '12-lead ECG reports (Report A and Report B) against the PTB-XL reference truth (gold diagnostic '
    'superclasses, fine-grained SCP localization codes, external anatomical lead set, original physician '
    'report, and objective 500 Hz ECG measurements when signal quality q_morph >= 0.70).\n'
    'Evaluate strictly on three clinical axes plus overall clinical preference (choose "A", "B", or "tie"):\n'
    '1. clinical_accuracy: Faithfulness to the gold diagnostic superclasses and fine-grained pathology '
    '(remember HYP = Hypertrophy, NEVER Hypertension; penalize false diagnoses or missed pathology).\n'
    '2. lead_traceability: Alignment of cited abnormal_leads and morphological ST/T findings with the '
    'external anatomical lead gold standard and objective 500 Hz measurements (penalize hallucinated leads, '
    'wrong ST/T polarity, invented voltages, or citing abnormal leads on pure NORM ECGs).\n'
    '3. logical_consistency: Internal coherence between primary_diagnoses, abnormal_leads, '
    'morphological_findings, and clinical_report (penalize contradictions such as asserting a normal ECG '
    'alongside positive disease, or unsupported claims).\n'
    '4. overall: Overall clinical safety, traceability, and utility preference ("A", "B", or "tie").\n'
    'Do NOT reward verbosity or style over factual accuracy. Output exactly one compact JSON object per pair.'
)


def _anonymize_report(report):
    """Retain clinical content only; strip system provenance field `evidence_trace`."""
    cleaned = {
        'primary_diagnoses': list(report['primary_diagnoses']),
        'abnormal_leads': list(report['abnormal_leads']),
        'morphological_findings': list(report['morphological_findings']),
        'rhythm_and_rate': report['rhythm_and_rate'],
        'clinical_report': report['clinical_report'],
    }
    serialized = json.dumps(cleaned, ensure_ascii=False)
    hit = LEAK_RE.search(serialized)
    if hit:
        raise ValueError(f'Potential blinding leak detected in anonymized report: {hit.group()!r}')
    return cleaned


def _objective_500hz_truth(morph_record):
    """Provide unbiased full 12-lead 500Hz ground truth (never restricted to TraceNet leads)."""
    q_val = round(float(morph_record['q_morph']), 4)
    high_conf = q_val >= RELIABILITY_THRESHOLD
    summary = {
        'q_morph': q_val,
        'reliability': 'high' if high_conf else 'low',
        'heart_rate_bpm': (
            round(float(morph_record['heart_rate_bpm']), 1)
            if morph_record.get('rate_reliable') and morph_record.get('heart_rate_bpm') is not None
            else None
        ),
    }
    if not high_conf:
        summary['note'] = 'Low signal quality (q_morph < 0.70): detailed ST/T mV claims should be omitted or qualified.'
        summary['leads_500hz'] = {}
        return summary

    if morph_record.get('qrs_duration_ms') is not None:
        summary['qrs_duration_ms'] = round(float(morph_record['qrs_duration_ms']), 1)
    if morph_record.get('sokolow_lyon_mv') is not None:
        summary['sokolow_lyon_mv'] = round(float(morph_record['sokolow_lyon_mv']), 3)

    leads_out = {}
    for lead in LEAD_NAMES:
        row = morph_record['leads'].get(lead, {})
        st_mv = row.get('st_j40_mv')
        t_mv = row.get('t_wave_mv')
        leads_out[lead] = {
            'st_polarity': row.get('st_polarity'),
            'st_j40_mv': round(float(st_mv), 3) if st_mv is not None else None,
            't_polarity': row.get('t_polarity'),
            't_wave_mv': round(float(t_mv), 3) if t_mv is not None else None,
        }
    summary['leads_500hz'] = leads_out
    return summary


def sample_judge_cohort(subset_250, seed=JUDGE_SEED):
    rng = np.random.default_rng(seed)
    by_stratum = {name: [] for name in JUDGE_QUOTAS}
    for rec in subset_250['records']:
        by_stratum[rec['stratum']].append(rec)

    selected = []
    for stratum, quota in JUDGE_QUOTAS.items():
        pool = by_stratum[stratum]
        if len(pool) < quota:
            raise ValueError(f'Not enough records in stratum {stratum}: {len(pool)} < {quota}')
        perm = rng.permutation(len(pool))
        chosen = [pool[i] for i in perm[:quota]]
        selected.extend(chosen)

    if len(selected) != 100 or len({r['ecg_id'] for r in selected}) != 100 or len({r['patient_id'] for r in selected}) != 100:
        raise ValueError('Judge cohort failed 100-distinct-patient check')
    return selected


def prepare_judge_shards(
    outputs_dir=DEFAULT_OUTPUTS_DIR,
    judge_shards_dir=DEFAULT_JUDGE_SHARDS_DIR,
    judge_outputs_dir=DEFAULT_JUDGE_OUTPUTS_DIR,
    *,
    seed=JUDGE_SEED,
):
    judge_shards_dir = Path(judge_shards_dir)
    judge_outputs_dir = Path(judge_outputs_dir)
    judge_shards_dir.mkdir(parents=True, exist_ok=True)
    judge_outputs_dir.mkdir(parents=True, exist_ok=True)

    digest = protocol()
    ctx = _MOD_09C._load_context(SUBSET_250_PATH)
    state = _MOD_09C.assemble_state(ctx, outputs_dir, max_round=2)
    _MOD_09C._validate_complete_for_scope(ctx, state, ['xresnet_G2', 'xresnet_G3', 'xresnet_G6', 'xresnet_G7'])

    selected_recs = sample_judge_cohort(ctx['subset'], seed=seed)
    anatomy = read_json(ROOT / 'configs' / 'anatomical_leads.json')
    cases_by_id = {c['ecg_id']: c for c in ctx['cohort']}
    morph_by_id = ctx['inputs_by_backbone']['xresnet1d101'][1]
    trajectories = state['trajectories']

    rng = np.random.default_rng(seed + 1000)

    # Counterbalanced within-case order randomization across 5 rounds:
    # For each matchup, 50 cases have 3 rounds A=G7 & 2 rounds B=G7, and 50 cases have 2 rounds A=G7 & 3 rounds B=G7,
    # guaranteeing exact 250/250 A/B balance globally and both-direction evaluation for every single patient!
    all_pairs = []
    for matchup_name, rk_treat, rk_comp, lbl_treat, lbl_comp in MATCHUPS:
        three_a_flags = np.array([True] * 50 + [False] * 50)
        rng.shuffle(three_a_flags)
        for case_idx, rec in enumerate(selected_recs):
            ecg_id = int(rec['ecg_id'])
            case = cases_by_id[ecg_id]
            gold_leads = sorted(external_leads(case['scp_diagnostic_codes'], anatomy))
            truth_block = {
                'gold_superclasses': list(case['gold_diagnoses']),
                'gold_scp_diagnostic_codes': case['scp_diagnostic_codes'],
                'gold_anatomical_leads': gold_leads,
                'reference_physician_report': case['reference_report'],
                'measured_500hz': _objective_500hz_truth(morph_by_id[ecg_id]),
            }
            rep_treat = _anonymize_report(trajectories[rk_treat, ecg_id]['report'])
            rep_comp = _anonymize_report(trajectories[rk_comp, ecg_id]['report'])

            n_a = 3 if three_a_flags[case_idx] else 2
            a_is_treat = [True] * n_a + [False] * (NUM_ROUNDS - n_a)
            rng.shuffle(a_is_treat)

            for r_idx in range(NUM_ROUNDS):
                if a_is_treat[r_idx]:
                    rep_a, rep_b = rep_treat, rep_comp
                    grp_a, grp_b = lbl_treat, lbl_comp
                else:
                    rep_a, rep_b = rep_comp, rep_treat
                    grp_a, grp_b = lbl_comp, lbl_treat

                all_pairs.append({
                    'ecg_id': ecg_id,
                    'stratum': rec['stratum'],
                    'disease_count': case['disease_count'],
                    'localized': case['localized'],
                    'matchup': matchup_name,
                    'round_idx': r_idx,
                    'report_a_group': grp_a,
                    'report_b_group': grp_b,
                    'reference_truth': truth_block,
                    'report_a': rep_a,
                    'report_b': rep_b,
                })

    assert len(all_pairs) == 1000

    # Shuffle within each matchup and interleave evenly across 10 shards (50 G7_vs_G2 + 50 G7_vs_G3 per shard),
    # then shuffle within each shard so position/order reveals zero matchup information.
    by_matchup = {m[0]: [p for p in all_pairs if p['matchup'] == m[0]] for m in MATCHUPS}
    for m_list in by_matchup.values():
        rng.shuffle(m_list)

    shards_raw = [[] for _ in range(NUM_SHARDS)]
    for m_list in by_matchup.values():
        for idx, pair in enumerate(m_list):
            shards_raw[idx % NUM_SHARDS].append(pair)

    blind_key_entries = []
    manifest_shards = []
    pair_counter = 0

    for shard_idx in range(NUM_SHARDS):
        bucket = shards_raw[shard_idx]
        rng.shuffle(bucket)
        assert len(bucket) == 100

        shard_id = f'judge_shard{shard_idx}'
        shard_path = judge_shards_dir / f'{shard_id}.json'
        out_path = judge_outputs_dir / f'{shard_id}.jsonl'

        blinded_items = []
        for entry in bucket:
            pair_counter += 1
            pair_id = f'J{pair_counter:04d}'
            item_payload = {
                'pair_id': pair_id,
                'ecg_id': entry['ecg_id'],
                'reference_truth': entry['reference_truth'],
                'report_a': entry['report_a'],
                'report_b': entry['report_b'],
            }
            item_sha = sha256(json.dumps(item_payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            item_payload['item_sha256'] = item_sha
            blinded_items.append(item_payload)

            blind_key_entries.append({
                'pair_id': pair_id,
                'shard_id': shard_id,
                'ecg_id': entry['ecg_id'],
                'stratum': entry['stratum'],
                'disease_count': entry['disease_count'],
                'localized': entry['localized'],
                'matchup': entry['matchup'],
                'round_idx': entry['round_idx'],
                'report_a_group': entry['report_a_group'],
                'report_b_group': entry['report_b_group'],
                'item_sha256': item_sha,
            })

        shard_doc = {
            'shard_id': shard_id,
            'shard_index': shard_idx,
            'num_shards': NUM_SHARDS,
            'count': len(blinded_items),
            'protocol_sha256': digest,
            'rubric': JUDGE_RUBRIC,
            'output_path': str(out_path.relative_to(ROOT)) if out_path.is_relative_to(ROOT) else str(out_path),
            'output_format_hint': (
                'Write exactly one JSON object per line to output_path: '
                '{"pair_id": "J0001", "clinical_accuracy": "A"|"B"|"tie", '
                '"lead_traceability": "A"|"B"|"tie", "logical_consistency": "A"|"B"|"tie", '
                '"overall": "A"|"B"|"tie", "rationale": "1 concise sentence"}.'
            ),
            'items': blinded_items,
        }
        write_json(shard_path, shard_doc)
        manifest_shards.append({
            'shard_id': shard_id,
            'count': len(blinded_items),
            'shard_file': str(shard_path.relative_to(ROOT)) if shard_path.is_relative_to(ROOT) else str(shard_path),
            'output_file': str(out_path.relative_to(ROOT)) if out_path.is_relative_to(ROOT) else str(out_path),
            'shard_sha256': file_hash(shard_path),
        })

    # Verify strict 50/50 A/B balance per matchup.
    balance_summary = {}
    for m_name, _, _, _, _ in MATCHUPS:
        m_entries = [e for e in blind_key_entries if e['matchup'] == m_name]
        a_g7 = sum(e['report_a_group'] == 'G7' for e in m_entries)
        b_g7 = sum(e['report_b_group'] == 'G7' for e in m_entries)
        assert a_g7 == 250 and b_g7 == 250, f'Expected 250/250 balance for {m_name}, got {a_g7}/{b_g7}'
        balance_summary[m_name] = {'total_pairs': len(m_entries), 'g7_as_A': a_g7, 'g7_as_B': b_g7}

    blind_key_doc = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'protocol_sha256': digest,
        'subset_sha256': ctx['subset_sha256'],
        'seed': seed,
        'cohort_n': len(selected_recs),
        'quotas': JUDGE_QUOTAS,
        'stratum_counts': dict(Counter(r['stratum'] for r in selected_recs)),
        'cohort_ecg_ids': [int(r['ecg_id']) for r in selected_recs],
        'num_rounds': NUM_ROUNDS,
        'total_pairs': len(blind_key_entries),
        'order_balance': balance_summary,
        'g7_final_verified_count': sum(
            trajectories['xresnet_G7', int(r['ecg_id'])]['verified'] is True for r in selected_recs
        ),
        'shards': manifest_shards,
        'pairs': blind_key_entries,
    }
    write_json(judge_shards_dir / 'blind_key.json', blind_key_doc)
    return blind_key_doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outputs-dir', type=Path, default=DEFAULT_OUTPUTS_DIR)
    parser.add_argument('--judge-shards-dir', type=Path, default=DEFAULT_JUDGE_SHARDS_DIR)
    parser.add_argument('--judge-outputs-dir', type=Path, default=DEFAULT_JUDGE_OUTPUTS_DIR)
    parser.add_argument('--seed', type=int, default=JUDGE_SEED)
    args = parser.parse_args()

    key = prepare_judge_shards(args.outputs_dir, args.judge_shards_dir, args.judge_outputs_dir, seed=args.seed)
    print(f"Prepared {len(key['shards'])} blinded judge shards ({key['total_pairs']} pairs across "
          f"{key['cohort_n']} distinct patients) in {args.judge_shards_dir}")
    print(f"  Strata: {key['stratum_counts']}")
    print(f"  Order balance: {key['order_balance']}")
    print(f"  G7 verified in cohort: {key['g7_final_verified_count']}/{key['cohort_n']}")
    print(f"  Blind key saved to: {args.judge_shards_dir / 'blind_key.json'}")


if __name__ == '__main__':
    main()
