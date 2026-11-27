"""Verify, generate repair shards, and evaluate Gemini 4 Hydrogen (Low) ECG reports.

Modes:
  --mode check-round0 : Validate round-0 JSONL outputs with parse_report() & verify_report(),
                        print per-group schema & first-pass rates, and export repair_round1.json.
  --mode check-round1 : Validate round-0 + repair_round1 outputs and export repair_round2.json.
  --mode check-round2 : Validate round-0 + round-1 + round-2 outputs and report final readiness.
  --mode evaluate     : Compute full Table III (G1-G7, N=250, Bootstrap 95% CI, subgroups,
                        MPS xlm-roberta-large BERTScore), Table IV (cross-backbone XResNet1d101
                        vs Inception1D + cross-model Gemini 4 Hydrogen Low vs DeepSeek-V4.1-Flash),
                        and Fig. 4 Sweep A (k=0,1,3,5), exporting .json/.csv/.tex artifacts.

Strictly preserves locked src/generator.py, src/verifier.py, src/morph_probe.py,
and src/report_evaluator.py semantics without making any external paid API calls.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.causal_ablation import file_hash
from src.dataset import CACHE_DIR, ROOT, SUPERCLASSES
from src.generator import SYSTEM, build_evidence, parse_report
from src.phase3 import cohort_metrics, load_inputs, protocol, read_json, verifier_counts, write_json
from src.phase3_metrics import bootstrap, score_texts, stratified_indices
from src.verifier import verify_report

SUBSET_250_PATH = CACHE_DIR / 'fold10_stratified_250.json'
DEFAULT_SHARDS_DIR = CACHE_DIR / 'hydrogen_shards'
DEFAULT_OUTPUTS_DIR = CACHE_DIR / 'hydrogen_outputs'
DEFAULT_RESULTS_DIR = ROOT / 'results'
DEEPSEEK_UNBIASED_PATH = ROOT / 'results' / 'table4_deepseek_unbiased.json'
MODEL_IDENTITY = 'gemini-4-hydrogen-low'
MODEL_DISPLAY_NAME = 'Gemini 4 Hydrogen (Low)'

# Primary round-0 generated targets (11 run_keys, 55 shards total)
PRIMARY_SPECS = (
    # run_key, experiment, backbone, group_label, proto_group, k, case_prefix, verify, diagnosis_only
    ('xresnet_G1', 'table3_xresnet', 'xresnet1d101', 'G1', 'G1', 0, 'xresnet1d101', False, False),
    ('xresnet_G2', 'table3_xresnet', 'xresnet1d101', 'G2', 'G2', 0, 'xresnet1d101', False, False),
    ('xresnet_G3', 'table3_xresnet', 'xresnet1d101', 'G3', 'G3', 3, 'xresnet1d101', False, False),
    ('xresnet_G4', 'table3_xresnet', 'xresnet1d101', 'G4', 'G4', 3, 'xresnet1d101', True, True),
    ('xresnet_G5', 'table3_xresnet', 'xresnet1d101', 'G5', 'G5', 0, 'xresnet1d101', True, False),
    ('xresnet_G6', 'table3_xresnet', 'xresnet1d101', 'G6', 'G6', 3, 'xresnet1d101', False, False),
    ('inception_G1', 'table4_inception', 'inception1d', 'G1', 'G1', 0, 'inception1d', False, False),
    ('inception_G2', 'table4_inception', 'inception1d', 'G2', 'G2', 0, 'inception1d', False, False),
    ('inception_G6', 'table4_inception', 'inception1d', 'G6', 'G6', 3, 'inception1d', False, False),
    ('sweep_k1', 'fig4_sweep_a', 'xresnet1d101', 'G7_k1', 'G7', 1, 'fig4:k1', True, False),
    ('sweep_k5', 'fig4_sweep_a', 'xresnet1d101', 'G7_k5', 'G7', 5, 'fig4:k5', True, False),
)

# All logical evaluation targets (13 run_keys: 11 primary + 2 paired G7 targets reusing G6 round 0)
TARGET_SPECS = (
    *PRIMARY_SPECS[:6],
    ('xresnet_G7', 'table3_xresnet', 'xresnet1d101', 'G7', 'G7', 3, 'xresnet1d101', True, False),
    *PRIMARY_SPECS[6:9],
    ('inception_G7', 'table4_inception', 'inception1d', 'G7', 'G7', 3, 'inception1d', True, False),
    *PRIMARY_SPECS[9:],
)

TARGET_BY_KEY = {spec[0]: spec for spec in TARGET_SPECS}
PAIRED_SOURCE = {'xresnet_G7': 'xresnet_G6', 'inception_G7': 'inception_G6'}
TABLE3_GROUPS = ('G1', 'G2', 'G3', 'G4', 'G5', 'G6', 'G7')
INCEPTION_GROUPS = ('G1', 'G2', 'G6', 'G7')
SWEEP_KEYS = ('k0', 'k1', 'k3', 'k5')


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def _messages_sha256(messages):
    return sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()


def _base_messages_and_hash(evidence):
    messages = [
        {'role': 'system', 'content': SYSTEM},
        {'role': 'user', 'content': json.dumps(evidence, ensure_ascii=False, separators=(',', ':'))},
    ]
    return messages, _messages_sha256(messages)


def _repair_messages(prev_messages, prev_report, issues):
    """Exact multi-turn repair prompt matching src/generator.py lines 330-332."""
    hints = list(dict.fromkeys(item['repair'] for item in issues))
    return prev_messages + [
        {'role': 'assistant', 'content': json.dumps(prev_report, ensure_ascii=False)},
        {'role': 'user', 'content': 'Return the corrected full JSON object. ' + ' '.join(hints)},
    ]


def _infer_run_key(entry, filename_stem):
    rk = entry.get('run_key')
    if rk in TARGET_BY_KEY:
        return rk
    backbone = entry.get('backbone')
    group = entry.get('group')
    k_val = entry.get('k')
    if backbone == 'xresnet1d101':
        if group in {'G1', 'G2', 'G3', 'G4', 'G5', 'G6'}:
            return f'xresnet_{group}'
        if group == 'G7_k1' or (group == 'G7' and k_val == 1):
            return 'sweep_k1'
        if group == 'G7_k5' or (group == 'G7' and k_val == 5):
            return 'sweep_k5'
        if group == 'G7':
            return 'xresnet_G7'
    if backbone == 'inception1d' and group in {'G1', 'G2', 'G6', 'G7'}:
        return f'inception_{group}'
    for candidate in sorted(TARGET_BY_KEY, key=len, reverse=True):
        if filename_stem == candidate or filename_stem.startswith(candidate + '_'):
            return candidate
    raise ValueError(f'Cannot infer run_key from entry ({backbone}, {group}, k={k_val}) or file {filename_stem}')


def _parse_entry_report(entry):
    """Validate report payload strictly via src.generator.parse_report()."""
    if 'raw' in entry and isinstance(entry['raw'], str):
        raw_text = entry['raw']
    elif 'report' in entry:
        val = entry['report']
        if isinstance(val, str):
            raw_text = val
        elif isinstance(val, dict):
            raw_text = json.dumps(val, ensure_ascii=False, allow_nan=False)
        else:
            return None, None, f'Invalid report field type: {type(val).__name__}'
    else:
        return None, None, 'Missing both raw and report fields'

    try:
        parsed = parse_report(raw_text)
        return parsed, raw_text, None
    except (ValueError, TypeError, OverflowError, json.JSONDecodeError) as error:
        return None, raw_text, str(error)


def _read_jsonl_records(paths):
    """Read worker JSONL outputs into a list of normalized observations."""
    observations = []
    line_errors = []
    for path in sorted(paths):
        with path.open('r', encoding='utf-8') as handle:
            for lineno, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    entry = json.loads(stripped, object_pairs_hook=_unique_object)
                except (ValueError, json.JSONDecodeError) as error:
                    line_errors.append({'file': str(path), 'line': lineno, 'error': str(error)})
                    continue
                if not isinstance(entry, dict) or 'ecg_id' not in entry:
                    line_errors.append({'file': str(path), 'line': lineno, 'error': 'Line must be a JSON object with ecg_id'})
                    continue
                try:
                    run_key = _infer_run_key(entry, path.stem)
                    ecg_id = int(entry['ecg_id'])
                except (ValueError, TypeError) as error:
                    line_errors.append({'file': str(path), 'line': lineno, 'error': str(error)})
                    continue
                report, raw_text, schema_error = _parse_entry_report(entry)
                observations.append({
                    'run_key': run_key,
                    'ecg_id': ecg_id,
                    'revision': entry.get('revision'),
                    'repair_kind': entry.get('repair_kind'),
                    'prompt_sha256': entry.get('prompt_sha256'),
                    'repair_prompt_sha256': entry.get('repair_prompt_sha256'),
                    'report': report,
                    'raw': raw_text,
                    'schema_error': schema_error,
                    'source_file': path.name,
                    'line': lineno,
                })
    return observations, line_errors


def _index_observations(observations):
    """Group observations by (run_key, ecg_id), preserving attempt order."""
    by_key = {}
    for obs in observations:
        by_key.setdefault((obs['run_key'], obs['ecg_id']), []).append(obs)
    return by_key


def _pick_latest(attempts):
    """Pick the latest valid attempt if any, otherwise the latest failed attempt."""
    if not attempts:
        return None
    valid = [a for a in attempts if a['report'] is not None]
    return valid[-1] if valid else attempts[-1]


def _load_context(subset_path=SUBSET_250_PATH):
    digest = protocol()
    subset = read_json(subset_path)
    subset_records = subset['records']
    ids = [int(rec['ecg_id']) for rec in subset_records]
    strata_by_id = {int(rec['ecg_id']): rec['stratum'] for rec in subset_records}

    inputs_by_backbone = {
        'xresnet1d101': load_inputs('xresnet1d101'),
        'inception1d': load_inputs('inception1d'),
    }
    cases_by_backbone = {
        bb: {c['ecg_id']: c for c in data[0]}
        for bb, data in inputs_by_backbone.items()
    }
    cohort = [cases_by_backbone['xresnet1d101'][ecg_id] for ecg_id in ids]

    evidence_map = {}
    base_messages_map = {}
    prompt_hash_map = {}

    for run_key, _, backbone, _, proto_group, k_val, _, _, _ in TARGET_SPECS:
        _, morph, baseline, trace, thresholds, _ = inputs_by_backbone[backbone]
        rag_k_arg = k_val if k_val > 0 else 3
        for ecg_id in ids:
            ev = build_evidence(proto_group, baseline[ecg_id], trace[ecg_id], morph[ecg_id], thresholds, rag_k=rag_k_arg)
            msgs, ph = _base_messages_and_hash(ev)
            evidence_map[run_key, ecg_id] = ev
            base_messages_map[run_key, ecg_id] = msgs
            prompt_hash_map[run_key, ecg_id] = ph

    # Assert paired G6/G7 prompt hashes are identical for every case.
    for g7_key, g6_key in PAIRED_SOURCE.items():
        for ecg_id in ids:
            if prompt_hash_map[g7_key, ecg_id] != prompt_hash_map[g6_key, ecg_id]:
                raise ValueError(f'Prompt hash divergence between {g6_key} and {g7_key} for ECG {ecg_id}')

    return {
        'protocol_sha256': digest,
        'subset': subset,
        'subset_sha256': file_hash(subset_path),
        'ids': ids,
        'strata_by_id': strata_by_id,
        'cohort': cohort,
        'inputs_by_backbone': inputs_by_backbone,
        'evidence_map': evidence_map,
        'base_messages_map': base_messages_map,
        'prompt_hash_map': prompt_hash_map,
    }


def _load_round_files(outputs_dir, max_round):
    outputs_dir = Path(outputs_dir)
    all_jsonl = sorted(outputs_dir.glob('*.jsonl')) if outputs_dir.exists() else []
    r0_paths = [p for p in all_jsonl if not p.name.startswith('repair_round')]
    r1_paths = [p for p in all_jsonl if p.name.startswith('repair_round1')] if max_round >= 1 else []
    r2_paths = [p for p in all_jsonl if p.name.startswith('repair_round2')] if max_round >= 2 else []

    r0_obs, r0_err = _read_jsonl_records(r0_paths)
    r1_obs, r1_err = _read_jsonl_records(r1_paths)
    r2_obs, r2_err = _read_jsonl_records(r2_paths)
    return (
        _index_observations(r0_obs),
        _index_observations(r1_obs),
        _index_observations(r2_obs),
        {'round0': r0_err, 'round1': r1_err, 'round2': r2_err},
        {'round0': [p.name for p in r0_paths], 'round1': [p.name for p in r1_paths], 'round2': [p.name for p in r2_paths]},
    )


def _check_prompt_hash(obs, expected_base_hash, expected_repair_hash=None):
    observed = obs.get('prompt_sha256')
    observed_rep = obs.get('repair_prompt_sha256')
    allowed = {expected_base_hash}
    if expected_repair_hash is not None:
        allowed.add(expected_repair_hash)
    if observed is not None and observed not in allowed:
        return f'prompt_sha256 mismatch: got {observed}, expected one of {sorted(allowed)}'
    if observed_rep is not None and expected_repair_hash is not None and observed_rep != expected_repair_hash:
        return f'repair_prompt_sha256 mismatch: got {observed_rep}, expected {expected_repair_hash}'
    return None


def assemble_state(ctx, outputs_dir, max_round):
    """Assemble per-(target, ecg_id) trajectories up to max_round and build next-round repair items."""
    r0_idx, r1_idx, r2_idx, line_errors, files_loaded = _load_round_files(outputs_dir, max_round)
    ids = ctx['ids']
    hash_mismatches = []

    # Step 1: Resolve Revision 0 for all 11 primary run_keys (including any schema retries from later rounds).
    primary_r0 = {}
    for run_key, _, _, _, _, _, _, _, _ in PRIMARY_SPECS:
        for ecg_id in ids:
            expected_ph = ctx['prompt_hash_map'][run_key, ecg_id]
            r0_attempts = list(r0_idx.get((run_key, ecg_id), []))
            r0_had_valid = any(a['report'] is not None for a in r0_attempts)
            # Attach revision-0 schema retries if present in repair rounds.
            if max_round >= 1:
                if not TARGET_BY_KEY[run_key][7] or not r0_had_valid:
                    r1_retries = [
                        a for a in r1_idx.get((run_key, ecg_id), [])
                        if a.get('revision') in (None, 0) or a.get('repair_kind') == 'schema_retry'
                    ]
                else:
                    r1_retries = [
                        a for a in r1_idx.get((run_key, ecg_id), [])
                        if a.get('revision') == 0 or a.get('repair_kind') == 'schema_retry'
                    ]
                r0_attempts.extend(r1_retries)
            if max_round >= 2:
                r0_had_valid_after_r1 = any(a['report'] is not None for a in r0_attempts)
                if not TARGET_BY_KEY[run_key][7] or not r0_had_valid_after_r1:
                    r2_retries = [
                        a for a in r2_idx.get((run_key, ecg_id), [])
                        if a.get('revision') in (None, 0) or a.get('repair_kind') == 'schema_retry'
                    ]
                else:
                    r2_retries = [
                        a for a in r2_idx.get((run_key, ecg_id), [])
                        if a.get('revision') == 0 or a.get('repair_kind') == 'schema_retry'
                    ]
                r0_attempts.extend(r2_retries)

            for att in r0_attempts:
                err = _check_prompt_hash(att, expected_ph)
                if err:
                    hash_mismatches.append({'run_key': run_key, 'ecg_id': ecg_id, 'file': att['source_file'], 'error': err})

            picked = _pick_latest(r0_attempts)
            primary_r0[run_key, ecg_id] = {
                'missing': picked is None,
                'report': picked['report'] if picked else None,
                'schema_error': picked['schema_error'] if picked else None,
                'attempts': r0_attempts,
                'resolved_in_round': (
                    0 if any(a['report'] is not None for a in r0_idx.get((run_key, ecg_id), []))
                    else (1 if max_round >= 1 and picked and picked['report'] is not None and picked in r1_idx.get((run_key, ecg_id), [])
                          else (2 if max_round >= 2 and picked and picked['report'] is not None else None))
                ),
            }

    # Step 2: Build full trajectories across all 13 targets and collect pending repair items for round (max_round + 1).
    trajectories = {}
    pending_repairs = []

    for run_key, experiment, backbone, group_label, proto_group, k_val, case_prefix, verify, diag_only in TARGET_SPECS:
        base_key = PAIRED_SOURCE.get(run_key, run_key)
        is_paired_g7 = run_key in PAIRED_SOURCE

        for ecg_id in ids:
            ev = ctx['evidence_map'][run_key, ecg_id]
            base_msgs = ctx['base_messages_map'][run_key, ecg_id]
            base_ph = ctx['prompt_hash_map'][run_key, ecg_id]
            r0 = primary_r0[base_key, ecg_id]
            case_key = f'{case_prefix}:{ecg_id}'

            r0_report = r0['report']
            r0_issues = verify_report(r0_report, ev, diagnosis_only=diag_only) if (r0_report is not None and verify) else []
            rounds = [{
                'revision': 0,
                'report': r0_report,
                'violations': r0_issues,
                'schema_error': r0['schema_error'],
                'paired_reuse': is_paired_g7,
                'attempts': len(r0['attempts']),
            }]

            final_report = r0_report
            status = 'missing' if r0['missing'] else ('schema_error' if r0_report is None else 'ok')

            if r0_report is None:
                # Only emit schema_retry on the primary key itself (avoid duplicating G6 schema_retry under G7).
                if not r0['missing'] and not is_paired_g7:
                    pending_repairs.append({
                        'ecg_id': ecg_id,
                        'group': group_label,
                        'protocol_group': proto_group,
                        'backbone': backbone,
                        'k': k_val,
                        'experiment': experiment,
                        'run_key': run_key,
                        'case_key': case_key,
                        'stratum': ctx['strata_by_id'][ecg_id],
                        'revision': 0,
                        'repair_kind': 'schema_retry',
                        'previous_schema_error': r0['schema_error'],
                        'violations': [],
                        'prompt_sha256': base_ph,
                        'repair_prompt_sha256': base_ph,
                        'messages': base_msgs,
                    })
            elif verify and r0_issues:
                # Needs revision 1 repair.
                msgs_r1 = _repair_messages(base_msgs, r0_report, r0_issues)
                ph_r1 = _messages_sha256(msgs_r1)
                r1_candidates = []
                if max_round >= 1:
                    r1_candidates = [
                        a for a in r1_idx.get((run_key, ecg_id), [])
                        if a not in r0['attempts'] and a.get('revision') in (None, 1) and a.get('repair_kind') != 'schema_retry'
                    ]
                    if not r1_candidates:
                        # Also allow schema_retry explicitly targeting revision 1
                        r1_candidates = [
                            a for a in r1_idx.get((run_key, ecg_id), [])
                            if a not in r0['attempts'] and a.get('revision') == 1
                        ]
                if max_round >= 2 and not any(a['report'] is not None for a in r1_candidates):
                    # Check if revision 1 was delivered in round 2 (e.g., after round-0 schema retry or r1 schema retry).
                    r1_from_r2 = [a for a in r2_idx.get((run_key, ecg_id), []) if a.get('revision') == 1]
                    r1_candidates = r1_candidates + r1_from_r2

                for att in r1_candidates:
                    err = _check_prompt_hash(att, base_ph, ph_r1)
                    if err:
                        hash_mismatches.append({'run_key': run_key, 'ecg_id': ecg_id, 'file': att['source_file'], 'error': err})

                picked_r1 = _pick_latest(r1_candidates)
                if picked_r1 is None:
                    status = 'needs_repair_r1'
                    pending_repairs.append({
                        'ecg_id': ecg_id,
                        'group': group_label,
                        'protocol_group': proto_group,
                        'backbone': backbone,
                        'k': k_val,
                        'experiment': experiment,
                        'run_key': run_key,
                        'case_key': case_key,
                        'stratum': ctx['strata_by_id'][ecg_id],
                        'revision': 1,
                        'repair_kind': 'verifier_repair',
                        'previous_schema_error': None,
                        'violations': r0_issues,
                        'prompt_sha256': base_ph,
                        'repair_prompt_sha256': ph_r1,
                        'messages': msgs_r1,
                    })
                elif picked_r1['report'] is None:
                    rounds.append({
                        'revision': 1,
                        'report': None,
                        'violations': [],
                        'schema_error': picked_r1['schema_error'],
                        'paired_reuse': False,
                        'attempts': len(r1_candidates),
                    })
                    final_report = None
                    status = 'schema_error_r1'
                    pending_repairs.append({
                        'ecg_id': ecg_id,
                        'group': group_label,
                        'protocol_group': proto_group,
                        'backbone': backbone,
                        'k': k_val,
                        'experiment': experiment,
                        'run_key': run_key,
                        'case_key': case_key,
                        'stratum': ctx['strata_by_id'][ecg_id],
                        'revision': 1,
                        'repair_kind': 'schema_retry',
                        'previous_schema_error': picked_r1['schema_error'],
                        'violations': r0_issues,
                        'prompt_sha256': base_ph,
                        'repair_prompt_sha256': ph_r1,
                        'messages': msgs_r1,
                    })
                else:
                    r1_report = picked_r1['report']
                    r1_issues = verify_report(r1_report, ev, diagnosis_only=diag_only)
                    rounds.append({
                        'revision': 1,
                        'report': r1_report,
                        'violations': r1_issues,
                        'schema_error': None,
                        'paired_reuse': False,
                        'attempts': len(r1_candidates),
                    })
                    final_report = r1_report
                    if not r1_issues:
                        status = 'ok'
                    else:
                        # Needs revision 2 repair (final allowed clinical repair round).
                        msgs_r2 = _repair_messages(msgs_r1, r1_report, r1_issues)
                        ph_r2 = _messages_sha256(msgs_r2)
                        r2_candidates = []
                        if max_round >= 2:
                            r2_candidates = [
                                a for a in r2_idx.get((run_key, ecg_id), [])
                                if a.get('revision') in (None, 2)
                            ]
                        for att in r2_candidates:
                            err = _check_prompt_hash(att, base_ph, ph_r2)
                            if err:
                                hash_mismatches.append({'run_key': run_key, 'ecg_id': ecg_id, 'file': att['source_file'], 'error': err})
                        picked_r2 = _pick_latest(r2_candidates)
                        if picked_r2 is None:
                            status = 'needs_repair_r2'
                            pending_repairs.append({
                                'ecg_id': ecg_id,
                                'group': group_label,
                                'protocol_group': proto_group,
                                'backbone': backbone,
                                'k': k_val,
                                'experiment': experiment,
                                'run_key': run_key,
                                'case_key': case_key,
                                'stratum': ctx['strata_by_id'][ecg_id],
                                'revision': 2,
                                'repair_kind': 'verifier_repair',
                                'previous_schema_error': None,
                                'violations': r1_issues,
                                'prompt_sha256': base_ph,
                                'repair_prompt_sha256': ph_r2,
                                'messages': msgs_r2,
                            })
                        elif picked_r2['report'] is None:
                            rounds.append({
                                'revision': 2,
                                'report': None,
                                'violations': [],
                                'schema_error': picked_r2['schema_error'],
                                'paired_reuse': False,
                                'attempts': len(r2_candidates),
                            })
                            final_report = None
                            status = 'schema_error_r2'
                            pending_repairs.append({
                                'ecg_id': ecg_id,
                                'group': group_label,
                                'protocol_group': proto_group,
                                'backbone': backbone,
                                'k': k_val,
                                'experiment': experiment,
                                'run_key': run_key,
                                'case_key': case_key,
                                'stratum': ctx['strata_by_id'][ecg_id],
                                'revision': 2,
                                'repair_kind': 'schema_retry',
                                'previous_schema_error': picked_r2['schema_error'],
                                'violations': r1_issues,
                                'prompt_sha256': base_ph,
                                'repair_prompt_sha256': ph_r2,
                                'messages': msgs_r2,
                            })
                        else:
                            r2_report = picked_r2['report']
                            r2_issues = verify_report(r2_report, ev, diagnosis_only=diag_only)
                            rounds.append({
                                'revision': 2,
                                'report': r2_report,
                                'violations': r2_issues,
                                'schema_error': None,
                                'paired_reuse': False,
                                'attempts': len(r2_candidates),
                            })
                            final_report = r2_report
                            status = 'ok' if not r2_issues else 'max_repairs_reached'

            verified_flag = (final_report is not None and not rounds[-1]['violations']) if verify else None
            trajectories[run_key, ecg_id] = {
                'report': final_report,
                'rounds': rounds,
                'verification_enabled': verify,
                'prompt_sha256': base_ph,
                'case_key': case_key,
                'group': group_label,
                'client_identity': MODEL_IDENTITY,
                'verified': verified_flag,
                'status': status,
            }

    return {
        'trajectories': trajectories,
        'pending_repairs': pending_repairs,
        'line_errors': line_errors,
        'hash_mismatches': hash_mismatches,
        'files_loaded': files_loaded,
    }


def _summarize_check(ctx, state, max_round):
    ids = ctx['ids']
    trajectories = state['trajectories']
    summary_by_key = {}
    for spec in TARGET_SPECS:
        run_key, experiment, backbone, group_label, _, k_val, _, verify, _ = spec
        items = [trajectories[run_key, ecg_id] for ecg_id in ids]
        n_expected = len(ids)
        n_missing = sum(item['status'] == 'missing' for item in items)
        n_loaded = n_expected - n_missing
        n_r0_valid = sum(item['rounds'][0]['report'] is not None for item in items)
        n_final_valid = sum(item['report'] is not None for item in items)
        entry = {
            'run_key': run_key,
            'experiment': experiment,
            'backbone': backbone,
            'group': group_label,
            'k': k_val,
            'verification_enabled': verify,
            'expected': n_expected,
            'loaded': n_loaded,
            'missing': n_missing,
            'r0_schema_valid': n_r0_valid,
            'r0_schema_valid_rate': n_r0_valid / n_loaded if n_loaded else None,
            'final_schema_valid': n_final_valid,
            'final_schema_valid_rate': n_final_valid / n_loaded if n_loaded else None,
            'status_counts': dict(Counter(item['status'] for item in items)),
        }
        if verify:
            r0_valid_items = [item for item in items if item['rounds'][0]['report'] is not None]
            n_v = len(r0_valid_items)
            first_pass = sum(not item['rounds'][0]['violations'] for item in r0_valid_items)
            triggered = n_v - first_pass
            final_pass = sum(item['verified'] is True for item in r0_valid_items)
            v_types = Counter(v['type'] for item in r0_valid_items for v in item['rounds'][0]['violations'])
            entry['verification'] = {
                'evaluated': n_v,
                'first_pass': first_pass,
                'first_pass_rate': first_pass / n_v if n_v else None,
                'triggered': triggered,
                'trigger_rate': triggered / n_v if n_v else None,
                'final_pass': final_pass,
                'final_pass_rate': final_pass / n_v if n_v else None,
                'repair_rounds_used': sum(len(item['rounds']) - 1 for item in r0_valid_items),
                'initial_violation_types': dict(v_types),
            }
        summary_by_key[run_key] = entry

    return {
        'checked_at_utc': datetime.now(timezone.utc).isoformat(),
        'round': max_round,
        'protocol_sha256': ctx['protocol_sha256'],
        'subset_sha256': ctx['subset_sha256'],
        'files_loaded': state['files_loaded'],
        'line_errors': state['line_errors'],
        'hash_mismatches': state['hash_mismatches'],
        'groups': summary_by_key,
        'pending_repair_count': len(state['pending_repairs']),
        'pending_repairs_by_run_key': dict(Counter(item['run_key'] for item in state['pending_repairs'])),
        'pending_repairs_by_kind': dict(Counter(item['repair_kind'] for item in state['pending_repairs'])),
    }


def _export_repair_shard(shards_dir, outputs_dir, next_round, items, ctx):
    repair_path = Path(shards_dir) / f'repair_round{next_round}.json'
    out_jsonl = Path(outputs_dir) / f'repair_round{next_round}.jsonl'
    payload = {
        'shard_id': f'repair_round{next_round}',
        'repair_round': next_round,
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'protocol_sha256': ctx['protocol_sha256'],
        'subset_sha256': ctx['subset_sha256'],
        'count': len(items),
        'counts_by_run_key': dict(Counter(item['run_key'] for item in items)),
        'counts_by_kind': dict(Counter(item['repair_kind'] for item in items)),
        'output_path': str(out_jsonl.relative_to(ROOT)) if out_jsonl.is_relative_to(ROOT) else str(out_jsonl),
        'output_format_hint': (
            'Write one JSON object per line to output_path with keys: '
            '{"ecg_id": int, "group": str, "backbone": str, "k": int, "run_key": str, '
            '"revision": int, "repair_kind": str, "prompt_sha256": str, "repair_prompt_sha256": str, '
            '"report": <corrected strict 6-key JSON object>}.'
        ),
        'items': items,
    }
    write_json(repair_path, payload)
    return repair_path


def run_check_mode(ctx, shards_dir, outputs_dir, max_round, *, allow_partial=False):
    state = assemble_state(ctx, outputs_dir, max_round)
    summary = _summarize_check(ctx, state, max_round)

    repair_path = None
    if max_round in (0, 1):
        repair_path = _export_repair_shard(shards_dir, outputs_dir, max_round + 1, state['pending_repairs'], ctx)
        summary['exported_repair_shard'] = str(repair_path)

    summary_path = Path(outputs_dir) / f'check_round{max_round}_summary.json'
    write_json(summary_path, summary)

    print(f'=== Hydrogen Check (round={max_round}) ===')
    print(f"{'Target':<14} {'Loaded':>8} {'R0Valid':>9} {'FinalVal':>9} {'1stPass':>9} {'Trigger':>9} {'FinalPass':>10}")
    for spec in TARGET_SPECS:
        rk = spec[0]
        g = summary['groups'][rk]
        v = g.get('verification')
        fmt_pct = lambda x: f'{x * 100:6.2f}%' if x is not None else '    -- '
        print(
            f"{rk:<14} {g['loaded']:>3}/{g['expected']:<4} "
            f"{fmt_pct(g['r0_schema_valid_rate']):>9} {fmt_pct(g['final_schema_valid_rate']):>9} "
            f"{fmt_pct(v['first_pass_rate']) if v else '      -- ':>9} "
            f"{fmt_pct(v['trigger_rate']) if v else '      -- ':>9} "
            f"{fmt_pct(v['final_pass_rate']) if v else '      -- ':>10}"
        )
    print(f"Pending repairs: {summary['pending_repair_count']} "
          f"(by_kind={summary['pending_repairs_by_kind']}, by_run_key={summary['pending_repairs_by_run_key']})")
    if repair_path is not None:
        print(f'Exported repair shard: {repair_path}')
    if state['hash_mismatches']:
        print(f"WARNING: {len(state['hash_mismatches'])} prompt_sha256 mismatches detected!")
    if any(state['line_errors'].values()):
        print(f"WARNING: JSONL line parse errors: { {k: len(v) for k, v in state['line_errors'].items() if v} }")

    missing_total = sum(g['missing'] for g in summary['groups'].values())
    if state['hash_mismatches'] or any(state['line_errors'].values()):
        raise RuntimeError('Output integrity check failed (hash mismatches or malformed JSONL lines)')
    if not allow_partial and missing_total > 0:
        raise RuntimeError(
            f'Incomplete outputs: {missing_total} missing target records across 13 targets. '
            'Pass --allow-partial to inspect partial progress.'
        )
    return summary, state


def _validate_complete_for_scope(ctx, state, target_keys):
    ids = ctx['ids']
    trajectories = state['trajectories']
    problems = []
    for rk in target_keys:
        for ecg_id in ids:
            rec = trajectories[rk, ecg_id]
            if rec['report'] is None:
                problems.append(f'{rk}:{ecg_id} status={rec["status"]}')
    # Verify exact G6/G7 pairing whenever G7 is evaluated.
    for g7_key, g6_key in PAIRED_SOURCE.items():
        if g7_key in target_keys:
            for ecg_id in ids:
                g6 = trajectories[g6_key, ecg_id]
                g7 = trajectories[g7_key, ecg_id]
                if (g6['prompt_sha256'] != g7['prompt_sha256']
                        or g6['report'] != g7['rounds'][0]['report']
                        or not g7['rounds'][0]['paired_reuse']
                        or (not g7['rounds'][0]['violations'] and len(g7['rounds']) != 1)):
                    problems.append(f'pairing mismatch {g6_key}/{g7_key}:{ecg_id}')
    if problems:
        preview = '; '.join(problems[:10])
        raise RuntimeError(f'Cannot evaluate: {len(problems)} incomplete/invalid records ({preview})')


def _compute_scores(cohort, rows, groups, *, skip_bertscore=False):
    if skip_bertscore:
        meta = {'model': 'skipped_in_test', 'pairs': len(cohort) * len(groups), 'newly_computed_pairs': 0}
        return meta, {g: np.zeros(len(cohort), dtype=float) for g in groups}
    return score_texts(cohort, rows, groups)


def _stratum_subsets(cohort, strata_by_id):
    base = stratified_indices(cohort)
    strata_names = ('NORM', 'localized_MI', 'CD', 'STTC', 'HYP', 'multimorbidity')
    for name in strata_names:
        base[f'stratum_{name}'] = np.flatnonzero([strata_by_id[c['ecg_id']] == name for c in cohort])
    return base


def _evaluate_group_suite(cohort, strata_by_id, rows, groups, morph, gates, scores_by_group, verified_groups,
                          *, g6_evidence_map=None):
    ids = [c['ecg_id'] for c in cohort]
    reports = {g: [rows[ecg_id][g]['report'] for ecg_id in ids] for g in groups}
    subgroups = {'counts': {}, 'groups': {g: {} for g in groups}}

    for sub_name, indices in _stratum_subsets(cohort, strata_by_id).items():
        subgroups['counts'][sub_name] = int(len(indices))
        sub_cases = [cohort[i] for i in indices]
        for g in groups:
            if not len(indices):
                subgroups['groups'][g][sub_name] = {'n': 0}
                continue
            metrics = cohort_metrics(sub_cases, [reports[g][i] for i in indices], morph, gates, scores_by_group[g][indices])
            if g in verified_groups:
                metrics['verification'] = verifier_counts([rows[ids[i]][g] for i in indices])
            subgroups['groups'][g][sub_name] = metrics

    per_group = {}
    for g in groups:
        entry = {**subgroups['groups'][g]['all'], 'valid_reports': len(ids)}
        if g == 'G6' and g6_evidence_map is not None:
            v_list = [verify_report(rows[ecg_id]['G6']['report'], g6_evidence_map[ecg_id], diagnosis_only=False)
                      for ecg_id in ids]
            first_pass = sum(not v for v in v_list)
            entry['verifier_audit_on_unverified_output'] = {
                'n': len(ids),
                'first_pass': first_pass,
                'first_pass_rate': first_pass / len(ids),
                'triggered': len(ids) - first_pass,
                'trigger_rate': 1 - first_pass / len(ids),
                'violation_types': dict(Counter(item['type'] for v in v_list for item in v)),
            }
        per_group[g] = entry
    return per_group, subgroups, reports


TABLE3_COLS = (
    ('clinical_macro_f1', 'Clinical F1'),
    ('external_precision', 'Lead P'),
    ('external_recall', 'Lead R'),
    ('external_f1', 'Lead F1'),
    ('external_hallucination_rate', 'Lead HR'),
    ('pure_norm_abnormal_lead_rate', 'NORM HR'),
    ('morphology_fidelity', 'Morph. F.'),
    ('bertscore_f1', 'BERT F1'),
    ('first_pass_rate', '1st Pass'),
    ('trigger_rate', 'Trigger'),
    ('final_pass_rate', 'Final Pass'),
)


def _metric_row(label_dict, metrics):
    leads = metrics['anatomical_lead_consistency']
    verify = metrics.get('verification', {})
    return {
        **label_dict,
        'n': metrics['n'],
        'clinical_macro_f1': metrics['clinical_macro_f1'],
        'external_precision': leads['precision'],
        'external_recall': leads['recall'],
        'external_f1': leads['f1'],
        'external_hallucination_rate': metrics['lead_hallucination_rate'],
        'pure_norm_abnormal_lead_rate': metrics['pure_norm_abnormal_lead_rate'],
        'morphology_fidelity': metrics['high_confidence_morphology']['fidelity'],
        'bertscore_f1': metrics['bertscore_f1'],
        'first_pass_rate': verify.get('first_pass_rate'),
        'trigger_rate': verify.get('trigger_rate'),
        'final_pass_rate': verify.get('final_pass_rate'),
    }


def _write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fmt_tex(value):
    return '--' if value is None else f'{value:.4f}'


def _write_table3_tex(path, rows, n):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [c[0] for c in TABLE3_COLS]
    headers = [c[1] for c in TABLE3_COLS]
    lines = [
        r'\begin{table*}[t]',
        r'\centering',
        r'\scriptsize',
        rf'\caption{{Fold 10 ECG report generation ablation with {MODEL_DISPLAY_NAME} on XResNet1d101 ($N={n}$).}}',
        r'\label{tab:table3-report-generation}',
        r'\setlength{\tabcolsep}{3.5pt}',
        r'\begin{tabular}{l' + 'r' * len(cols) + '}',
        r'\hline',
        'Group & ' + ' & '.join(headers) + r' \\',
        r'\hline',
    ]
    for row in rows:
        vals = [_fmt_tex(row[k]) for k in cols]
        lines.append(f"{row['group']} & " + ' & '.join(vals) + r' \\')
    lines.extend([r'\hline', r'\end{tabular}', r'\end{table*}'])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _write_table4_tex(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ('clinical_macro_f1', 'external_precision', 'external_recall', 'external_f1',
            'external_hallucination_rate', 'pure_norm_abnormal_lead_rate', 'morphology_fidelity',
            'bertscore_f1', 'first_pass_rate', 'final_pass_rate')
    headers = ('Clin F1', 'Lead P', 'Lead R', 'Lead F1', 'Lead HR', 'NORM HR', 'Morph. F.', 'BERT F1', '1st Pass', 'Final')
    lines = [
        r'\begin{table*}[t]',
        r'\centering',
        r'\scriptsize',
        r'\caption{Cross-backbone (XResNet1d101 vs.\ Inception1D) and cross-model (Gemini 4 Hydrogen Low vs.\ DeepSeek-V4.1-Flash) generalization on Fold 10.}',
        r'\label{tab:table4-generalization}',
        r'\setlength{\tabcolsep}{3pt}',
        r'\begin{tabular}{llllr' + 'r' * len(cols) + '}',
        r'\hline',
        'Axis & Model & Backbone & Group & $N$ & ' + ' & '.join(headers) + r' \\',
        r'\hline',
    ]
    for row in rows:
        vals = [_fmt_tex(row[k]) for k in cols]
        lines.append(
            f"{row['axis']} & {row['model']} & {row['backbone']} & {row['group']} & {row['n']} & "
            + ' & '.join(vals) + r' \\'
        )
    lines.extend([r'\hline', r'\end{tabular}', r'\end{table*}'])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _write_sweep_a_tex(path, rows, n):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ('clinical_macro_f1', 'external_f1', 'external_hallucination_rate',
            'morphology_fidelity', 'bertscore_f1', 'first_pass_rate', 'final_pass_rate')
    headers = ('Clin F1', 'Lead F1', 'Lead HR', 'Morph. F.', 'BERT F1', '1st Pass', 'Final Pass')
    lines = [
        r'\begin{table}[t]',
        r'\centering',
        r'\scriptsize',
        rf'\caption{{Fig.~4 Sweep A: Top-$k$ style retrieval sensitivity ($N={n}$, XResNet1d101, {MODEL_DISPLAY_NAME}).}}',
        r'\label{tab:fig4-sweep-a}',
        r'\setlength{\tabcolsep}{3.5pt}',
        r'\begin{tabular}{l' + 'r' * len(cols) + '}',
        r'\hline',
        r'Top-$k$ & ' + ' & '.join(headers) + r' \\',
        r'\hline',
    ]
    for row in rows:
        vals = [_fmt_tex(row[k]) for k in cols]
        lines.append(f"{row['setting']} & " + ' & '.join(vals) + r' \\')
    lines.extend([r'\hline', r'\end{tabular}', r'\end{table}'])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _compile_ieeetran(tex_paths):
    pdflatex = shutil.which('pdflatex') or ('/Library/TeX/texbin/pdflatex' if Path('/Library/TeX/texbin/pdflatex').exists() else None)
    if not pdflatex:
        return 'skipped_no_pdflatex'
    build_dir = CACHE_DIR / 'phase3a_table3_tex'
    build_dir.mkdir(parents=True, exist_ok=True)
    wrapper = build_dir / 'hydrogen_tables_ieee.tex'
    inputs = '\n'.join(rf'\input{{{Path(p).resolve()}}}' for p in tex_paths)
    wrapper.write_text(
        r'\documentclass[conference]{IEEEtran}' + '\n'
        + r'\begin{document}' + '\n'
        + inputs + '\n'
        + r'\end{document}' + '\n',
        encoding='utf-8',
    )
    completed = subprocess.run(
        [pdflatex, '-interaction=nonstopmode', '-halt-on-error', wrapper.name],
        cwd=build_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    (build_dir / 'hydrogen_compile.log').write_text(completed.stdout, encoding='utf-8')
    if completed.returncode != 0:
        raise RuntimeError(f'IEEEtran compilation failed. See {build_dir / "hydrogen_compile.log"}')
    return 'passed'


def run_evaluate_mode(ctx, outputs_dir, results_dir, *, scope='all', skip_bertscore=False,
                      skip_latex=False, bootstrap_replicates=2000):
    results_dir = Path(results_dir)
    tables_dir = results_dir / 'tables'
    tables_dir.mkdir(parents=True, exist_ok=True)

    state = assemble_state(ctx, outputs_dir, max_round=2)
    if state['hash_mismatches'] or any(state['line_errors'].values()):
        raise RuntimeError('Cannot evaluate with hash mismatches or malformed JSONL lines')

    ids = ctx['ids']
    cohort = ctx['cohort']
    strata_by_id = ctx['strata_by_id']
    trajectories = state['trajectories']
    xresnet_morph = ctx['inputs_by_backbone']['xresnet1d101'][1]
    xresnet_hashes = ctx['inputs_by_backbone']['xresnet1d101'][5]
    inception_morph = ctx['inputs_by_backbone']['inception1d'][1]
    inception_hashes = ctx['inputs_by_backbone']['inception1d'][5]

    compiled_tex = []
    outputs_written = {}

    # ---------------- A. Table III (XResNet1d101, G1-G7, N=250) ----------------
    table3_summary = None
    table3_scores = None
    table3_rows_map = None
    if scope in ('all', 'table3', 'sweep_a'):
        t3_keys = [f'xresnet_{g}' for g in TABLE3_GROUPS]
        _validate_complete_for_scope(ctx, state, t3_keys)
        table3_rows_map = {ecg_id: {g: trajectories[f'xresnet_{g}', ecg_id] for g in TABLE3_GROUPS} for ecg_id in ids}
        bert_t3, table3_scores = _compute_scores(cohort, table3_rows_map, TABLE3_GROUPS, skip_bertscore=skip_bertscore)
        gates_x = {ecg_id: ctx['evidence_map']['xresnet_G7', ecg_id]['morphology']['lead_measurements'] for ecg_id in ids}
        g6_ev_x = {ecg_id: ctx['evidence_map']['xresnet_G6', ecg_id] for ecg_id in ids}
        per_group_t3, subgroups_t3, reports_t3 = _evaluate_group_suite(
            cohort, strata_by_id, table3_rows_map, TABLE3_GROUPS, xresnet_morph, gates_x,
            table3_scores, {'G4', 'G5', 'G7'}, g6_evidence_map=g6_ev_x,
        )
        boot_t3 = bootstrap(
            cohort, reports_t3, table3_scores,
            comparisons=('G2', 'G3', 'G4', 'G5', 'G6'),
            replicates=bootstrap_replicates, seed=42,
        )
        table3_summary = {
            'generated_at_utc': datetime.now(timezone.utc).isoformat(),
            'client_identity': MODEL_IDENTITY,
            'model_display_name': MODEL_DISPLAY_NAME,
            'backbone': 'xresnet1d101',
            'fold': 10,
            'cohort_source': str(SUBSET_250_PATH.relative_to(ROOT)),
            'subset_sha256': ctx['subset_sha256'],
            'n': len(ids),
            'external_localization_n': subgroups_t3['counts']['external_localization'],
            'pure_norm_n': subgroups_t3['counts']['pure_norm'],
            'protocol_sha256': ctx['protocol_sha256'],
            'evidence_sha256': xresnet_hashes,
            'paired_equal_initial_reports': len(ids),
            'valid_reports': sum(g['valid_reports'] for g in per_group_t3.values()),
            'groups': per_group_t3,
            'paired_bootstrap': boot_t3,
            'bertscore': bert_t3,
        }
        if scope in ('all', 'table3'):
            t3_csv_rows = [_metric_row({'group': g}, per_group_t3[g]) for g in TABLE3_GROUPS]
            t3_csv = tables_dir / 'table3_report_generation.csv'
            t3_tex = tables_dir / 'table3_report_generation.tex'
            t3_json = tables_dir / 'table3_report_generation.json'
            _write_csv(t3_csv, ('group', 'n', *(c[0] for c in TABLE3_COLS)), t3_csv_rows)
            _write_table3_tex(t3_tex, t3_csv_rows, len(ids))
            compiled_tex.append(t3_tex)
            write_json(results_dir / 'subgroup_breakdown_fold10.json', subgroups_t3)
            outputs_written['table3'] = {'json': str(t3_json), 'csv': str(t3_csv), 'tex': str(t3_tex)}

    # ---------------- B. Table IV (Cross-Backbone + Cross-Model) ----------------
    table4_summary = None
    if scope in ('all', 'inception'):
        inc_keys = [f'inception_{g}' for g in INCEPTION_GROUPS]
        _validate_complete_for_scope(ctx, state, inc_keys)
        inc_rows_map = {ecg_id: {g: trajectories[f'inception_{g}', ecg_id] for g in INCEPTION_GROUPS} for ecg_id in ids}
        bert_inc, scores_inc = _compute_scores(cohort, inc_rows_map, INCEPTION_GROUPS, skip_bertscore=skip_bertscore)
        gates_inc = {ecg_id: ctx['evidence_map']['inception_G7', ecg_id]['morphology']['lead_measurements'] for ecg_id in ids}
        g6_ev_inc = {ecg_id: ctx['evidence_map']['inception_G6', ecg_id] for ecg_id in ids}
        per_group_inc, subgroups_inc, reports_inc = _evaluate_group_suite(
            cohort, strata_by_id, inc_rows_map, INCEPTION_GROUPS, inception_morph, gates_inc,
            scores_inc, {'G7'}, g6_evidence_map=g6_ev_inc,
        )
        boot_inc = bootstrap(
            cohort, reports_inc, scores_inc,
            comparisons=('G2', 'G6'),
            replicates=bootstrap_replicates, seed=42,
        )
        inception_summary = {
            'generated_at_utc': datetime.now(timezone.utc).isoformat(),
            'client_identity': MODEL_IDENTITY,
            'model_display_name': MODEL_DISPLAY_NAME,
            'backbone': 'inception1d',
            'fold': 10,
            'n': len(ids),
            'external_localization_n': subgroups_inc['counts']['external_localization'],
            'protocol_sha256': ctx['protocol_sha256'],
            'subset_sha256': ctx['subset_sha256'],
            'evidence_sha256': inception_hashes,
            'paired_equal_initial_reports': len(ids),
            'valid_reports': sum(g['valid_reports'] for g in per_group_inc.values()),
            'groups': per_group_inc,
            'paired_bootstrap': boot_inc,
            'subgroups': subgroups_inc,
            'bertscore': bert_inc,
        }
        write_json(results_dir / 'table4_cross_backbone_hydrogen.json', inception_summary)

        # Load real DeepSeek-V4.1-Flash unbiased 910 & 112-overlap results if present.
        deepseek_data = read_json(DEEPSEEK_UNBIASED_PATH) if DEEPSEEK_UNBIASED_PATH.exists() else None
        hydrogen_overlap_112 = None
        if deepseek_data is not None and table3_rows_map is not None:
            overlap_ids = deepseek_data['stratified_250_overlap']['ecg_ids']
            idx_map = {ecg_id: i for i, ecg_id in enumerate(ids)}
            ov_indices = np.array([idx_map[ecg_id] for ecg_id in overlap_ids], dtype=int)
            ov_cohort = [cohort[i] for i in ov_indices]
            ov_rows = {ecg_id: table3_rows_map[ecg_id] for ecg_id in overlap_ids}
            ov_scores = {g: table3_scores[g][ov_indices] for g in TABLE3_GROUPS}
            gates_x = {ecg_id: ctx['evidence_map']['xresnet_G7', ecg_id]['morphology']['lead_measurements'] for ecg_id in overlap_ids}
            g6_ev_x = {ecg_id: ctx['evidence_map']['xresnet_G6', ecg_id] for ecg_id in overlap_ids}
            ov_per_group, ov_subgroups, _ = _evaluate_group_suite(
                ov_cohort, strata_by_id, ov_rows, TABLE3_GROUPS, xresnet_morph, gates_x,
                ov_scores, {'G4', 'G5', 'G7'}, g6_evidence_map=g6_ev_x,
            )
            hydrogen_overlap_112 = {
                'n': len(overlap_ids),
                'ecg_ids': overlap_ids,
                'client_identity': MODEL_IDENTITY,
                'groups': ov_per_group,
                'subgroups': ov_subgroups,
            }

        # Build unified Table IV rows (Cross-Backbone + Cross-Model)
        t4_rows = []
        if table3_summary is not None:
            for g in INCEPTION_GROUPS:
                t4_rows.append(_metric_row(
                    {'axis': 'Backbone', 'model': 'Hydrogen-Low', 'backbone': 'XResNet1d101', 'group': g},
                    table3_summary['groups'][g],
                ))
        for g in INCEPTION_GROUPS:
            t4_rows.append(_metric_row(
                {'axis': 'Backbone', 'model': 'Hydrogen-Low', 'backbone': 'Inception1D', 'group': g},
                per_group_inc[g],
            ))
        if deepseek_data is not None:
            for g in ('G1', 'G2', 'G5', 'G6'):
                t4_rows.append(_metric_row(
                    {'axis': 'Model (910)', 'model': 'DeepSeek-Flash', 'backbone': 'XResNet1d101', 'group': g},
                    deepseek_data['groups'][g],
                ))
            if hydrogen_overlap_112 is not None:
                for g in ('G1', 'G2', 'G5', 'G6'):
                    t4_rows.append(_metric_row(
                        {'axis': 'Paired (112)', 'model': 'Hydrogen-Low', 'backbone': 'XResNet1d101', 'group': g},
                        hydrogen_overlap_112['groups'][g],
                    ))
                for g in ('G1', 'G2', 'G5', 'G6'):
                    t4_rows.append(_metric_row(
                        {'axis': 'Paired (112)', 'model': 'DeepSeek-Flash', 'backbone': 'XResNet1d101', 'group': g},
                        deepseek_data['stratified_250_overlap']['groups'][g],
                    ))

        t4_csv = tables_dir / 'table4_generalization.csv'
        t4_tex = tables_dir / 'table4_generalization.tex'
        t4_json = tables_dir / 'table4_generalization.json'
        _write_csv(
            t4_csv,
            ('axis', 'model', 'backbone', 'group', 'n', *(c[0] for c in TABLE3_COLS)),
            t4_rows,
        )
        _write_table4_tex(t4_tex, t4_rows)
        compiled_tex.append(t4_tex)

        table4_summary = {
            'generated_at_utc': datetime.now(timezone.utc).isoformat(),
            'protocol_sha256': ctx['protocol_sha256'],
            'subset_sha256': ctx['subset_sha256'],
            'cross_backbone': {
                'client_identity': MODEL_IDENTITY,
                'n': len(ids),
                'xresnet1d101': {g: table3_summary['groups'][g] for g in INCEPTION_GROUPS} if table3_summary else None,
                'inception1d': per_group_inc,
                'inception1d_bootstrap': boot_inc,
            },
            'cross_model': {
                'backbone': 'xresnet1d101',
                'gemini_hydrogen_low_n250': table3_summary['groups'] if table3_summary else None,
                'deepseek_flash_unbiased_n910': {
                    'client_identity': deepseek_data['client_identity'],
                    'n': deepseek_data['n'],
                    'groups': deepseek_data['groups'],
                    'g6_verifier_audit': deepseek_data['g6_verifier_audit'],
                } if deepseek_data else None,
                'paired_overlap_n112': {
                    'gemini_hydrogen_low': hydrogen_overlap_112,
                    'deepseek_flash': deepseek_data['stratified_250_overlap'] if deepseek_data else None,
                } if deepseek_data else None,
            },
            'rows': t4_rows,
        }
        outputs_written['table4'] = {'json': str(t4_json), 'csv': str(t4_csv), 'tex': str(t4_tex)}

    # ---------------- C. Fig. 4 Sweep A (k=0,1,3,5, N=250) ----------------
    sweep_a_summary = None
    if scope in ('all', 'sweep_a'):
        _validate_complete_for_scope(ctx, state, ['xresnet_G5', 'xresnet_G7', 'sweep_k1', 'sweep_k5'])
        sweep_rows_map = {
            ecg_id: {
                'k0': trajectories['xresnet_G5', ecg_id],
                'k1': trajectories['sweep_k1', ecg_id],
                'k3': trajectories['xresnet_G7', ecg_id],
                'k5': trajectories['sweep_k5', ecg_id],
            }
            for ecg_id in ids
        }
        bert_sa, scores_sa = _compute_scores(cohort, sweep_rows_map, SWEEP_KEYS, skip_bertscore=skip_bertscore)
        gates_x = {ecg_id: ctx['evidence_map']['xresnet_G7', ecg_id]['morphology']['lead_measurements'] for ecg_id in ids}
        per_k, _, _ = _evaluate_group_suite(
            cohort, strata_by_id, sweep_rows_map, SWEEP_KEYS, xresnet_morph, gates_x,
            scores_sa, set(SWEEP_KEYS),
        )
        sweep_a_summary = {
            'generated_at_utc': datetime.now(timezone.utc).isoformat(),
            'client_identity': MODEL_IDENTITY,
            'model_display_name': MODEL_DISPLAY_NAME,
            'backbone': 'xresnet1d101',
            'n': len(ids),
            'ecg_ids': ids,
            'k': [0, 1, 3, 5],
            'reuse': {'k0': 'Table III G5 (Hydrogen-Low)', 'k3': 'Table III G7 (Hydrogen-Low)'},
            'points': per_k,
            'bertscore': bert_sa,
        }
        sa_rows = [_metric_row({'setting': f'k={k_num}', 'key': key}, per_k[key])
                   for k_num, key in ((0, 'k0'), (1, 'k1'), (3, 'k3'), (5, 'k5'))]
        sa_csv = tables_dir / 'fig4_sweep_a.csv'
        sa_tex = tables_dir / 'fig4_sweep_a.tex'
        sa_json = tables_dir / 'fig4_sweep_a.json'
        _write_csv(sa_csv, ('setting', 'key', 'n', *(c[0] for c in TABLE3_COLS)), sa_rows)
        _write_sweep_a_tex(sa_tex, sa_rows, len(ids))
        compiled_tex.append(sa_tex)
        write_json(sa_json, sweep_a_summary)

        # Merge Sweep A into results/fig4_sensitivity_data.json without disturbing Sweep B.
        fig4_path = results_dir / 'fig4_sensitivity_data.json'
        fig4_data = read_json(fig4_path) if fig4_path.exists() else {
            'protocol_sha256': ctx['protocol_sha256'],
            'subset_sha256': ctx['subset_sha256'],
        }
        fig4_data['sweep_a'] = sweep_a_summary
        write_json(fig4_path, fig4_data)
        outputs_written['fig4_sweep_a'] = {
            'json': str(sa_json), 'csv': str(sa_csv), 'tex': str(sa_tex), 'merged_fig4': str(fig4_path)
        }

    compile_status = 'skipped' if (skip_latex or not compiled_tex) else _compile_ieeetran(compiled_tex)
    if table3_summary is not None and scope in ('all', 'table3'):
        table3_summary['ieeetran_compile'] = compile_status
        write_json(tables_dir / 'table3_report_generation.json', table3_summary)
    if table4_summary is not None:
        table4_summary['ieeetran_compile'] = compile_status
        write_json(tables_dir / 'table4_generalization.json', table4_summary)

    print(f'Evaluation complete (scope={scope}, ieeetran_compile={compile_status}):')
    for name, paths in outputs_written.items():
        print(f'  {name}: {paths}')
    return {'table3': table3_summary, 'table4': table4_summary, 'sweep_a': sweep_a_summary, 'ieeetran_compile': compile_status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=('check-round0', 'check-round1', 'check-round2', 'evaluate'))
    parser.add_argument('--shards-dir', type=Path, default=DEFAULT_SHARDS_DIR)
    parser.add_argument('--outputs-dir', type=Path, default=DEFAULT_OUTPUTS_DIR)
    parser.add_argument('--results-dir', type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument('--scope', choices=('all', 'table3', 'inception', 'sweep_a'), default='all')
    parser.add_argument('--allow-partial', action='store_true',
                        help='Do not fail check modes when some shards are still pending')
    parser.add_argument('--skip-bertscore', action='store_true',
                        help='Only for fast synthetic unit tests; real evaluations MUST omit this flag')
    parser.add_argument('--skip-latex', action='store_true', help='Skip pdflatex IEEEtran compile check')
    parser.add_argument('--bootstrap-replicates', type=int, default=2000)
    args = parser.parse_args()

    ctx = _load_context()
    if args.mode == 'check-round0':
        run_check_mode(ctx, args.shards_dir, args.outputs_dir, 0, allow_partial=args.allow_partial)
    elif args.mode == 'check-round1':
        run_check_mode(ctx, args.shards_dir, args.outputs_dir, 1, allow_partial=args.allow_partial)
    elif args.mode == 'check-round2':
        run_check_mode(ctx, args.shards_dir, args.outputs_dir, 2, allow_partial=args.allow_partial)
    elif args.mode == 'evaluate':
        run_evaluate_mode(
            ctx, args.outputs_dir, args.results_dir,
            scope=args.scope,
            skip_bertscore=args.skip_bertscore,
            skip_latex=args.skip_latex,
            bootstrap_replicates=args.bootstrap_replicates,
        )


if __name__ == '__main__':
    main()
