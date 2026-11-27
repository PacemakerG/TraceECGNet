"""Prepare standardized sharded prompts for parallel Gemini 4 Hydrogen (Low) generation.

Strictly reuses the locked src/generator.py SYSTEM prompt and build_evidence() logic
without modifying any protocol rule. Exports 55 shards (50 items each, 2,750 prompts total)
covering:
  - A. Table III (XResNet1d101, N=250): G1..G6 (30 shards; G7 reuses G6 round 0)
  - B. Table IV Cross-Backbone (Inception1D, N=250): G1, G2, G6 (15 shards; G7 reuses G6 round 0)
  - C. Fig. 4 Sweep A (XResNet1d101, N=250): G7_k1 (k=1) & G7_k5 (k=5) (10 shards)
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.causal_ablation import file_hash
from src.dataset import CACHE_DIR, ROOT
from src.generator import SYSTEM, build_evidence
from src.phase3 import load_inputs, protocol, read_json, write_json

SUBSET_250_PATH = CACHE_DIR / 'fold10_stratified_250.json'
DEFAULT_SHARDS_DIR = CACHE_DIR / 'hydrogen_shards'
DEFAULT_OUTPUTS_DIR = CACHE_DIR / 'hydrogen_outputs'
NUM_SHARDS = 5

# Each spec: (run_key, experiment, backbone, group_label, protocol_group, k, file_prefix, case_prefix)
SHARD_SPECS = (
    # A. Main Experiment Table III (XResNet1d101, N=250)
    ('xresnet_G1', 'table3_xresnet', 'xresnet1d101', 'G1', 'G1', 0, 'xresnet_G1', 'xresnet1d101'),
    ('xresnet_G2', 'table3_xresnet', 'xresnet1d101', 'G2', 'G2', 0, 'xresnet_G2', 'xresnet1d101'),
    ('xresnet_G3', 'table3_xresnet', 'xresnet1d101', 'G3', 'G3', 3, 'xresnet_G3', 'xresnet1d101'),
    ('xresnet_G4', 'table3_xresnet', 'xresnet1d101', 'G4', 'G4', 3, 'xresnet_G4', 'xresnet1d101'),
    ('xresnet_G5', 'table3_xresnet', 'xresnet1d101', 'G5', 'G5', 0, 'xresnet_G5', 'xresnet1d101'),
    ('xresnet_G6', 'table3_xresnet', 'xresnet1d101', 'G6', 'G6', 3, 'xresnet_G6', 'xresnet1d101'),
    # B. Cross-Backbone Table IV (Inception1D, N=250)
    ('inception_G1', 'table4_inception', 'inception1d', 'G1', 'G1', 0, 'inception_G1', 'inception1d'),
    ('inception_G2', 'table4_inception', 'inception1d', 'G2', 'G2', 0, 'inception_G2', 'inception1d'),
    ('inception_G6', 'table4_inception', 'inception1d', 'G6', 'G6', 3, 'inception_G6', 'inception1d'),
    # C. Fig. 4 Sweep A (XResNet1d101, N=250, k=1 and k=5)
    ('sweep_k1', 'fig4_sweep_a', 'xresnet1d101', 'G7_k1', 'G7', 1, 'sweep_k1', 'fig4:k1'),
    ('sweep_k5', 'fig4_sweep_a', 'xresnet1d101', 'G7_k5', 'G7', 5, 'sweep_k5', 'fig4:k5'),
)


def make_messages_and_hash(evidence):
    """Exact prompt construction matching src/generator.py ReportGenerator.generate()."""
    messages = [
        {'role': 'system', 'content': SYSTEM},
        {'role': 'user', 'content': json.dumps(evidence, ensure_ascii=False, separators=(',', ':'))},
    ]
    prompt_hash = sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()
    return messages, prompt_hash


def prepare_shards(shards_dir=DEFAULT_SHARDS_DIR, outputs_dir=DEFAULT_OUTPUTS_DIR, *, num_shards=NUM_SHARDS):
    shards_dir = Path(shards_dir)
    outputs_dir = Path(outputs_dir)
    shards_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    digest = protocol()
    subset = read_json(SUBSET_250_PATH)
    records = subset['records']
    if len(records) != 250 or len({r['ecg_id'] for r in records}) != 250 or len({r['patient_id'] for r in records}) != 250:
        raise ValueError('fold10_stratified_250.json failed 250-distinct-patient integrity check')
    if len(records) % num_shards != 0:
        raise ValueError(f'250 records must divide evenly by num_shards={num_shards}')

    # Stride-based sharding distributes all 6 strata evenly (8 NORM, 11 MI, 8 CD, 7 STTC, 5 HYP, 11 multi per shard).
    sharded_records = [records[idx::num_shards] for idx in range(num_shards)]
    assert sum(len(s) for s in sharded_records) == 250
    assert len({r['ecg_id'] for s in sharded_records for r in s}) == 250

    inputs_by_backbone = {
        'xresnet1d101': load_inputs('xresnet1d101'),
        'inception1d': load_inputs('inception1d'),
    }
    subset_sha256 = file_hash(SUBSET_250_PATH)

    manifest_shards = []
    totals_by_experiment = Counter()
    totals_by_run_key = {}

    for run_key, experiment, backbone, group_label, proto_group, k_val, file_prefix, case_prefix in SHARD_SPECS:
        _, morph, baseline, trace, thresholds, _ = inputs_by_backbone[backbone]
        rag_k_arg = k_val if k_val > 0 else 3  # G1/G2/G5 ignore rag_k; G3/G4/G6 use 3; G7_k1/k5 use 1/5
        run_total = 0

        for shard_idx, shard_recs in enumerate(sharded_records):
            shard_id = f'{file_prefix}_shard{shard_idx}'
            shard_path = shards_dir / f'{shard_id}.json'
            output_path = outputs_dir / f'{shard_id}.jsonl'

            items = []
            for rec in shard_recs:
                ecg_id = int(rec['ecg_id'])
                evidence = build_evidence(
                    proto_group,
                    baseline[ecg_id],
                    trace[ecg_id],
                    morph[ecg_id],
                    thresholds,
                    rag_k=rag_k_arg,
                )
                if proto_group in {'G6', 'G7'}:
                    if len(evidence.get('style_references', [])) != k_val:
                        raise ValueError(f'Expected {k_val} style_references for {run_key} ECG {ecg_id}')
                messages, prompt_hash = make_messages_and_hash(evidence)
                items.append({
                    'ecg_id': ecg_id,
                    'group': group_label,
                    'protocol_group': proto_group,
                    'backbone': backbone,
                    'k': k_val,
                    'experiment': experiment,
                    'run_key': run_key,
                    'case_key': f'{case_prefix}:{ecg_id}',
                    'stratum': rec['stratum'],
                    'prompt_sha256': prompt_hash,
                    'messages': messages,
                })

            shard_payload = {
                'shard_id': shard_id,
                'run_key': run_key,
                'experiment': experiment,
                'backbone': backbone,
                'group': group_label,
                'protocol_group': proto_group,
                'k': k_val,
                'shard_index': shard_idx,
                'num_shards': num_shards,
                'count': len(items),
                'stratum_counts': dict(Counter(rec['stratum'] for rec in shard_recs)),
                'protocol_sha256': digest,
                'subset_sha256': subset_sha256,
                'output_path': str(output_path.relative_to(ROOT)) if output_path.is_relative_to(ROOT) else str(output_path),
                'output_format_hint': (
                    'Write one JSON object per line to output_path with keys: '
                    '{"ecg_id": int, "group": str, "backbone": str, "k": int, "run_key": str, '
                    '"prompt_sha256": str, "report": <strict 6-key JSON object matching SYSTEM>}.'
                ),
                'items': items,
            }
            write_json(shard_path, shard_payload)
            run_total += len(items)
            totals_by_experiment[experiment] += len(items)
            manifest_shards.append({
                'shard_id': shard_id,
                'run_key': run_key,
                'experiment': experiment,
                'backbone': backbone,
                'group': group_label,
                'protocol_group': proto_group,
                'k': k_val,
                'shard_index': shard_idx,
                'count': len(items),
                'shard_file': str(shard_path.relative_to(ROOT)) if shard_path.is_relative_to(ROOT) else str(shard_path),
                'output_file': str(output_path.relative_to(ROOT)) if output_path.is_relative_to(ROOT) else str(output_path),
                'shard_sha256': file_hash(shard_path),
                'ecg_ids': [item['ecg_id'] for item in items],
            })

        totals_by_run_key[run_key] = run_total

    manifest = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'protocol_sha256': digest,
        'subset_file': str(SUBSET_250_PATH.relative_to(ROOT)),
        'subset_sha256': subset_sha256,
        'cohort_n': len(records),
        'num_shards_per_group': num_shards,
        'sharding_strategy': 'deterministic_stride_5_stratum_balanced',
        'total_shard_files': len(manifest_shards),
        'total_prompts': sum(s['count'] for s in manifest_shards),
        'counts_by_experiment': dict(totals_by_experiment),
        'counts_by_run_key': totals_by_run_key,
        'g7_pairing_note': (
            'Table III G7 reuses xresnet_G6 round-0 outputs; Table IV Inception1D G7 reuses inception_G6 round-0 outputs. '
            'Only verify_report()-triggered or schema-failed cases are exported to repair_round{1,2}.json by 09c.'
        ),
        'shards': manifest_shards,
    }
    write_json(shards_dir / 'manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shards-dir', type=Path, default=DEFAULT_SHARDS_DIR)
    parser.add_argument('--outputs-dir', type=Path, default=DEFAULT_OUTPUTS_DIR)
    args = parser.parse_args()

    manifest = prepare_shards(args.shards_dir, args.outputs_dir)
    print(f"Prepared {manifest['total_shard_files']} shard files ({manifest['total_prompts']} total prompts) "
          f"in {args.shards_dir}")
    for exp, count in manifest['counts_by_experiment'].items():
        print(f'  {exp}: {count} prompts')
    for run_key, count in manifest['counts_by_run_key'].items():
        print(f'  - {run_key}: {count} prompts (5 shards x 50)')


if __name__ == '__main__':
    main()
