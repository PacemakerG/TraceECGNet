"""Run the locked, paired Fold 10 Table III experiment and export its results."""

import argparse
import asyncio
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import ROOT
from src.generator import GROUPS, JSONLCache, parse_report
from src.phase3 import (CLOUD_CACHE, SCHEMA_ATTEMPTS, api_metrics, assert_pair, evidence_payloads,
                        exclusive, load_inputs, protocol, write_json)


def audit_cache(data, path, digest):
    """Score saved real responses without making cloud requests or exporting full tables."""
    from collections import Counter
    from src.phase3_metrics import score_texts

    cases = data[0]
    ids = {c['ecg_id'] for c in cases}
    rows = {}
    calls = []
    coverage, usages = {}, {}
    for group in GROUPS:
        ledger = JSONLCache(path / f'{group}_results.jsonl')
        group_ids = set()
        for row in ledger.items.values():
            namespace, case = row['case_key'].rsplit(':', 1)
            ecg_id = int(case)
            if namespace != 'xresnet1d101' or ecg_id not in ids or ecg_id in group_ids:
                raise ValueError(f'Unexpected Table III cache ID {row["case_key"]}')
            group_ids.add(ecg_id)
            rows.setdefault(ecg_id, {})[group] = row
        raw = JSONLCache(path / f'{group}.jsonl')
        group_calls = []
        for call in raw.items.values():
            try:
                parse_report(call['raw'])
                error = None
            except (TypeError, ValueError, OverflowError) as exception:
                error = str(exception)
            group_calls.append({**call, 'schema_error': error})
        usage = api_metrics(group_calls)
        usages[group] = {**usage, 'schema_error_types': dict(Counter(c['schema_error'] for c in group_calls
                                                                    if c['schema_error'] is not None))}
        calls.extend(group_calls)
        coverage[group] = len(group_ids)
    for row in rows.values():
        if 'G7' in row:
            assert_pair(row['G6'], row['G7'])
    bert, _ = score_texts(cases, rows, GROUPS, partial=True)
    write_json(path / 'partial_cache_audit.json', {'protocol_sha256': digest, 'target_records_per_group': len(ids),
               'completed_records': coverage, 'api_by_group': usages, 'api': api_metrics(calls), 'bertscore': bert})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', action='store_true', help='Lock the completed Fold 9 protocol, then exit')
    parser.add_argument('--generate-only', action='store_true', help='Checkpoint cloud results for subsequent scoring')
    parser.add_argument('--score-cached', action='store_true', help='Audit already available results without cloud calls')
    parser.add_argument('--concurrency', type=int, default=24)
    parser.add_argument('--schema-attempts', type=int, default=SCHEMA_ATTEMPTS,
                        help='Increase only to resume exhausted requests with identical prompts')
    args = parser.parse_args()
    if args.concurrency < 1 or args.schema_attempts < SCHEMA_ATTEMPTS:
        parser.error(f'Use positive concurrency and at least {SCHEMA_ATTEMPTS} schema attempts')
    if args.lock:
        print(f'Phase 3A protocol SHA-256 {protocol(create=True)}', flush=True)
        return
    digest = protocol()
    with exclusive(CLOUD_CACHE / '.table3.lock'):
        from src.phase3 import run_cloud

        data = load_inputs('xresnet1d101')
        if args.score_cached:
            audit_cache(data, CLOUD_CACHE, digest)
            return
        context = digest + str(data[-1])
        payloads = evidence_payloads(data, GROUPS)
        print(f'Table III begins on {len(payloads)} records, concurrency {args.concurrency}', flush=True)
        rows, seconds = asyncio.run(run_cloud(payloads, GROUPS, CLOUD_CACHE, 'xresnet1d101', context,
                                              args.concurrency, schema_attempts=args.schema_attempts))
        if not args.generate_only:
            from src.phase3_metrics import score_experiment, export_table3

            summary, subgroups, _ = score_experiment(data, rows, GROUPS, payloads, CLOUD_CACHE, seconds,
                                                     digest, paired_bootstrap=True)
            export_table3(summary, subgroups, ROOT / 'results')


if __name__ == '__main__':
    main()
