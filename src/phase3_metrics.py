"""Resumable MPS BERTScore, paired bootstrap and Phase 3A table exports."""

import csv
from datetime import datetime
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from src.dataset import CACHE_DIR, ROOT, SUPERCLASSES
from src.generator import JSONLCache
from src.phase3 import api_metrics, assert_pair, calls_for, cohort_metrics, exclusive, read_json, verifier_counts, write_json
from src.report_evaluator import (_BERT_FILES, _BERT_REPO, external_leads, extract_abnormal_leads, extract_diagnoses)

BERT_CACHE = CACHE_DIR / 'phase3a_bertscore_mps.jsonl'
PRICING = 'https://api-docs.deepseek.com/quick_start/pricing/'


def score_texts(cases, rows, groups, *, partial=False):
    """Score every reference/candidate pair and memoize only byte-identical pairs."""
    from bert_score import BERTScorer
    from huggingface_hub import snapshot_download
    import torch

    if not torch.backends.mps.is_available():
        raise RuntimeError('Phase 3A BERTScore requires MPS')
    model_path = snapshot_download(_BERT_REPO, allow_patterns=_BERT_FILES, local_files_only=True)
    setup = {'model': _BERT_REPO, 'revision': Path(model_path).name, 'layer': 17, 'device': 'mps',
             'bert_score_version': version('bert_score'), 'torch_version': str(torch.__version__),
             'transformers_version': version('transformers'), 'idf': False, 'rescaled': False}
    start = perf_counter()
    pair_keys, text_pairs = {}, {}
    covered = {group: [] for group in groups}
    empty_reference_ids = []
    for case in cases:
        ecg_id = case['ecg_id']
        reference = case['reference_report']
        if not reference.strip():
            empty_reference_ids.append(ecg_id)
        for group in groups:
            if partial and group not in rows.get(ecg_id, {}):
                continue
            candidate = rows[ecg_id][group]['report']['clinical_report']
            key = sha256(json.dumps([setup, candidate, reference], ensure_ascii=False).encode()).hexdigest()
            pair_keys[ecg_id, group] = key
            covered[group].append(ecg_id)
            text_pairs[key] = candidate, reference

    with exclusive(BERT_CACHE.with_suffix('.lock')):
        cache = JSONLCache(BERT_CACHE)
        remaining = [key for key in text_pairs if key not in cache.items]
        if remaining:
            scorer = BERTScorer(model_type=model_path, num_layers=17, device='mps', batch_size=64,
                                use_fast_tokenizer=True, idf=False, rescale_with_baseline=False)
            for i in range(0, len(remaining), 1024):
                keys = remaining[i:i + 1024]
                candidates, references = zip(*(text_pairs[k] for k in keys), strict=True)
                precision, recall, f1 = scorer.score(candidates, references, batch_size=64)
                metrics = np.stack([precision.numpy(), recall.numpy(), f1.numpy()], axis=1)
                if metrics.shape != (len(keys), 3) or not np.isfinite(metrics).all():
                    raise ValueError('Non-finite or missing MPS BERTScore output')
                for key, values in zip(keys, metrics.tolist(), strict=True):
                    cache.put(key, dict(zip(('precision', 'recall', 'f1'), values, strict=True)))
                print(f'MPS BERTScore: {i + len(keys)}/{len(remaining)} new pairs', flush=True)
        scores = {group: np.array([cache.items[pair_keys[ecg_id, group]]['f1'] for ecg_id in covered[group]])
                  for group in groups}
        for ecg_id in empty_reference_ids:
            for group in groups:
                if (ecg_id, group) not in pair_keys:
                    continue
                if cache.items[pair_keys[ecg_id, group]] != {'precision': 0., 'recall': 0., 'f1': 0.}:
                    raise ValueError('Unexpected upstream BERTScore empty-reference convention')
    return {**setup, 'pairs': len(pair_keys), 'unique_text_pairs': len(text_pairs),
            'newly_computed_pairs': len(remaining), 'invocation_seconds': perf_counter() - start,
            'empty_reference_ecg_ids': empty_reference_ids,
            'covered_pairs_by_group': {g: len(covered[g]) for g in groups}}, scores


def stratified_indices(cases):
    return {
        'all': np.arange(len(cases)),
        'external_localization': np.flatnonzero([case['localized'] for case in cases]),
        'pure_norm': np.flatnonzero([case['gold_diagnoses'] == ['NORM'] for case in cases]),
        'single_disease': np.flatnonzero([case['disease_count'] == 1 for case in cases]),
        'multimorbidity': np.flatnonzero([case['disease_count'] >= 2 for case in cases]),
        'single_label_disease': np.flatnonzero([len(case['gold_diagnoses']) == 1 and case['disease_count'] == 1
                                                 for case in cases]),
    }


def bootstrap(cases, reports, scores, comparisons=('G2', 'G3', 'G6'), *, replicates=2000, seed=42):
    """Recompute corpus metrics for each paired resample of ECG IDs."""
    anatomy = read_json(ROOT / 'configs/anatomical_leads.json')
    gold = np.array([[name in case['gold_diagnoses'] for name in SUPERCLASSES] for case in cases])
    localized = np.array([case['localized'] for case in cases])
    gold_leads = [external_leads(case['scp_diagnostic_codes'], anatomy) for case in cases]
    contributions = {}
    for group in ('G7', *comparisons):
        predicted = np.array([[name in predicted for name in SUPERCLASSES]
                              for predicted in map(extract_diagnoses, reports[group])])
        classified = np.column_stack((gold & predicted, predicted & ~gold, gold & ~predicted))
        lead_counts = np.zeros((len(cases), 3), dtype=np.int16)
        for i in np.flatnonzero(localized):
            observed = extract_abnormal_leads(reports[group][i])
            expected = gold_leads[i]
            lead_counts[i] = len(expected & observed), len(observed - expected), len(expected - observed)
        contributions[group] = classified, lead_counts, scores[group]

    def divide(numerator, denominator):
        return np.divide(numerator, denominator, where=denominator != 0, out=np.zeros_like(numerator, dtype=float))

    def metrics(values, indices):
        classified, leads, bert = values
        tp, fp, fn = np.hsplit(classified[indices].sum(axis=1), 3)
        lead_tp, lead_fp, lead_fn = leads[indices].sum(axis=1).T
        return np.column_stack((divide(2 * tp, 2 * tp + fp + fn).mean(axis=1),
                                divide(2 * lead_tp, 2 * lead_tp + lead_fp + lead_fn),
                                divide(lead_fp, lead_tp + lead_fp), bert[indices].mean(axis=1)))

    names = ('clinical_macro_f1', 'external_anatomical_f1', 'external_lead_hallucination_rate', 'bertscore_f1')
    rng = np.random.default_rng(seed)
    full_index = np.arange(len(cases))[None, :]
    observation = {group: metrics(values, full_index)[0] for group, values in contributions.items()}
    differences = {group: [] for group in comparisons}
    for start in range(0, replicates, 64):
        indices = rng.integers(len(cases), size=(min(64, replicates - start), len(cases)))
        treated = metrics(contributions['G7'], indices)
        for group in comparisons:
            differences[group].append(treated - metrics(contributions[group], indices))
    results = {}
    for group in comparisons:
        ranges = np.quantile(np.concatenate(differences[group]), [.025, .975], axis=0).T
        deltas = observation['G7'] - observation[group]
        results[f'G7_vs_{group}'] = {
            name: {'delta_g7_minus_comparator': float(delta), 'ci95': interval.tolist()}
            for name, delta, interval in zip(names, deltas, ranges, strict=True)}
    return {'method': 'paired ECG-level percentile bootstrap', 'replicates': replicates, 'seed': seed,
            'comparisons': results}


def score_experiment(data, rows, groups, payloads, cache, seconds, digest, *, paired_bootstrap=False):
    cases, morph, _, _, _, input_hashes = data
    ids = [case['ecg_id'] for case in cases]
    if set(ids) != rows.keys() or any(set(case) != set(groups) for case in rows.values()):
        raise ValueError('Missing case/group results')
    for ecg_id in ids:
        assert_pair(rows[ecg_id]['G6'], rows[ecg_id]['G7'])
    gates = {ecg_id: payloads[ecg_id]['G7']['morphology']['lead_measurements'] for ecg_id in ids}
    bert_runtime, scores = score_texts(cases, rows, groups)
    reports = {group: [rows[ecg_id][group]['report'] for ecg_id in ids] for group in groups}
    group_calls = {group: calls_for(rows[ecg_id][group] for ecg_id in ids) for group in groups}
    all_calls = [call for calls in group_calls.values() for call in calls]
    subgroups = {'counts': {}, 'groups': {group: {} for group in groups}}
    for name, indices in stratified_indices(cases).items():
        subgroups['counts'][name] = len(indices)
        for group in groups:
            subgroups['groups'][group][name] = cohort_metrics([cases[i] for i in indices],
                [reports[group][i] for i in indices], morph, gates, scores[group][indices])
        for group in groups:
            if group in ('G4', 'G5', 'G7') and len(indices):
                subgroups['groups'][group][name]['verification'] = verifier_counts(
                    [rows[ids[i]][group] for i in indices])
    per_group = {group: {**subgroups['groups'][group]['all'], 'valid_reports': len(reports[group]),
                         'api': api_metrics(group_calls[group])} for group in groups}
    api_total = api_metrics(all_calls)
    start = min(datetime.fromisoformat(call['requested_at_utc']).timestamp() for call in all_calls)
    end = max(datetime.fromisoformat(call['requested_at_utc']).timestamp() + call['latency_seconds']
              for call in all_calls)
    summary = {'fold': 10, 'n': len(cases), 'external_localization_n': subgroups['counts']['external_localization'],
               'protocol_sha256': digest, 'evidence_sha256': input_hashes, 'groups': per_group,
               'api': api_total, 'api_pricing_source': PRICING, 'cloud_observed_span_seconds': end - start,
               'cloud_invocation_seconds': seconds, 'bertscore': bert_runtime,
               'paired_equal_initial_reports': len(ids),
               'valid_reports': sum(entry['valid_reports'] for entry in per_group.values())}
    if paired_bootstrap:
        summary['paired_bootstrap'] = bootstrap(cases, reports, scores)
    write_json(cache / 'sample_metrics.json', {'ecg_ids': ids, 'bertscore_f1': {g: a.tolist() for g, a in scores.items()}})
    return summary, subgroups, scores


COLUMNS = {
    'clinical_macro_f1': 'Clinical F1', 'external_precision': 'Lead P', 'external_recall': 'Lead R',
    'external_f1': 'Lead F1', 'external_hallucination_rate': 'Lead HR',
    'pure_norm_abnormal_lead_rate': 'NORM HR', 'morphology_fidelity': 'Morph. F.',
    'bertscore_f1': 'BERT F1', 'first_pass_rate': 'First pass', 'trigger_rate': 'Trigger',
    'final_pass_rate': 'Final pass', 'public_tariff_usd': 'USD',
}


def table_rows(groups):
    rows = []
    for group, metrics in groups.items():
        leads = metrics['anatomical_lead_consistency']
        verify = metrics.get('verification', {})
        rows.append({'group': group, 'n': metrics['n'],
                     'clinical_macro_f1': metrics['clinical_macro_f1'],
                     'external_precision': leads['precision'], 'external_recall': leads['recall'],
                     'external_f1': leads['f1'], 'external_hallucination_rate': metrics['lead_hallucination_rate'],
                     'pure_norm_abnormal_lead_rate': metrics['pure_norm_abnormal_lead_rate'],
                     'morphology_fidelity': metrics['high_confidence_morphology']['fidelity'],
                     'bertscore_f1': metrics['bertscore_f1'], 'first_pass_rate': verify.get('first_pass_rate'),
                     'trigger_rate': verify.get('trigger_rate'), 'final_pass_rate': verify.get('final_pass_rate'),
                     'public_tariff_usd': metrics['api']['public_tariff_usd']})
    return rows


def export_table3(summary, subgroups, output):
    target = output / 'tables/table3_report_generation'
    rows = table_rows(summary['groups'])
    fields = ('group', 'n', *COLUMNS)
    with target.with_suffix('.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with target.with_suffix('.tex').open('w') as handle:
        print(r'\begin{table*}[t]', r'\centering', r'\caption{Fold 10 ECG report generation ($N=2{,}163$).}',
              r'\label{tab:phase3a-reports}', r'\small', r'\setlength{\tabcolsep}{3pt}',
              r'\begin{tabular}{l' + 'r' * len(COLUMNS) + '}', r'\hline', sep='\n', file=handle)
        print('Group & ' + ' & '.join(COLUMNS.values()) + r' \\', r'\hline', sep='\n', file=handle)
        for row in rows:
            formatted = ['--' if row[key] is None else f'{row[key]:.3f}' for key in COLUMNS]
            print(row['group'] + ' & ' + ' & '.join(formatted) + r' \\', file=handle)
        print(r'\hline', r'\end{tabular}', r'\end{table*}', sep='\n', file=handle)
    build = CACHE_DIR / 'phase3a_table3_tex'
    build.mkdir(parents=True, exist_ok=True)
    wrapper = build / 'table3_ieee.tex'
    wrapper.write_text(r'\documentclass[conference]{IEEEtran}' + '\n' + r'\begin{document}' + '\n'
                       + r'\input{' + str(target.with_suffix('.tex')) + '}\n' + r'\end{document}' + '\n')
    command = ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', wrapper.name]
    completed = subprocess.run(command, cwd=build, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (build / 'compile.log').write_text(completed.stdout)
    completed.check_returncode()
    write_json(target.with_suffix('.json'), {**summary, 'ieeetran_compile': 'passed'})
    write_json(output / 'subgroup_breakdown_fold10.json', subgroups)


def export_acceptance_report(output):
    """Publish full acceptance only after the two complete tables and both sweeps exist."""
    from src.phase3 import DRY, LOCALIZED, N

    main = read_json(output / 'tables/table3_report_generation.json')
    cross = read_json(output / 'table4_cross_backbone_cloud.json')
    fig = read_json(output / 'fig4_sensitivity_data.json')
    dry = read_json(DRY)
    subsets = read_json(output / 'subgroup_breakdown_fold10.json')
    a, b = fig['sweep_a'], fig['sweep_b']
    if (any(data['n'] != N or data['external_localization_n'] != LOCALIZED
            or data['valid_reports'] != N * len(data['groups'])
            or any(g['valid_reports'] != N for g in data['groups'].values())
            or data['bertscore']['pairs'] != N * len(data['groups']) for data in (main, cross))
            or main['protocol_sha256'] != cross['protocol_sha256'] or main['protocol_sha256'] != fig['protocol_sha256']
            or a['n'] != 250 or a['bertscore']['pairs'] != 1000 or b['n'] != N
            or main['ieeetran_compile'] != 'passed'):
        raise ValueError('Full-run report acceptance checks failed')

    def metric(value):
        return '—' if value is None else f'{value:.4f}'

    def table(columns, rows):
        return '\n'.join(['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---'] * len(columns)) + ' |',
                          *('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)])

    def experiment(data):
        return table(('组别', 'N', *COLUMNS.values()),
                     ((row['group'], row['n'], *(metric(row[key]) for key in COLUMNS))
                      for row in table_rows(data['groups'])))

    verification = dry['evaluation']['g7_verification']
    qwen = dry['local_mlx']['records']
    qwen_first = sum(row['rounds'][0]['calls'][0]['schema_error'] is None for row in qwen)
    dry_api = api_metrics(calls_for(result for case in dry['cases'] for result in case['cloud'].values()))
    bootstrap = main['paired_bootstrap']['comparisons']
    bootstrap_rows = [(comparison, name, metric(values['delta_g7_minus_comparator']),
                       '至'.join(map(metric, values['ci95'])))
                      for comparison, metrics in bootstrap.items() for name, values in metrics.items()]
    api_sources = {'Fold 9': dry_api, 'Table III': main['api'], 'Inception1D': cross['api'], 'Sweep A': a['api_new_calls']}
    spent = sum(api['public_tariff_usd'] for api in api_sources.values())
    tokens = sum(api['total_tokens'] for api in api_sources.values())
    native = read_json(CACHE_DIR / 'morph_100hz_fold10.json')
    subset = read_json(CACHE_DIR / 'fold10_stratified_250.json')
    lows = sum(counts.get('low', 0) for counts in subset['quality_counts'].values())
    api_rows = [(name, f"{api['responses']:,}", f"{api['prompt_tokens']:,}", f"{api['completion_tokens']:,}",
                 metric(api['mean_latency_seconds']), metric(api['p95_latency_seconds']),
                 f"{api['public_tariff_usd']:.9f}") for name, api in api_sources.items()]
    sweep_a_rows = [(key, metric(m['clinical_macro_f1']), metric(m['anatomical_lead_consistency']['f1']),
                     metric(m['lead_hallucination_rate']), metric(m['bertscore_f1']),
                     metric(m['verification']['first_pass_rate'])) for key, m in a['points'].items()]
    sweep_b_rows = [(m['tau'], *(metric(m['measurements'][rate][measure]['rate']) for measure in
                                ('record_coverage', 'lead_feature_coverage', 'high_noise_interception')
                                for rate in ('100', '500')),
                     *(metric(m['polarity_vs_500hz'][feature]['reversal_false_positive']['rate'])
                       for feature in ('ST', 'T'))) for m in b['points']]
    classes = [(group, *(metric(m['clinical_f1_by_class'][code]) for code in SUPERCLASSES),
                metric(subsets['groups'][group]['single_disease']['clinical_macro_f1']),
                metric(subsets['groups'][group]['multimorbidity']['clinical_macro_f1']))
               for group, m in main['groups'].items()]
    sections = [
        '# TraceECG Phase 3A 验收报告',
        (f'**全量验收通过。** Table III 有 {main["valid_reports"]:,} 份报告，Inception1D 有 '
         f'{cross["valid_reports"]:,} 份。每组覆盖同一批 {N:,} 条 ECG，外部定位子集 {LOCALIZED} 条。'
         '两套实验的 G6/G7 首轮均逐例配对，BERTScore 均在 Apple M5 MPS 实算，分数全部有限。'
         'IEEEtran 编译通过。'),
        '## Fold 9 复验与协议锁',
        (f'DeepSeek 80/80 份报告通过 JSON 校验。G7 首轮通过 {verification["first_pass"]}/20，最终通过 '
         f'{verification["final_pass"]}/20。Qwen 首答 {qwen_first}/5 通过。'
         'G2、G5/G6/G7 共用单病种最多 3 条、并发最多 4 条导联的规则。'
         '500 Hz ST/T 分别按局部与全段极性一致性门控。纯 NORM 与空诊断输出的两项数组均为空。'
         f'协议 SHA-256 为 `{main["protocol_sha256"]}`。[原始报告](dry_run_20_fold9_phase3a.json) · '
         '[协议锁](../data/cache/phase3_protocol_lock.json)'),
        '## Table III · XResNet1d101',
        experiment(main),
        table(('组别', *SUPERCLASSES, '单病种宏 F1', '多病并发宏 F1'), classes),
        ('Lead 为外部解剖定位的微平均指标。NORM HR 为纯 NORM 样本出现异常导联的比例。'
         'Morph. F. 为可评估的高置信极性忠实率。BERTScore 保留原始参考为空的记录，按评分器原生规则计零。'
         '[完整指标](tables/table3_report_generation.json) · [CSV](tables/table3_report_generation.csv) · '
         '[TeX](tables/table3_report_generation.tex) · [分层统计](subgroup_breakdown_fold10.json)'),
        table(('配对比较', '指标', 'G7 减对照组', '95% CI'), bootstrap_rows),
        '## Inception1D · 全量跨骨干',
        experiment(cross),
        '[全量指标与分层](table4_cross_backbone_cloud.json) · [Input×Grad 基线](../data/cache/phase2_baseline_evidence_inception1d_fold10.json)',
        '## Fig. 4',
        (f'Sweep A 固定抽取 250 位患者，seed 42，含 {lows} 条低质量记录。'
         '`k=0/3` 使用 Table III 的 G5/G7，`k=1/5` 另行生成。'),
        table(('Top-k', '临床 F1', '导联 F1', '导联幻觉率', 'BERTScore F1', '首轮通过率'), sweep_a_rows),
        (f'Sweep B 使用 {N:,} 条成对 ECG，高噪子集 {b["high_noise_n"]} 条。'
         f'原生 100 Hz 探针实测用时 {native["elapsed_seconds"]:.2f} 秒。'
         '[分母与固定样本](fig4_sensitivity_data.json)'),
        table(('τ', '记录 100 Hz', '记录 500 Hz', '特征 100 Hz', '特征 500 Hz', '拦截 100 Hz', '拦截 500 Hz',
               'ST 反转率', 'T 反转率'), sweep_b_rows),
        '## API 用量与耗时',
        table(('实验', 'API 响应', '输入 tokens', '输出 tokens', '均值延迟 (s)', 'P95 (s)', '公开费率 USD'), api_rows),
        (f'累计 {tokens:,} tokens，按实际用量和时段折算 US${spent:.9f}。'
         f'Fold 9 云端耗时 {dry["cloud_wall_seconds"]:.2f} 秒。Table III 与 Inception1D 的首末请求跨度分别为 '
         f'{main["cloud_observed_span_seconds"]:.2f} 与 {cross["cloud_observed_span_seconds"]:.2f} 秒，'
         f'包含中断时段。Sweep A 云端续跑用时 {a["cloud_invocation_seconds"]:.2f} 秒。'
         f'[DeepSeek 计价]({PRICING})'),
    ]
    (output / 'phase3a_report.md').write_text('\n\n'.join(sections) + '\n')
