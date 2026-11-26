"""Independent evaluation against PTB-XL labels, external anatomy and 500 Hz measurements."""

from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from sklearn.metrics import f1_score

from src.dataset import LEAD_NAMES, ROOT, SUPERCLASSES
from src.morph_probe import RELIABILITY_THRESHOLD
from src.report_text import MORPHOLOGY_FEATURES, canonical_lead, claimed_polarities, clauses, lead_names, negated, report_texts

_BERT_REPO = 'FacebookAI/xlm-roberta-large'
_BERT_FILES = ('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'sentencepiece.bpe.model')
_LABELS = {
    'NORM': r'\b(?:NORM|normal (?:ECG|electrocardiogram|tracing)|'
            r'(?:ECG|electrocardiogram|tracing) (?:is |appears )?normal|ECG within normal limits)\b|正常心电图',
    'MI': r'\b(?:MI|STEMI|NSTEMI|infarct(?:ion)?s?|myocardial necrosis)\b|心肌梗死',
    'STTC': r'\b(?:STTC|ST\s*[-–/]\s*T(?:[- ]wave)?\s+(?:chang\w*|abnormal\w*)|'
            r'repolarization (?:abnormal\w*|chang\w*)|nonspecific ST (?:chang\w*|abnormal\w*))\b|ST[‑–/-]T改变',
    'CD': r'\b(?:CD|AVB|[LR]BBB|I[V]?CD|LAFB|LPFB|WPW|pre[ -]?excitation|'
          r'(?:intraventricular )?conduction (?:disturbance|block|abnormality|delay|defect)|'
          r'(?:intraventricular delay|(?:bundle[ -]branch|fascicular|atrioventricular|AV|heart) block))\b|传导(?:异常|阻滞)',
    'HYP': r'\b(?:HYP|LVH|RVH|hypertroph\w*)\b|(?:心肌|心室|左室|右室)肥厚',
}
_NO_ABNORMAL = re.compile(
    r'^\s*(?:there (?:is|are)\s+)?(?:no|without|negative for)\s+|'
    r'\b(?:no (?:lead-specific )?abnormalit(?:y|ies)|(?:is|are) (?:normal|unremarkable))\b', re.I)


def extract_diagnoses(report):
    """Recover the five diagnoses from both JSON and affirmative clinical narration."""
    if report is None:
        return set()
    positives = set(report.get('primary_diagnoses', ())) & set(SUPERCLASSES)
    for clause in clauses(report.get('clinical_report', '')):
        for name, expression in _LABELS.items():
            matches = re.finditer(expression, clause, re.I)
            if any(not negated(clause, m.start(), m.end()) for m in matches):
                positives.add(name)
    return positives


def extract_abnormal_leads(report):
    if report is None:
        return set()
    leads = {canonical_lead(lead) for lead in report.get('abnormal_leads', [])}
    for lead, _, polarity in claimed_polarities(report):
        if polarity in {'elevated', 'depressed', 'inverted'}:
            leads.add(lead)
    for text in report_texts(report)[:2]:
        for clause in clauses(text):
            if not _NO_ABNORMAL.search(clause):
                leads.update(lead_names(clause))
    return leads


def external_leads(scp, anatomy):
    return {lead for entry in anatomy['groups'] if any(scp.get(code, -1) >= anatomy['likelihood_min']
                                                       for code in entry['codes']) for lead in entry['leads']}


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def evaluate_reports(cases, reports, morphology, *, morphology_gates=None):
    """All groups share the same gold subsets and denominator definitions."""
    anatomy = json.loads((ROOT / 'configs' / 'anatomical_leads.json').read_text())
    diagnoses, gold = [], []
    tp = fp = fn = localized = norm = norm_false = 0
    polarity_correct = polarity_total = polarity_cases = 0
    for case, report in zip(cases, reports, strict=True):
        truth = set(case['gold_diagnoses'])
        predicted = extract_diagnoses(report)
        gold.append([name in truth for name in SUPERCLASSES])
        diagnoses.append([name in predicted for name in SUPERCLASSES])
        predicted_leads = extract_abnormal_leads(report)
        gold_leads = external_leads(case['scp_diagnostic_codes'], anatomy)
        if gold_leads:
            localized += 1
            tp += len(gold_leads & predicted_leads)
            fp += len(predicted_leads - gold_leads)
            fn += len(gold_leads - predicted_leads)
        if truth == {'NORM'}:
            norm += 1
            norm_false += bool(predicted_leads)
        measured = morphology[case['ecg_id']]
        gates = (morphology_gates or {}).get(case['ecg_id'], {})
        if report is not None and measured['q_morph'] >= RELIABILITY_THRESHOLD:
            claims = [(lead, feature, polarity) for lead, feature, polarity in claimed_polarities(report)
                      if lead in LEAD_NAMES and measured['leads'][lead][MORPHOLOGY_FEATURES[feature][1]] is not None
                      and gates.get(lead, {}).get(f'{feature.lower()}_reliability') != 'low']
            polarity_cases += bool(claims)
            polarity_total += len(claims)
            polarity_correct += sum(measured['leads'][lead][MORPHOLOGY_FEATURES[feature][0]] == polarity
                                    for lead, feature, polarity in claims)
    per_class = f1_score(gold, diagnoses, average=None, zero_division=0)
    return {
        'clinical_macro_f1': float(np.mean(per_class)),
        'clinical_f1_by_class': dict(zip(SUPERCLASSES, per_class.tolist(), strict=True)),
        'anatomical_lead_consistency': {'precision': _ratio(tp, tp + fp), 'recall': _ratio(tp, tp + fn),
                                        'f1': _ratio(2 * tp, 2 * tp + fp + fn),
                                        'tp': tp, 'fp': fp, 'fn': fn, 'localized_cases': localized},
        'lead_hallucination_rate': _ratio(fp, tp + fp),
        'pure_norm_abnormal_lead_rate': _ratio(norm_false, norm),
        'pure_norm_abnormal_lead_counts': {'false_positive': norm_false, 'total': norm},
        'high_confidence_morphology': {'fidelity': _ratio(polarity_correct, polarity_total), 'correct': polarity_correct,
                                       'claims': polarity_total, 'cases_with_claims': polarity_cases,
                                       'eligible_cases': sum(morphology[c['ecg_id']]['q_morph'] >= RELIABILITY_THRESHOLD
                                                             for c in cases)},
    }


def bertscore(candidates, references):
    """Compute unrescaled multilingual BERTScore at the published layer-17 setting."""
    import torch
    from bert_score import BERTScorer
    from huggingface_hub import snapshot_download

    download = perf_counter()
    try:
        path = snapshot_download(_BERT_REPO, allow_patterns=_BERT_FILES, local_files_only=True)
        source = 'huggingface_cache'
    except OSError:
        path = snapshot_download(_BERT_REPO, allow_patterns=_BERT_FILES)
        source = 'downloaded'
    resolve = perf_counter() - download
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    start = perf_counter()
    scorer = BERTScorer(model_type=path, num_layers=17, device=device, batch_size=8,
                        use_fast_tokenizer=True, idf=False, rescale_with_baseline=False)
    load = perf_counter() - start
    start = perf_counter()
    precision, recall, f1 = scorer.score(candidates, references)
    elapsed = perf_counter() - start
    return {'model': _BERT_REPO, 'revision': Path(path).name, 'device': device,
            'layer': 17, 'source': source, 'resolve_seconds': resolve, 'load_seconds': load,
            'score_seconds': elapsed, 'pairs': len(candidates)}, [
                {'precision': float(p), 'recall': float(r), 'f1': float(f)}
                for p, r, f in zip(precision, recall, f1, strict=True)]


def _api_metrics(results):
    calls = [call for result in results for turn in result['rounds'] for call in turn['calls']]
    latencies = [call['latency_seconds'] for call in calls]
    usages = [call['usage'] for call in calls]
    prompt = sum(u['prompt_tokens'] for u in usages)
    output = sum(u['completion_tokens'] for u in usages)
    hit = sum(u.get('prompt_cache_hit_tokens', u.get('prompt_tokens_details', {}).get('cached_tokens', 0)) for u in usages)
    offpeak = (hit * .003 + (prompt - hit) * .15 + output * .60) / 1_000_000
    return {
        'responses': len(calls), 'wire_attempts': sum(call['wire_attempts'] for call in calls),
        'schema_failures': sum(call['schema_error'] is not None for call in calls),
        'model_aliases': dict(Counter(call['response_model'] for call in calls)),
        'mean_latency_seconds': float(np.mean(latencies)), 'p95_latency_seconds': float(np.quantile(latencies, .95)),
        'summed_latency_seconds': sum(latencies), 'cache_hit_prompt_tokens': hit, 'prompt_tokens': prompt,
        'completion_tokens': output, 'fold10_offpeak_usd_estimate': offpeak * 2163 / len(results),
        'fold10_peak_usd_estimate': 2 * offpeak * 2163 / len(results),
        'observed_rate_offpeak_usd': offpeak, 'response_ids': [call['response_id'] for call in calls],
    }


def evaluate_dry_run(raw, morphology, *, score_bert=True, morphology_gates=None):
    cases = raw['cases']
    groups = ('G1', 'G2', 'G6', 'G7')
    runs = {group: [case['cloud'][group] for case in cases] for group in groups}
    metrics = {}
    for group, results in runs.items():
        reports = [result['report'] for result in results]
        metrics[group] = {**evaluate_reports(cases, reports, morphology, morphology_gates=morphology_gates),
                          'api': _api_metrics(results),
                          'valid_reports': sum(report is not None for report in reports)}
    raw_g7 = [result['rounds'][0]['report'] for result in runs['G7']]
    triggered = [result for result in runs['G7'] if result['rounds'][0]['violations']]
    repaired = sum(result['verified'] is True for result in triggered)
    result = {
        'groups': metrics,
        'g7_paired_pre_verifier_metrics': evaluate_reports(cases, raw_g7, morphology, morphology_gates=morphology_gates),
        'g7_verification': {
            'first_pass': sum(not r['rounds'][0]['violations'] and r['rounds'][0]['report'] is not None
                              for r in runs['G7']),
            'triggered': len(triggered), 'repaired': repaired, 'repair_rate': _ratio(repaired, len(triggered)),
            'final_pass': sum(r['verified'] is True for r in runs['G7']),
            'initial_violation_types': dict(Counter(i['type'] for r in triggered for i in r['rounds'][0]['violations'])),
            'repair_rounds': sum(len(r['rounds']) - 1 for r in runs['G7']),
        },
    }
    if score_bert:
        pairs = [(group, case['reference_report'], case['cloud'][group]['report']['clinical_report'])
                 for group in groups for case in cases if case['cloud'][group]['report'] is not None]
        metadata, scores = bertscore([p[2] for p in pairs], [p[1] for p in pairs])
        result['bertscore_runtime'] = metadata
        for group in groups:
            group_scores = [score for (g, _, _), score in zip(pairs, scores, strict=True) if g == group]
            metrics[group]['bertscore'] = {k: float(np.mean([s[k] for s in group_scores]))
                                           for k in ('precision', 'recall', 'f1')}
    return result
