"""Unblind Fig. 3 cross-family LLM-as-a-Judge votes and compute rigorous statistics.

Reads data/cache/judge_shards/blind_key.json and data/cache/judge_outputs/*.jsonl,
verifies 1,000/1,000 pair coverage and valid votes, unblinds A/B -> G7 vs comparator,
and computes:
  - Pair-level (N=500 per matchup) & patient-level majority (N=100 independent patients)
    win / tie / loss rates, non-tie win rates, exact two-sided binomial test p-values
  - Inter-round reliability across the 5 randomized rounds: Fleiss' kappa, mean pairwise
    Cohen's kappa, unanimous (5/5) & strong majority (>=4/5) agreement rates
  - Position-bias audit (raw A vs B preference rate)
  - Stratified subgroup breakdown (Single-Disease vs Multimorbidity vs Pure NORM + 6 strata)

Exports:
  - results/fig3_judge_results.json
  - results/tables/fig3_judge_summary.csv
  - results/tables/fig3_judge_summary.tex
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import CACHE_DIR, ROOT
from src.phase3 import read_json, write_json

DEFAULT_BLIND_KEY = CACHE_DIR / 'judge_shards' / 'blind_key.json'
DEFAULT_JUDGE_OUTPUTS_DIR = CACHE_DIR / 'judge_outputs'
DEFAULT_RESULTS_DIR = ROOT / 'results'

DIMENSIONS = ('clinical_accuracy', 'lead_traceability', 'logical_consistency', 'overall')
VALID_VOTES = {'A', 'B', 'tie'}
OUTCOMES = ('G7_win', 'tie', 'comp_win')


def _fleiss_kappa(matrix):
    """Compute Fleiss' kappa for N subjects x k categories (each row sums to n raters)."""
    mat = np.asarray(matrix, dtype=float)
    n_subjects, n_cats = mat.shape
    if n_subjects == 0:
        return None
    row_sums = mat.sum(axis=1)
    n_raters = row_sums[0]
    if n_raters <= 1 or not np.allclose(row_sums, n_raters):
        raise ValueError('Fleiss kappa requires equal number of raters (>1) per subject')
    p_j = mat.sum(axis=0) / (n_subjects * n_raters)
    p_e = float(np.sum(p_j ** 2))
    p_i = (np.sum(mat ** 2, axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = float(np.mean(p_i))
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_bar) < 1e-12 else 0.0
    return (p_bar - p_e) / (1.0 - p_e)


def _cohen_kappa(y1, y2, labels=OUTCOMES):
    n = len(y1)
    if n == 0:
        return None
    p_o = sum(a == b for a, b in zip(y1, y2, strict=True)) / n
    c1 = Counter(y1)
    c2 = Counter(y2)
    p_e = sum((c1[lbl] / n) * (c2[lbl] / n) for lbl in labels)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_o) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def _mean_pairwise_cohen_kappa(rounds_by_case):
    """rounds_by_case: list of length N, each item is list of length R (5) outcomes."""
    n_rounds = len(rounds_by_case[0])
    kappas = []
    for i in range(n_rounds):
        col_i = [row[i] for row in rounds_by_case]
        for j in range(i + 1, n_rounds):
            col_j = [row[j] for row in rounds_by_case]
            kappas.append(_cohen_kappa(col_i, col_j))
    return float(np.mean(kappas)) if kappas else None


def _exact_binom_stats(wins, ties, losses):
    n = wins + ties + losses
    decisive = wins + losses
    pval = float(binomtest(wins, decisive, p=0.5, alternative='two-sided').pvalue) if decisive > 0 else 1.0
    return {
        'n': n,
        'g7_wins': wins,
        'ties': ties,
        'comparator_wins': losses,
        'g7_win_rate': wins / n if n else None,
        'tie_rate': ties / n if n else None,
        'comparator_win_rate': losses / n if n else None,
        'decisive_n': decisive,
        'g7_non_tie_win_rate': wins / decisive if decisive else None,
        'exact_binomial_p_two_sided': pval,
    }


def _majority_outcome(outcomes):
    """Resolve 5-round patient-level consensus outcome."""
    c = Counter(outcomes)
    g7_w, comp_w, tie_w = c['G7_win'], c['comp_win'], c['tie']
    if g7_w > comp_w and g7_w >= tie_w:
        return 'G7_win'
    if comp_w > g7_w and comp_w >= tie_w:
        return 'comp_win'
    return 'tie'


def _unblind_vote(vote, report_a_group, report_b_group):
    if vote == 'tie':
        return 'tie'
    winner = report_a_group if vote == 'A' else report_b_group
    return 'G7_win' if winner == 'G7' else 'comp_win'


def _load_judge_votes(outputs_dir, blind_key):
    outputs_dir = Path(outputs_dir)
    expected_ids = {p['pair_id'] for p in blind_key['pairs']}
    votes = {}
    errors = []
    files = sorted(outputs_dir.glob('*.jsonl')) if outputs_dir.exists() else []
    for path in files:
        with path.open('r', encoding='utf-8') as handle:
            for lineno, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    errors.append(f'{path.name}:{lineno} invalid JSON: {exc}')
                    continue
                pid = obj.get('pair_id')
                if pid not in expected_ids:
                    errors.append(f'{path.name}:{lineno} unexpected pair_id: {pid!r}')
                    continue
                if pid in votes:
                    errors.append(f'{path.name}:{lineno} duplicate pair_id: {pid}')
                    continue
                bad_dim = [d for d in DIMENSIONS if obj.get(d) not in VALID_VOTES]
                if bad_dim:
                    errors.append(f'{path.name}:{lineno} invalid vote(s) for {bad_dim}: {[obj.get(d) for d in bad_dim]}')
                    continue
                votes[pid] = obj
    missing = sorted(expected_ids - set(votes))
    return votes, missing, errors, [p.name for p in files]


def _analyze_matchup(pairs, votes):
    by_case = {}
    for p in pairs:
        by_case.setdefault(p['ecg_id'], []).append(p)
    for plist in by_case.values():
        plist.sort(key=lambda x: x['round_idx'])

    dimensions_out = {}
    for dim in DIMENSIONS:
        pair_outcomes = []
        raw_ab = Counter()
        for p in pairs:
            v = votes[p['pair_id']][dim]
            raw_ab[v] += 1
            pair_outcomes.append(_unblind_vote(v, p['report_a_group'], p['report_b_group']))
        pc = Counter(pair_outcomes)
        pair_stats = _exact_binom_stats(pc['G7_win'], pc['tie'], pc['comp_win'])

        rounds_by_case = []
        fleiss_mat = []
        case_majority = []
        unanimous = 0
        strong_maj = 0
        for ecg_id in sorted(by_case):
            outs = [
                _unblind_vote(votes[p['pair_id']][dim], p['report_a_group'], p['report_b_group'])
                for p in by_case[ecg_id]
            ]
            rounds_by_case.append(outs)
            row = [outs.count(lbl) for lbl in OUTCOMES]
            fleiss_mat.append(row)
            top_count = max(row)
            if top_count == len(outs):
                unanimous += 1
            if top_count >= len(outs) - 1:
                strong_maj += 1
            case_majority.append(_majority_outcome(outs))

        mc = Counter(case_majority)
        case_stats = _exact_binom_stats(mc['G7_win'], mc['tie'], mc['comp_win'])

        # Subgroup breakdowns (pair-level and case-level majority)
        subgroups = {}
        subgroup_defs = {
            'pure_norm': lambda p: p['stratum'] == 'NORM',
            'single_disease': lambda p: p['disease_count'] == 1,
            'multimorbidity': lambda p: p['disease_count'] >= 2,
            'localized': lambda p: bool(p['localized']),
            **{f'stratum_{s}': (lambda p, s=s: p['stratum'] == s)
               for s in ('NORM', 'localized_MI', 'CD', 'STTC', 'HYP', 'multimorbidity')},
        }
        for sub_name, pred in subgroup_defs.items():
            sub_pairs = [p for p in pairs if pred(p)]
            sp_c = Counter(
                _unblind_vote(votes[p['pair_id']][dim], p['report_a_group'], p['report_b_group'])
                for p in sub_pairs
            )
            sub_case_ids = sorted({p['ecg_id'] for p in sub_pairs})
            sc_c = Counter(
                _majority_outcome([
                    _unblind_vote(votes[p['pair_id']][dim], p['report_a_group'], p['report_b_group'])
                    for p in by_case[cid]
                ])
                for cid in sub_case_ids
            )
            subgroups[sub_name] = {
                'pair_level': _exact_binom_stats(sp_c['G7_win'], sp_c['tie'], sp_c['comp_win']),
                'patient_majority': _exact_binom_stats(sc_c['G7_win'], sc_c['tie'], sc_c['comp_win']),
            }

        n_pairs = len(pairs)
        dimensions_out[dim] = {
            'pair_level': pair_stats,
            'patient_majority': case_stats,
            'inter_round_agreement': {
                'n_patients': len(by_case),
                'n_rounds': len(rounds_by_case[0]) if rounds_by_case else 0,
                'fleiss_kappa': _fleiss_kappa(fleiss_mat),
                'mean_pairwise_cohen_kappa': _mean_pairwise_cohen_kappa(rounds_by_case),
                'unanimous_rate': unanimous / len(by_case) if by_case else None,
                'strong_majority_rate': strong_maj / len(by_case) if by_case else None,
            },
            'position_bias_audit': {
                'pick_A': raw_ab['A'],
                'pick_B': raw_ab['B'],
                'pick_tie': raw_ab['tie'],
                'rate_A': raw_ab['A'] / n_pairs if n_pairs else None,
                'rate_B': raw_ab['B'] / n_pairs if n_pairs else None,
                'abs_A_minus_B': abs(raw_ab['A'] - raw_ab['B']) / n_pairs if n_pairs else None,
            },
            'subgroups': subgroups,
        }
    return dimensions_out


MODEL_DISPLAY = {
    'gemini-4-neon-low': 'Gemini 4 Neon (Low)',
    'claude-sonnet-5-5-medium': 'Claude Sonnet 5.5 (Medium)',
}


def _display_name(model_id):
    return MODEL_DISPLAY.get(model_id, model_id)


def compute_cross_family_audit(blind_key, primary_votes, cross_dir, *,
                               primary_model='gemini-4-neon-low',
                               cross_model='claude-sonnet-5-5-medium'):
    cross_votes, _, errors, files = _load_judge_votes(cross_dir, blind_key)
    if errors:
        raise RuntimeError(f'Cross-family judge validation errors ({len(errors)}): {errors[:5]}')
    pair_by_id = {p['pair_id']: p for p in blind_key['pairs']}
    overlap_ids = sorted(set(primary_votes) & set(cross_votes))
    overlap_pairs = [pair_by_id[pid] for pid in overlap_ids]

    def _subset_audit(sub_pairs):
        out = {}
        for dim in DIMENSIONS:
            y_prim = [
                _unblind_vote(primary_votes[p['pair_id']][dim], p['report_a_group'], p['report_b_group'])
                for p in sub_pairs
            ]
            y_cross = [
                _unblind_vote(cross_votes[p['pair_id']][dim], p['report_a_group'], p['report_b_group'])
                for p in sub_pairs
            ]
            n = len(sub_pairs)
            raw_agree = sum(a == b for a, b in zip(y_prim, y_cross, strict=True))
            decisive_pairs = [(a, b) for a, b in zip(y_prim, y_cross, strict=True) if a != 'tie' and b != 'tie']
            decisive_agree = sum(a == b for a, b in decisive_pairs)
            cp = Counter(y_prim)
            cc = Counter(y_cross)
            out[dim] = {
                'n': n,
                'raw_agreement_count': raw_agree,
                'raw_agreement_rate': raw_agree / n if n else None,
                'non_tie_both_n': len(decisive_pairs),
                'non_tie_agreement_count': decisive_agree,
                'non_tie_agreement_rate': decisive_agree / len(decisive_pairs) if decisive_pairs else None,
                'cohen_kappa': _cohen_kappa(y_prim, y_cross),
                'cohen_kappa_decisive': (
                    _cohen_kappa([a for a, _ in decisive_pairs], [b for _, b in decisive_pairs], labels=('G7_win', 'comp_win'))
                    if decisive_pairs else None
                ),
                'primary_judge': _exact_binom_stats(cp['G7_win'], cp['tie'], cp['comp_win']),
                'cross_family_judge': _exact_binom_stats(cc['G7_win'], cc['tie'], cc['comp_win']),
            }
        return out

    return {
        'audited_at_utc': datetime.now(timezone.utc).isoformat(),
        'primary_judge_model': primary_model,
        'primary_judge_display': _display_name(primary_model),
        'cross_family_judge_model': cross_model,
        'cross_family_judge_display': _display_name(cross_model),
        'protocol_sha256': blind_key['protocol_sha256'],
        'cross_family_files': files,
        'overlap_pairs_n': len(overlap_pairs),
        'overlap_by_matchup': dict(Counter(p['matchup'] for p in overlap_pairs)),
        'all_overlap': _subset_audit(overlap_pairs),
        'by_matchup': {
            m_name: _subset_audit([p for p in overlap_pairs if p['matchup'] == m_name])
            for m_name in ('G7_vs_G2', 'G7_vs_G3')
        },
    }


def evaluate_judge(blind_key_path=DEFAULT_BLIND_KEY, outputs_dir=DEFAULT_JUDGE_OUTPUTS_DIR,
                   results_dir=DEFAULT_RESULTS_DIR, *, judge_model='gemini-4-neon-low',
                   cross_family_dir=None, cross_family_model='claude-sonnet-5-5-medium',
                   allow_partial=False):
    blind_key = read_json(Path(blind_key_path))
    votes, missing, errors, files = _load_judge_votes(outputs_dir, blind_key)
    if errors:
        raise RuntimeError(f'Judge output validation errors ({len(errors)}): {errors[:5]}')
    if missing and not allow_partial:
        raise RuntimeError(f'Incomplete judge outputs: {len(missing)}/{blind_key["total_pairs"]} pairs missing')

    present_pairs = [p for p in blind_key['pairs'] if p['pair_id'] in votes]
    matchups = {}
    csv_rows = []
    for matchup_name in ('G7_vs_G2', 'G7_vs_G3'):
        m_pairs = [p for p in present_pairs if p['matchup'] == matchup_name]
        if not m_pairs:
            continue
        m_stats = _analyze_matchup(m_pairs, votes)
        matchups[matchup_name] = m_stats
        for dim in DIMENSIONS:
            ps = m_stats[dim]['pair_level']
            cs = m_stats[dim]['patient_majority']
            ag = m_stats[dim]['inter_round_agreement']
            csv_rows.append({
                'matchup': matchup_name,
                'dimension': dim,
                'pairs_n': ps['n'],
                'pair_g7_win_rate': ps['g7_win_rate'],
                'pair_tie_rate': ps['tie_rate'],
                'pair_comp_win_rate': ps['comparator_win_rate'],
                'pair_binom_p': ps['exact_binomial_p_two_sided'],
                'patients_n': cs['n'],
                'patient_g7_win_rate': cs['g7_win_rate'],
                'patient_tie_rate': cs['tie_rate'],
                'patient_comp_win_rate': cs['comparator_win_rate'],
                'patient_binom_p': cs['exact_binomial_p_two_sided'],
                'fleiss_kappa': ag['fleiss_kappa'],
                'mean_cohen_kappa': ag['mean_pairwise_cohen_kappa'],
                'unanimous_rate': ag['unanimous_rate'],
            })

    summary = {
        'evaluated_at_utc': datetime.now(timezone.utc).isoformat(),
        'judge_model': judge_model,
        'protocol_sha256': blind_key['protocol_sha256'],
        'subset_sha256': blind_key['subset_sha256'],
        'cohort_n': blind_key['cohort_n'],
        'num_rounds': blind_key['num_rounds'],
        'total_expected_pairs': blind_key['total_pairs'],
        'evaluated_pairs': len(present_pairs),
        'files_loaded': files,
        'matchups': matchups,
    }

    results_dir = Path(results_dir)
    tables_dir = results_dir / 'tables'
    tables_dir.mkdir(parents=True, exist_ok=True)
    write_json(results_dir / 'fig3_judge_results.json', summary)

    if csv_rows:
        csv_path = tables_dir / 'fig3_judge_summary.csv'
        with csv_path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

        tex_path = tables_dir / 'fig3_judge_summary.tex'
        judge_disp = _display_name(judge_model)
        lines = [
            r'\begin{table*}[t]',
            r'\centering',
            r'\scriptsize',
            rf'\caption{{Blinded 5-round clinical evaluation ({judge_disp}, $N={blind_key["cohort_n"]}$ patients, {blind_key["total_pairs"]:,} randomized pairs).}}',
            r'\label{tab:fig3-judge}',
            r'\setlength{\tabcolsep}{3.5pt}',
            r'\begin{tabular}{llrrrrrrr}',
            r'\hline',
            r'Matchup & Dimension & Pair Win & Pair Tie & Pair Loss & Pat. Win & Pat. $p$ & Fleiss $\kappa$ & Cohen $\kappa$ \\',
            r'\hline',
        ]
        dim_labels = {
            'clinical_accuracy': 'Clinical Accuracy',
            'lead_traceability': 'Lead Traceability',
            'logical_consistency': 'Logical Consistency',
            'overall': 'Overall Preference',
        }
        for r in csv_rows:
            m_lbl = r['matchup'].replace('_', ' ')
            p_str = f"{r['patient_binom_p']:.2e}" if r['patient_binom_p'] < 1e-3 else f"{r['patient_binom_p']:.4f}"
            fk = '--' if r['fleiss_kappa'] is None else f"{r['fleiss_kappa']:.3f}"
            ck = '--' if r['mean_cohen_kappa'] is None else f"{r['mean_cohen_kappa']:.3f}"
            lines.append(
                f"{m_lbl} & {dim_labels[r['dimension']]} & "
                f"{r['pair_g7_win_rate']*100:.1f}\\% & {r['pair_tie_rate']*100:.1f}\\% & "
                f"{r['pair_comp_win_rate']*100:.1f}\\% & {r['patient_g7_win_rate']*100:.1f}\\% & "
                f"{p_str} & {fk} & {ck} \\\\"
            )
        lines.extend([r'\hline', r'\end{tabular}', r'\end{table*}'])
        tex_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

    print(f"Evaluated {len(present_pairs)}/{blind_key['total_pairs']} blinded judge pairs ({judge_model}):")
    for m_name, m_stats in matchups.items():
        print(f'\n=== {m_name} ===')
        for dim in DIMENSIONS:
            ps = m_stats[dim]['pair_level']
            cs = m_stats[dim]['patient_majority']
            ag = m_stats[dim]['inter_round_agreement']
            print(
                f"  {dim:<20} Pair W/T/L={ps['g7_win_rate']*100:5.1f}%/{ps['tie_rate']*100:4.1f}%/{ps['comparator_win_rate']*100:4.1f}% "
                f"(p={ps['exact_binomial_p_two_sided']:.2e}) | "
                f"Pat W/T/L={cs['g7_win_rate']*100:5.1f}%/{cs['tie_rate']*100:4.1f}%/{cs['comparator_win_rate']*100:4.1f}% "
                f"(p={cs['exact_binomial_p_two_sided']:.2e}) | "
                f"Fleiss={ag['fleiss_kappa']:.3f} Cohen={ag['mean_pairwise_cohen_kappa']:.3f}"
            )
    if cross_family_dir is not None and Path(cross_family_dir).exists():
        audit = compute_cross_family_audit(
            blind_key, votes, cross_family_dir,
            primary_model=judge_model, cross_model=cross_family_model,
        )
        write_json(results_dir / 'fig3_cross_family_audit.json', audit)
        print(f"\n=== Cross-Family Judge Audit ({audit['overlap_pairs_n']} shared pairs: "
              f"{audit['primary_judge_display']} vs {audit['cross_family_judge_display']}) ===")
        for dim in DIMENSIONS:
            d = audit['all_overlap'][dim]
            nt_str = f"{d['non_tie_agreement_rate']*100:5.1f}%" if d['non_tie_agreement_rate'] is not None else '   -- '
            print(
                f"  {dim:<20} RawAgree={d['raw_agreement_rate']*100:5.1f}% | NonTieAgree={nt_str} "
                f"(n={d['non_tie_both_n']}) | CohenK={d['cohen_kappa']:.3f} | "
                f"Neon G7Win={d['primary_judge']['g7_win_rate']*100:5.1f}% vs "
                f"Claude G7Win={d['cross_family_judge']['g7_win_rate']*100:5.1f}%"
            )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--blind-key', type=Path, default=DEFAULT_BLIND_KEY)
    parser.add_argument('--outputs-dir', type=Path, default=DEFAULT_JUDGE_OUTPUTS_DIR)
    parser.add_argument('--results-dir', type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument('--judge-model', type=str, default='gemini-4-neon-low')
    parser.add_argument('--cross-family-dir', type=Path, default=CACHE_DIR / 'judge_outputs_claude_456')
    parser.add_argument('--cross-family-model', type=str, default='claude-sonnet-5-5-medium')
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()

    evaluate_judge(
        args.blind_key, args.outputs_dir, args.results_dir,
        judge_model=args.judge_model,
        cross_family_dir=args.cross_family_dir,
        cross_family_model=args.cross_family_model,
        allow_partial=args.allow_partial,
    )


if __name__ == '__main__':
    main()
