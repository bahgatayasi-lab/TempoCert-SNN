"""Matched single/mixed-event radius-1 control, fixed before execution."""
import numpy as np
from tempocert_snn.training.readout_expansion import order_rows, expansion_profiles


def placements(horizon, gap, starts, *, repeats=1):
    rows = order_rows(horizon, gap, repeats=repeats)
    if not starts or len(set(starts)) != len(starts):
        raise ValueError('nonempty unique placement list required')
    if any(type(a) is not int or a < 0 or 2*a+1 >= len(rows) for a in starts):
        raise ValueError('placement outside horizon')
    return [rows[2*a+y] for a in starts for y in (0, 1)]


def mixed_profiles():
    prior = expansion_profiles()['radius1']
    base = prior['train']
    # Same first 18 rows in both profiles; six additional rows replace
    # a balanced single-event duplication with balanced repeated motifs.
    repeated = placements(13, 3, [0, 1, 2], repeats=2)
    validation = prior['validation'] + placements(14, 3, [3, 4], repeats=2)
    challenges = dict(prior['challenges'])
    challenges.update(
        fresh_single_h16=placements(16, 3, [9, 10, 11, 12]),
        fresh_repeat_gap3_h16=placements(16, 3, [4, 5, 6], repeats=2),
        fresh_repeat_gap4_h18=placements(18, 4, [3, 4, 5], repeats=2))
    return {
        'single_control': dict(epsilon=1, train=base + base[:6],
            validation=validation, challenges=challenges),
        'mixed_events': dict(epsilon=1, train=base + repeated,
            validation=validation, challenges=challenges)}


def mixed_comparisons(results, head_seeds, budget):
    """Paired differences averaged within backbone, with no iid head claim.

    Separate the mixture effect on clean/prefix heads from the robust-loss
    effect within each mixture. Also report their difference in differences.
    """
    output = []
    for result in results:
        profiles = result['profiles']
        for condition in sorted(next(iter(profiles['single_control']['head_runs'].values()))['arms']['prefix_head']['challenges']):
            for metric in ('clean_accuracy', 'exact_robust_accuracy', 'prefix_certified_accuracy'):
                values = []
                for seed in head_seeds:
                    key = str(seed)
                    if any(key not in profiles[p]['head_runs'] for p in profiles):
                        continue
                    def value(p, arm):
                        e = profiles[p]['head_runs'][key]['arms'][arm]['challenges'][condition]
                        return e['budgets'][str(budget)][metric] if metric == 'prefix_certified_accuracy' else e[metric]
                    sc = value('single_control', 'clean_head')
                    sp = value('single_control', 'prefix_head')
                    mc = value('mixed_events', 'clean_head')
                    mp = value('mixed_events', 'prefix_head')
                    values.append(dict(head_seed=seed,
                        mixed_minus_single_clean=mc-sc,
                        mixed_minus_single_prefix=mp-sp,
                        prefix_minus_clean_single=sp-sc,
                        prefix_minus_clean_mixed=mp-mc,
                        difference_in_differences=(mp-mc)-(sp-sc)))
                keys = [k for k in values[0] if k != 'head_seed'] if values else []
                output.append(dict(backbone_seed=result['backbone_seed'], condition=condition,
                    metric=metric, completed_head_runs=len(values), per_head=values,
                    backbone_means={k:float(np.mean([v[k] for v in values])) for k in keys}))
    return output
