"""Equal-weight hierarchy, coverage, and task-level protocol scores."""

import math

from .protocol import (ERROR_METRICS, METRIC_NAMES, METRIC_WEIGHTS, PROTOCOL_VERSION,
                       SWD_SEEDS, TASKS, TASK_WEIGHTS, metric_to_score)

AXES = ('plate', 'drug', 'dose', 'parent_group', 'line')


def _coverage(valid, total):
    return {'valid_items': valid, 'total_items': total}


def _seed_metric(table, task, name):
    items = table.loc[table.task == task]
    valid = items.loc[items.valid]
    result = dict(model_value=None, baseline_value=None, **_coverage(len(valid), len(items)))
    if valid.empty:
        return result
    axes = [axis for axis in AXES if axis in items]
    values = ['model_value', 'baseline_value'] if name in ERROR_METRICS else ['model_value']
    reduced = valid[[*axes, *values]]
    for i in range(len(axes) - 1):
        reduced = reduced.groupby(axes[i + 1:], as_index=False, sort=False, observed=True)[values].mean()
    result.update(reduced[values].mean().to_dict())
    return result


def _mean_if_covered(per_seed, key):
    values = [values[key] for values in per_seed.values()]
    return None if any(value is None for value in values) else math.fsum(values) / len(values)


def _metric_result(tables, task, name):
    per_seed = {seed: _seed_metric(tables[seed][name], task, name) for seed in SWD_SEEDS}
    model = _mean_if_covered(per_seed, 'model_value')
    baseline = _mean_if_covered(per_seed, 'baseline_value')
    score = None
    if model is not None:
        score = metric_to_score(name, model, baseline)
    coverage = _coverage(sum(row['valid_items'] for row in per_seed.values()),
                         sum(row['total_items'] for row in per_seed.values()))
    return dict(model_value=model, baseline_value=baseline, score=score,
                coverage=coverage, per_seed=per_seed)


def aggregate_scores(tables, supplements=()):
    """Reduce every seed's raw tables, then score the three-seed averages."""
    if set(tables) != set(SWD_SEEDS):
        raise ValueError(f'Expected evaluation seeds {SWD_SEEDS}')
    tasks, supplementary = {}, {}
    for task in (*TASKS, *supplements):
        metrics = {name: _metric_result(tables, task, name) for name in METRIC_NAMES}
        result = {'metrics': metrics}
        if task in TASK_WEIGHTS:
            score = None
            if all(metric['score'] is not None for metric in metrics.values()):
                score = math.fsum(METRIC_WEIGHTS[name][task] * metric['score']
                                  for name, metric in metrics.items()) / 100.0
            tasks[task] = dict(result, score=score)
        else:
            supplementary[task] = result
    overall = None
    if all(result['score'] is not None for result in tasks.values()):
        overall = math.fsum(TASK_WEIGHTS[task] * tasks[task]['score'] for task in TASKS)
    return dict(protocol_version=PROTOCOL_VERSION, overall_score=overall, tasks=tasks, supplements=supplementary)
