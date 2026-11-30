"""Frozen Full Tahoe evaluation constants and score transforms."""

PROTOCOL_VERSION = 'v2-2a'
TASKS = ('new_drug', 'new_line', 'combo', 'double_new')
TASK_WEIGHTS = dict.fromkeys(TASKS, 1.0 / len(TASKS))
VALIDATION_ROLES = {task: f'validation_{task}' for task in TASKS}
TEST_ROLES = {task: f'test_{task}' for task in TASKS}
SUPPLEMENT_ROLES = ('supplement_test_drug_validation_line', 'supplement_validation_drug_test_line')
ROLE_TO_TASK = {role: task for roles in (VALIDATION_ROLES, TEST_ROLES) for task, role in roles.items()}
SPLIT_ROLES = {
    'validation': tuple(VALIDATION_ROLES.values()),
    'test_locked': (*TEST_ROLES.values(), *SUPPLEMENT_ROLES),
}
ERROR_METRICS = ('population_log1p_mae', 'swd', 'deg_log1p_rmse', 'dose_delta_log1p_rmse')
CORR_METRICS = ('drug_spec_pearson', 'line_spec_pearson')
RATE_METRICS = ('deg_sign_acc', 'drug_pds')
METRIC_NAMES = (*ERROR_METRICS, 'deg_sign_acc', *CORR_METRICS, 'drug_pds')
METRIC_WEIGHTS = {
    name: dict(zip(TASKS, weights))
    for name, weights in zip(METRIC_NAMES, (
        (10, 10, 10, 10), (15, 15, 15, 15), (10, 10, 10, 10), (15, 15, 15, 15),
        (5, 5, 5, 5), (30, 10, 20, 20), (10, 30, 20, 20), (5, 5, 5, 5),
    ))
}
SWD_SEEDS = (71042, 71043, 71044)
PCA_DIR_SEED = 42
N_PCA = 64
N_DIRS = 128
N_PRED_CELLS = 256
TOP_K_DEG = 50
DOSES = (0.05, 0.5, 5.0)
PUBLIC_COLUMNS = ('local_idx', 'cond_id', 'role', 'task', 'is_supplement', 'line', 'plate', 'drug',
                  'parent_group', 'dose', 'n_cells', 'dmso_pool_id', 'dmso_n', 'm_swd')
REFERENCE_COMPLETE = 'reference.complete.json'


def error_to_score(E, B):
    return 100.0 if B == 0.0 and E == 0.0 else 100.0 * B / (B + E)


def corr_to_score(r):
    return 50.0 * (1.0 + r)


def rate_to_score(v):
    return 100.0 * v


def metric_to_score(name, model_value, baseline_value=None):
    """Convert a covered raw metric to its protocol score."""
    if name in ERROR_METRICS:
        return error_to_score(model_value, baseline_value)
    if name in CORR_METRICS:
        return corr_to_score(model_value)
    if name in RATE_METRICS:
        return rate_to_score(model_value)
    raise ValueError(f'Unknown metric {name!r}')
