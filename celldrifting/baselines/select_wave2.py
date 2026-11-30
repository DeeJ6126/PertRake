"""Select Stage A winner preset and validate Stage A/B/Eval/Audit completion."""

import argparse
import json
import math
from pathlib import Path

from .. import DEFAULT_ROOT, write_json

FAMILY_PRESETS = {
    'state': (
        ('A_st_h512_L4_s64', 8),
        ('B_st_h512_L4_s128', 4),
        ('C_st_h768_L6_s64', 8),
    ),
    'perturbnet': (
        ('A_pn_z10_nb', None),
        ('B_pn_z10_zinb', None),
        ('C_pn_z32_nb', None),
    ),
}

FAMILY_DIR_PREFIX = {
    'state': 'state_st_stageA_',
    'perturbnet': 'perturbnet_stageA_',
}

SURROGATE_OBJECTIVE = 'wave1_internal_fast_surrogate_index'


def _load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _validate_sel(sel, label):
    if sel is None:
        raise ValueError(f'Missing best_internal_sel for {label}')
    val = float(sel)
    if not math.isfinite(val) or val <= -1e8 or val >= 1e8:
        raise ValueError(f'Invalid best_internal_sel={sel!r} for {label}')
    return val


def verify_completed_target(
    target,
    path,
    *,
    preset=None,
    sets_per_batch=None,
    feature_set=None,
    hidden_dim=256,
    steps=None,
    scvi_steps=None,
    flow_steps=None,
    seed=42,
):
    """Verify exact configuration match & required output files; raise ValueError/FileNotFoundError if incomplete."""
    p = Path(path)
    if target == 'gaussian_audit':
        if not p.is_file():
            raise FileNotFoundError(f'Missing gaussian audit JSON: {p}')
        data = _load_json(p)
        diag = data.get('training_data_conversion_diagnostic') or {}
        if 'PRnet' not in diag or 'chemCPA_v2' not in diag:
            raise ValueError(f'Incomplete gaussian audit JSON {p}: missing PRnet/chemCPA_v2 sections')
        return data

    if target in ('state_stageA', 'state_full'):
        summary_path = p / 'train_summary.json'
        ckpt_path = p / 'best.pt'
        if not summary_path.is_file() or not ckpt_path.is_file():
            raise FileNotFoundError(f'Missing summary or best.pt in {p}')
        s = _load_json(summary_path)
        expected_mode = 'internal' if target == 'state_stageA' else 'full'
        if s.get('model') != 'STATE-ST' or s.get('mode') != expected_mode:
            raise ValueError(f'STATE summary mismatch in {summary_path}: {s.get("model")}/{s.get("mode")}')
        if preset is not None and s.get('preset') != preset:
            raise ValueError(f'STATE preset mismatch in {summary_path}: expected {preset}, got {s.get("preset")}')
        if int(s.get('seed', -1)) != int(seed):
            raise ValueError(f'STATE seed mismatch in {summary_path}: expected {seed}, got {s.get("seed")}')
        if steps is not None and int(s.get('steps', -1)) != int(steps):
            raise ValueError(f'STATE steps mismatch in {summary_path}: expected {steps}, got {s.get("steps")}')
        if target == 'state_stageA':
            if s.get('surrogate_objective_name') != SURROGATE_OBJECTIVE:
                raise ValueError(f'STATE surrogate mismatch in {summary_path}: {s.get("surrogate_objective_name")!r}')
            _validate_sel(s.get('best_internal_sel'), f'{preset} ({summary_path})')
        return s

    if target == 'state_eval':
        for fname in ('official_val_v2_native.json', 'official_val_v2_poisson.json'):
            fp = p / fname
            if not fp.is_file():
                raise FileNotFoundError(f'Missing STATE eval report: {fp}')
            rep = _load_json(fp)
            meta = rep.get('model_meta') or {}
            if meta.get('model') != 'STATE-ST':
                raise ValueError(f'STATE eval model mismatch in {fp}: {meta.get("model")!r}')
            if preset is not None and meta.get('preset') != preset:
                raise ValueError(f'STATE eval preset mismatch in {fp}: expected {preset}, got {meta.get("preset")!r}')
        return True

    if target in ('pn_stageA', 'pn_full'):
        summary_path = p / 'train_summary.json'
        ckpt_path = p / 'best.pt'
        if not summary_path.is_file() or not ckpt_path.is_file():
            raise FileNotFoundError(f'Missing summary or best.pt in {p}')
        s = _load_json(summary_path)
        expected_mode = 'internal' if target == 'pn_stageA' else 'full'
        if s.get('model') != 'PerturbNet-Morgan' or s.get('mode') != expected_mode:
            raise ValueError(f'PerturbNet summary mismatch in {summary_path}: {s.get("model")}/{s.get("mode")}')
        if preset is not None and s.get('preset') != preset:
            raise ValueError(f'PerturbNet preset mismatch in {summary_path}: expected {preset}, got {s.get("preset")}')
        if int(s.get('seed', -1)) != int(seed):
            raise ValueError(f'PerturbNet seed mismatch in {summary_path}: expected {seed}, got {s.get("seed")}')
        if scvi_steps is not None and int(s.get('scvi_steps', -1)) != int(scvi_steps):
            raise ValueError(f'PerturbNet scvi_steps mismatch in {summary_path}: expected {scvi_steps}, got {s.get("scvi_steps")}')
        if flow_steps is not None and int(s.get('flow_steps', -1)) != int(flow_steps):
            raise ValueError(f'PerturbNet flow_steps mismatch in {summary_path}: expected {flow_steps}, got {s.get("flow_steps")}')
        if target == 'pn_stageA':
            if s.get('surrogate_objective_name') != SURROGATE_OBJECTIVE:
                raise ValueError(f'PerturbNet surrogate mismatch in {summary_path}: {s.get("surrogate_objective_name")!r}')
            _validate_sel(s.get('best_internal_sel'), f'{preset} ({summary_path})')
        return s

    if target == 'pn_eval':
        for fname in ('official_val_v2_native.json', 'official_val_v2_poisson.json', 'official_val_v2_global_dmso_lib.json'):
            fp = p / fname
            if not fp.is_file():
                raise FileNotFoundError(f'Missing PerturbNet eval report: {fp}')
            rep = _load_json(fp)
            meta = rep.get('model_meta') or {}
            if meta.get('model') != 'PerturbNet-Morgan':
                raise ValueError(f'PerturbNet eval model mismatch in {fp}: {meta.get("model")!r}')
            if preset is not None and meta.get('preset') != preset:
                raise ValueError(f'PerturbNet eval preset mismatch in {fp}: expected {preset}, got {meta.get("preset")!r}')
        return True

    if target == 'prnet_attr':
        summary_path = p / 'train_summary.json'
        ckpt_path = p / 'best.pt'
        eval_path = p / 'official_val_v2_native.json'
        if not summary_path.is_file() or not ckpt_path.is_file() or not eval_path.is_file():
            raise FileNotFoundError(f'Missing summary, best.pt, or eval JSON in {p}')
        s = _load_json(summary_path)
        if feature_set is not None and s.get('feature_set') != feature_set:
            raise ValueError(f'PRnet feature_set mismatch in {summary_path}: expected {feature_set}, got {s.get("feature_set")}')
        if int(s.get('hidden_dim', -1)) != int(hidden_dim):
            raise ValueError(f'PRnet hidden_dim mismatch in {summary_path}: expected {hidden_dim}, got {s.get("hidden_dim")}')
        if steps is not None and int(s.get('steps', -1)) != int(steps):
            raise ValueError(f'PRnet steps mismatch in {summary_path}: expected {steps}, got {s.get("steps")}')
        if int(s.get('seed', -1)) != int(seed):
            raise ValueError(f'PRnet seed mismatch in {summary_path}: expected {seed}, got {s.get("seed")}')
        ev = _load_json(eval_path)
        meta = ev.get('model_meta') or {}
        if feature_set is not None and meta.get('model') != f'PRnet+{feature_set}':
            raise ValueError(f'PRnet eval model mismatch in {eval_path}: {meta.get("model")!r}')
        return s

    raise ValueError(f'Unknown verify target {target!r}')


def select_stage_a_winner(
    family,
    base_dir,
    *,
    expected_seed=42,
    expected_state_steps=12000,
    expected_pn_scvi_steps=8000,
    expected_pn_flow_steps=12000,
    out_json=None,
):
    """Validate all 3 Stage A presets against requested budgets, pick highest best_internal_sel, and write JSON."""
    if family not in FAMILY_PRESETS:
        raise ValueError(f'Unknown family {family!r}; expected {tuple(FAMILY_PRESETS)}')
    base_dir = Path(base_dir)
    prefix = FAMILY_DIR_PREFIX[family]

    candidates = []
    for idx, (preset, sets_per_batch) in enumerate(FAMILY_PRESETS[family]):
        run_dir = base_dir / f'{prefix}{preset}'
        if family == 'state':
            summary = verify_completed_target(
                'state_stageA', run_dir, preset=preset, steps=expected_state_steps, seed=expected_seed
            )
        else:
            summary = verify_completed_target(
                'pn_stageA', run_dir, preset=preset,
                scvi_steps=expected_pn_scvi_steps, flow_steps=expected_pn_flow_steps, seed=expected_seed,
            )
        sel = _validate_sel(summary.get('best_internal_sel'), preset)
        n_params = int(summary.get('n_trainable_params', 0))
        candidates.append(dict(
            preset=preset,
            sets_per_batch=sets_per_batch,
            best_internal_sel=sel,
            n_trainable_params=n_params,
            gpu_hours=float(summary.get('gpu_hours', 0.0)),
            order_idx=idx,
            run_dir=str(run_dir),
        ))

    winner = min(
        candidates,
        key=lambda c: (-c['best_internal_sel'], c['n_trainable_params'], c['order_idx']),
    )
    payload = dict(
        family=family,
        expected_seed=int(expected_seed),
        winner_preset=winner['preset'],
        winner_sets_per_batch=winner['sets_per_batch'],
        winner_best_internal_sel=winner['best_internal_sel'],
        winner_n_trainable_params=winner['n_trainable_params'],
        candidates=candidates,
    )
    target = Path(out_json) if out_json is not None else base_dir / f'{family}_stageA_selection.json'
    write_json(target, payload)
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=tuple(FAMILY_PRESETS))
    parser.add_argument('--base-dir', type=Path, default=Path(DEFAULT_ROOT) / 'Runs' / 'Baselines_v2')
    parser.add_argument('--out-json', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--state-steps', type=int, default=12000)
    parser.add_argument('--pn-scvi-steps', type=int, default=8000)
    parser.add_argument('--pn-flow-steps', type=int, default=12000)

    parser.add_argument('--verify-target', choices=(
        'gaussian_audit', 'state_stageA', 'state_full', 'state_eval',
        'pn_stageA', 'pn_full', 'pn_eval', 'prnet_attr',
    ))
    parser.add_argument('--target-path', type=Path)
    parser.add_argument('--preset', type=str)
    parser.add_argument('--feature-set', type=str)
    parser.add_argument('--hidden-dim', type=int, default=256)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--scvi-steps', type=int)
    parser.add_argument('--flow-steps', type=int)
    args = parser.parse_args(argv)

    if args.verify_target is not None:
        if args.target_path is None:
            parser.error('--target-path is required with --verify-target')
        verify_completed_target(
            args.verify_target,
            args.target_path,
            preset=args.preset,
            feature_set=args.feature_set,
            hidden_dim=args.hidden_dim,
            steps=args.steps,
            scvi_steps=args.scvi_steps,
            flow_steps=args.flow_steps,
            seed=args.seed,
        )
        return

    if args.family is None:
        parser.error('Must pass either --family or --verify-target')
    payload = select_stage_a_winner(
        args.family,
        args.base_dir,
        expected_seed=args.seed,
        expected_state_steps=args.state_steps,
        expected_pn_scvi_steps=args.pn_scvi_steps,
        expected_pn_flow_steps=args.pn_flow_steps,
        out_json=args.out_json,
    )
    print(f'WINNER_PRESET={payload["winner_preset"]}')
    if payload['winner_sets_per_batch'] is not None:
        print(f'WINNER_SETS_PER_BATCH={payload["winner_sets_per_batch"]}')


if __name__ == '__main__':
    main()
