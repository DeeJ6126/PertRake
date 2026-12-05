"""Construct exactly the native baseline predictors used by the Tahoe evaluator."""

import numpy as np
import pandas as pd
import torch
from .paths import ROOT
from celldrifting.baselines.data_stream import load_allowed_dmso_libraries, open_eval_dmso_store
from celldrifting.baselines.drug_native import NATIVE_DRUG_FILE


def build_official_predictor(family, ckpt, manifest, spec, gen, device):
    with np.load(gen / "drug_features" / NATIVE_DRUG_FILE) as df:
        drug_to_idx = {str(lbl): i for i, lbl in enumerate(df["drug_labels"])}

    if family == "prnet":
        from celldrifting.baselines.prnet_runner import (
            PRnetOfficialPredictor,
            load_prnet_checkpoint,
        )

        dmso_pools = pd.read_parquet(gen / "cohort/dmso_pools.parquet")
        dmso_store = open_eval_dmso_store(ROOT, "test_locked", dmso_pools)
        wrapper, meta = load_prnet_checkpoint(ckpt, device=device, root=ROOT)
        pred = PRnetOfficialPredictor(
            wrapper,
            manifest,
            dmso_store,
            drug_to_idx,
            torch.device(device),
            poisson_sensitivity=False,
            cond_batch=16,
        )
        post_fn = lambda r: r
        extra_meta = dict(
            model="PRnet",
            split=spec["ref_name"],
            readout="native_gaussian",
            n_params=meta.get("n_params"),
            gpu_hours=meta.get("gpu_hours"),
            cells_drawn=meta.get("cells_drawn"),
        )
    elif family == "chemcpa":
        from celldrifting.baselines.chemcpa_runner import (
            ChemCPAOfficialPredictor,
            load_chemcpa_checkpoint,
            mask_chemcpa_na_tasks,
        )

        dmso_pools = pd.read_parquet(gen / "cohort/dmso_pools.parquet")
        dmso_store = open_eval_dmso_store(ROOT, "test_locked", dmso_pools)
        wrapper, line_names, meta = load_chemcpa_checkpoint(ckpt, device=device, root=ROOT)
        line_to_idx = {l: i for i, l in enumerate(line_names)}
        pred = ChemCPAOfficialPredictor(
            wrapper,
            manifest,
            dmso_store,
            drug_to_idx,
            line_to_idx,
            torch.device(device),
            poisson_sensitivity=False,
            cond_batch=16,
        )
        post_fn = mask_chemcpa_na_tasks
        extra_meta = dict(
            model="chemCPA",
            split=spec["ref_name"],
            readout="native_gaussian",
            n_trainable_params=meta.get("n_trainable_params"),
            gpu_hours=meta.get("gpu_hours"),
            cells_drawn=meta.get("cells_drawn"),
        )
    elif family == "perturbnet":
        from celldrifting.baselines.perturbnet_runner import (
            PerturbNetOfficialPredictor,
            load_perturbnet_checkpoint,
            mask_perturbnet_na_tasks,
        )

        dmso_libs, _ = load_allowed_dmso_libraries(ROOT, allowed=spec["allowed_roles"])
        wrapper, train_lines, meta = load_perturbnet_checkpoint(ckpt, device=device, root=ROOT)
        line_to_idx = {l: i for i, l in enumerate(train_lines)}
        pred = PerturbNetOfficialPredictor(
            wrapper,
            manifest,
            dmso_libs,
            drug_to_idx,
            line_to_idx,
            torch.device(device),
            poisson_sensitivity=False,
            cond_batch=16,
        )
        post_fn = mask_perturbnet_na_tasks
        extra_meta = dict(
            model="PerturbNet-Morgan",
            split=spec["ref_name"],
            preset=meta.get("preset"),
            readout="native_scvi_nb_zinb_matched_dmso_lib",
            n_params=meta.get("n_trainable_params"),
            gpu_hours=meta.get("gpu_hours"),
            cells_drawn=meta.get("cells_drawn"),
        )
    elif family == "state_st_6k":
        from celldrifting.baselines.state_st_runner import (
            StateSTOfficialPredictor,
            load_state_st_checkpoint,
        )

        dmso_pools = pd.read_parquet(gen / "cohort/dmso_pools.parquet")
        dmso_store = open_eval_dmso_store(ROOT, "test_locked", dmso_pools)
        wrapper, meta = load_state_st_checkpoint(ckpt, device=device, root=ROOT)
        pred = StateSTOfficialPredictor(
            wrapper,
            manifest,
            dmso_store,
            drug_to_idx,
            torch.device(device),
            poisson_sensitivity=False,
            cond_batch=4,
            use_bf16=False,
            max_log1p=None,
        )
        post_fn = lambda r: r
        extra_meta = dict(
            model="STATE-ST",
            split=spec["ref_name"],
            preset=meta.get("preset"),
            readout="native_log1p_relu_to_cp10k_fp32",
            n_params=meta.get("n_trainable_params"),
            gpu_hours=meta.get("gpu_hours"),
            cells_drawn=meta.get("cells_drawn"),
        )
    else:
        raise ValueError(f"Unknown family: {family}")

    return pred, post_fn, extra_meta


def fingerprint_predictor(manifest):
    from celldrifting.baselines.fingerprint_nn_runner import (
        FINGERPRINT_NN_PRESETS,
        FingerprintNNPredictor,
        _load_shared_inputs,
    )

    inp = _load_shared_inputs(ROOT, split="test_locked")
    predictor = FingerprintNNPredictor(
        fcfp4=inp["fcfp4"],
        drug_to_idx=inp["drug_to_idx"],
        drug_labels=inp["drug_labels"],
        conditions_df=inp["conditions"],
        train_cond_ids=inp["train_cond_ids"],
        train_pert_means=inp["train_pert_means"],
        dmso_means=inp["dmso_means"],
        dmso_store=inp["dmso_store"],
        allowed_cond_ids=None,
        **FINGERPRINT_NN_PRESETS["B_1nn_log1p"],
    )
    index = pd.Index(manifest.cond_id)
    return lambda seed, ids: predictor.predict_manifest(manifest.iloc[index.get_indexer(ids)], seed)
