"""Frozen Tahoe/CellFlow adapter. Import this module before JAX or torch."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
from .paths import GEN

UPSTREAM = "03bff12e71326742ad53a0909a4a8fee36958794"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import io
import json
import logging
import zipfile
from functools import partial

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from ott.solvers import utils as ot_utils
from cellflow._compat import ConstantNoiseFlow
from cellflow.networks import ConditionalVelocityField
from cellflow.solvers import OTFlowMatching
from cellflow.solvers.utils import ema_update
from cellflow.utils import match_linear
from celldrifting import atomic_path
from celldrifting.baselines.data_stream import log1p_samples_to_cp10k

CONFIGS = json.loads((HERE / "configs.json").read_text())
SEED = 42
N_GENES = 14000
SET_LEN = 128
SETS = 4
SOLVERS = ("heun8", "heun20", "tsit5")
STAGE_A_SOLVER = "heun8"
logger = logging.getLogger(__name__)


def structures():
    with np.load(GEN / "drug_features/rdkit_features.npz") as z:
        return {str(s): i for i, s in enumerate(z["drug_labels"])}, z["ecfp4_bin_raw"]


def features(fingerprints, idx, dose):
    fp = fingerprints[np.asarray(idx).reshape(-1)]
    log_nm = np.log10(1 + np.asarray(dose, dtype=np.float32).reshape(-1, 1) * 1000)
    return np.concatenate([fp, log_nm], axis=-1)[:, None, :].astype(np.float32)


def make_optimizer(cfg, total_steps):
    lr = cfg["lr"]
    schedule = cfg.get("schedule", "constant")
    weight_decay = cfg.get("weight_decay", 0.0)
    grad_clip = cfg.get("grad_clip")
    if schedule == "constant" and not weight_decay and grad_clip is None:
        return optax.adam(lr)
    if schedule == "cosine":
        lr = optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=lr,
            warmup_steps=min(500, total_steps // 10),
            decay_steps=total_steps,
            end_value=lr * 0.05,
        )
    elif schedule != "constant":
        raise ValueError(f"Unknown LR schedule {schedule}")
    optimizer = optax.adamw(learning_rate=lr, weight_decay=weight_decay)
    return (
        optax.chain(optax.clip_by_global_norm(grad_clip), optimizer)
        if grad_clip is not None
        else optimizer
    )


def make_solver(cfg, total_steps=12000, seed=SEED):
    dimension = cfg["pca_dim"] or N_GENES
    vf = ConditionalVelocityField(
        output_dim=dimension,
        max_combination_length=1,
        pooling="mean",
        condition_mode="deterministic",
        regularization=0.0,
        condition_embedding_dim=cfg["condition_embedding_dim"],
        layers_before_pool=({"dims": tuple(cfg["condition_dims"])},),
        time_freqs=32,
        time_encoder_dims=(64, 64),
        hidden_dims=tuple(cfg["hidden_dims"]),
        decoder_dims=tuple(cfg["decoder_dims"]),
        conditioning="concatenation",
    )
    return OTFlowMatching(
        vf,
        ConstantNoiseFlow(0.0),
        match_fn=partial(match_linear, epsilon=0.1, scale_cost="mean"),
        ema=cfg.get("ema", 1.0),
        rng=jax.random.PRNGKey(seed),
        optimizer=make_optimizer(cfg, total_steps),
        conditions={"drug_dose": jnp.ones((1, 1, 2049))},
    )


def update_inference_state(solver, step, warmup_steps=200):
    if step <= warmup_steps or solver.ema == 1.0:
        solver.vf_state_inference = solver.vf_state
    else:
        averaged = ema_update(solver.vf_state_inference.params, solver.vf_state.params, solver.ema)
        solver.vf_state_inference = solver.vf_state_inference.replace(params=averaged)


@jax.jit
def project(x, mean, components):
    return (x - mean) @ components.T


@jax.jit
def reconstruct(y, mean, components):
    return y @ components + mean


def train_update(solver):
    # Vectorize independent OT plans. One Adam update averages all cells from the sets.
    def pair(key, src, tgt):
        coupling = solver.match_fn(src, tgt)
        i, j = ot_utils.sample_joint(key, coupling)
        return src[i], tgt[j]

    @jax.jit
    def update(state, key, src, tgt, conditions, basis):
        if basis is not None:
            src, tgt = project(src, *basis), project(tgt, *basis)
        k_match, k_time, k_flow, k_noise = jax.random.split(key, 4)
        x, y = jax.vmap(pair)(jax.random.split(k_match, src.shape[0]), src, tgt)
        n = x.shape[0] * x.shape[1]
        cond = {"drug_dose": jnp.repeat(conditions, x.shape[1], axis=0)}
        return solver.vf_step_fn(
            k_flow,
            state,
            solver.time_sampler(k_time, n),
            x.reshape(n, solver.vf.output_dim),
            y.reshape(n, solver.vf.output_dim),
            cond,
            jax.random.normal(k_noise, (n, solver.vf.condition_embedding_dim)),
        )

    return update


def save(path, solver, meta, basis=None):
    with atomic_path(path) as tmp, zipfile.ZipFile(tmp, "w") as archive:
        archive.writestr("meta.json", json.dumps(dict(meta, upstream=UPSTREAM)))
        archive.writestr("state.msgpack", serialization.to_bytes(solver.vf_state))
        archive.writestr(
            "inference_state.msgpack", serialization.to_bytes(solver.vf_state_inference)
        )
        if basis is not None:
            buffer = io.BytesIO()
            np.savez(buffer, mean=np.asarray(basis[0]), components=np.asarray(basis[1]))
            archive.writestr("pca_basis.npz", buffer.getvalue())


def restore(path):
    with zipfile.ZipFile(path) as archive:
        meta = json.loads(archive.read("meta.json"))
        if meta["upstream"] != UPSTREAM or meta["config"] != CONFIGS[meta["preset"]]:
            raise ValueError("Checkpoint differs from the frozen upstream or config")
        cfg = meta["config"]
        basis = None
        if cfg["pca_dim"]:
            with np.load(io.BytesIO(archive.read("pca_basis.npz"))) as stored:
                basis = stored["mean"], stored["components"]
            if basis[0].shape != (N_GENES,) or basis[1].shape != (cfg["pca_dim"], N_GENES):
                raise ValueError("Checkpoint PCA dimensions differ from the config")
        if "total_steps" not in meta and cfg.get("schedule", "constant") != "constant":
            raise ValueError("Scheduled checkpoint is missing its training horizon")
        solver = make_solver(
            cfg, total_steps=meta.get("total_steps", 12000), seed=meta.get("seed", SEED)
        )
        solver.vf_state = serialization.from_bytes(solver.vf_state, archive.read("state.msgpack"))
        if "inference_state.msgpack" in archive.namelist():
            solver.vf_state_inference = serialization.from_bytes(
                solver.vf_state_inference, archive.read("inference_state.msgpack")
            )
        else:
            solver.vf_state_inference = solver.vf_state
    return solver, meta, basis


class Predictor:
    def __init__(self, solver, manifest, dmso, chemistry, basis=None, ode_solver=STAGE_A_SOLVER):
        self.solver = solver
        self.manifest = manifest.set_index("cond_id", drop=False, verify_integrity=True)
        self.dmso = dmso
        self.labels, self.fp = chemistry
        self.basis = jax.device_put(basis)
        if ode_solver not in SOLVERS:
            raise ValueError(f"Unknown ODE solver {ode_solver}")
        self.ode_kwargs = {}
        self.fallback_rows = 0
        if ode_solver != "tsit5":
            steps = int(ode_solver.removeprefix("heun"))
            self.ode_kwargs = dict(
                solver=diffrax.Heun(),
                dt0=1.0 / steps,
                stepsize_controller=diffrax.ConstantStepSize(),
                max_steps=steps + 1,
            )

    def __call__(self, seed, cond_ids):
        rows = self.manifest.loc[cond_ids]
        out = np.empty((len(rows), 256, N_GENES), np.float32)
        for i, row in enumerate(rows.itertuples(index=False)):
            rng = np.random.default_rng([int(seed), int(row.cond_id), 11])
            x = self.dmso.sample_pool_dense(row.dmso_pool_id, 256, rng)
            c = features(self.fp, self.labels[row.drug], row.dose)
            if self.basis is not None:
                x = project(x, *self.basis)
            y = self.solver.predict(x, {"drug_dose": c}, **self.ode_kwargs)
            if self.basis is not None:
                y = np.asarray(reconstruct(y, *self.basis))
            cp = log1p_samples_to_cp10k(y)
            sums = cp.sum(axis=1, dtype=np.float64, keepdims=True)
            # The shared converter already replaces zero libraries; capture those rows too.
            converted_zero = np.max(y, axis=1) <= 0.0
            fallback = converted_zero | (sums[:, 0] <= 1e-12)
            out[i] = cp * (10000.0 / np.maximum(sums, 1e-12))
            if fallback.any():
                out[i, fallback] = 10000.0 / N_GENES
                count = int(fallback.sum())
                self.fallback_rows += count
                logger.warning(
                    "Uniform CP10K fallback: cond_id=%s seed=%s cells=%s", row.cond_id, seed, count
                )
        return out
