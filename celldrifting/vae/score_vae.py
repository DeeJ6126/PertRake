"""Score full DMSO splits using the checkpoint selected by validation NLL."""
import argparse
import gc
import json

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from .train_vae import DATA, RUN, WIDTH_RUN, WIDTH_ARMS, DEPTH_ARMS, FOLLOW_ARMS, Dataset, build_model, jsonfile, nb_nll


@torch.inference_mode()
def score_split(model, role, directory=DATA):
    data = Dataset(role,directory)
    records = pd.read_csv(directory / "shards.csv").query("role == @role").sort_values("shard")
    ids = np.concatenate([
        pd.read_parquet(directory / role / f"{shard:03}.parquet", columns=["stratum"]).stratum.to_numpy()
        for shard in records.shard
    ])
    keys, codes = np.unique(ids, return_inverse=True)
    strata = pd.read_csv(directory / "strata.csv").set_index("stratum").loc[keys].copy()
    groups = torch.from_numpy(codes).cuda()
    counts = np.bincount(codes)
    n = len(keys)
    group_delta = torch.zeros((n, model.genes), dtype=torch.float64, device="cuda")
    log_error = torch.zeros(n, dtype=torch.float64, device="cuda")
    nll = torch.zeros_like(log_error)
    rng = torch.Generator(device="cuda").manual_seed(71942)
    for start in range(0, data.size, 512):
        rows = torch.arange(start, min(start + 512, data.size), device="cuda")
        group = groups[rows]
        x, lib = data.batch(rows)
        obs = x * (10000 / lib)
        with torch.autocast("cuda", torch.bfloat16):
            mu, lv = model.encode(x)
            p = model.decode(mu)[0]
        pred = 10000 * p.float()
        weights = torch.nn.functional.one_hot(group, n).T.float()
        group_delta += (weights @ (pred - obs)).double()
        log_error.index_add_(0, group, (pred.log1p() - obs.log1p()).square().mean(1).double())
        loss = torch.zeros_like(x[:, 0])
        for _ in range(8):
            z = mu + (lv * .5).exp() * torch.randn(mu.shape, device="cuda", generator=rng)
            with torch.autocast("cuda", torch.bfloat16):
                p, theta, _, _ = model.decode(z)
            loss += nb_nll(x, lib * p, theta).mean(1) / 8
        nll.index_add_(0, group, loss.double())

    strata["cells"] = counts
    strata["nll_sum"] = nll.cpu().numpy()
    strata["cell_rmse"] = np.sqrt(log_error.cpu().numpy() / counts)
    strata["population_rmse"] = np.sqrt(np.mean((group_delta.cpu().numpy() / counts[:, None]) ** 2, axis=1))
    by_line = strata.groupby("line")[["population_rmse", "cell_rmse"]].mean()
    totals = strata.groupby("line")[["nll_sum", "cells"]].sum()
    by_line["nll"] = totals.nll_sum / totals.cells
    return dict(cells=data.size, strata=n, lines=len(by_line), **by_line.mean().to_dict(),
                by_line=by_line.to_dict(orient="index"))


def main(arm,test=False):
    folder = (RUN if arm == "B" else WIDTH_RUN) / arm
    ck = torch.load(folder / "best.pt", weights_only=False, map_location="cpu")
    config = ck["config"]
    model = build_model(config).cuda().eval()
    model.load_state_dict(ck["model"])
    result = dict(arm=arm, epoch=ck["epoch"], parameters=sum(p.numel() for p in model.parameters()))
    for role in (("test",) if test else ("train","validation")):
        result[role] = score_split(model, role, DATA.parent/'tahoe_full_vae_test' if test else DATA)
        print(arm, role, {k: v for k, v in result[role].items() if k != "by_line"}, flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    suffix='test' if test else 'scores'
    jsonfile(WIDTH_RUN / f"{arm}.{suffix}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["B", *WIDTH_ARMS, *DEPTH_ARMS, *FOLLOW_ARMS])
    parser.add_argument('--test',action='store_true')
    args=parser.parse_args()
    main(args.arm,args.test)
