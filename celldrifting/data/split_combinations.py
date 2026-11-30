"""Freeze disjoint combination panels inside the Tahoe train-row/train-column area."""
from pathlib import Path
import numpy as np
import pandas as pd

from .. import DEFAULT_ROOT
ROOT = DEFAULT_ROOT / "Runs"
SRC = ROOT / "Tahoe_full_drug_identity_20261121"
OUT = ROOT / "Tahoe_full_axis_split_20261121"
rng = np.random.default_rng(20261121)
d = pd.read_csv(SRC / "dose_triplets.csv").merge(
    pd.read_csv(SRC / "drug_label_to_parent.csv")[["drug_label","parent_group"]],
    left_on="drug", right_on="drug_label", validate="many_to_one")
for key, name, file in [("line","ls","cell_line_splits.csv"),("parent_group","ds","drug_parent_splits.csv")]:
    axis = pd.read_csv(OUT / file).set_index(key)
    d[name] = d[key].map(axis.split)
roles = {("train","train"):"train"}
for split in ("validation","test"):
    for axes,task in [( (split,"train"),"new_drug"),(("train",split),"new_line"),((split,split),"double_new")]:
        roles[axes] = split+"_"+task
d["role"] = [roles.get((a,b),"supplement_"+a+"_drug_"+b+"_line") for a,b in zip(d.ds,d.ls)]
pool = d[d.role=="train"].groupby("line").parent_group.apply(set)
# Each held-out parent is tested on three lines and remains represented in training.
lines = rng.permutation(sorted(pool.index)).reshape(-1,3)
blocks = sorted(lines,key=lambda b:len(set.intersection(*(pool[x] for x in b))))
used = set()
for block in blocks:
    candidates = set.intersection(*(pool[x] for x in block)) - used
    candidates = sorted(p for p in candidates if any(p in pool[x] for x in pool.index if x not in block))
    chosen = rng.choice(candidates,20,replace=False)
    used.update(chosen)
    for role,parents in [("validation_combo",chosen[:10]),("test_combo",chosen[10:])]:
        d.loc[d.line.isin(block)&d.parent_group.isin(parents),"role"] = role
d["cells"] = d[["0.05","0.5","5.0"]].sum(axis=1).astype(int)
assert len(d)==16998 and d.cells.sum()==92338638
for s in ("validation_combo","test_combo"):
    sub=d[d.role==s]
    assert sub.groupby("parent_group").line.nunique().eq(3).all() and sub.groupby("line").parent_group.nunique().eq(10).all()
    assert set(sub.parent_group)<=set(d[d.role=="train"].parent_group)
d.drop(columns="drug_label").to_csv(OUT/"condition_roles.csv",index=False)
summary=d.groupby("role").agg(label_line_pairs=("drug","size"),cells=("cells","sum"))
summary.to_csv(OUT/"final_role_counts.csv")
print(summary)
