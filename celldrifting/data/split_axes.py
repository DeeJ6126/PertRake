"""Assign Tahoe drug rows and cell-line columns before holding out combinations."""
from pathlib import Path
import numpy as np
import pandas as pd

from .. import DEFAULT_ROOT
root = DEFAULT_ROOT
source = root / "Runs/Tahoe_full_drug_identity_20261121"
out = root / "Runs/Tahoe_full_axis_split_20261121"
out.mkdir(exist_ok=True)
rng = np.random.default_rng(20261121)
labels = pd.read_csv(source / "drug_label_to_parent.csv")
parents = pd.read_csv(source / "parent_groups.csv").set_index("parent_group").sort_index()
old = pd.read_csv(root / "ProcessedData/tahoe_six_lines_hvg_deg_20261025/splits/drug_parents.csv").set_index("drug_parent_id").drug_role
parents["split"] = old.reindex(parents.index)
prior_labels=pd.read_csv(root/"ProcessedData/tahoe_six_lines_hvg_deg_20261025/splits/drug_labels.csv")
matched=labels.merge(prior_labels[["drug","drug_role"]],left_on="drug_label",right_on="drug")
assert matched.groupby("parent_group").drug_role.nunique().max()==1
for group,role in matched.groupby("parent_group").drug_role.first().items():
    parents.loc[group,"split"]=role
print("old assignments", parents.split.value_counts().to_dict())
# Balance the distribution of total observed cells per parent across the two holdouts.
free = parents[parents.split.isna()].copy()
free["bin"] = pd.qcut(free.cells.rank(method="first"), 8, labels=False)
for role in ("validation", "test"):
    needed = 44 - (parents.split == role).sum()
    pool = free.loc[parents.loc[free.index,"split"].isna()]
    buckets = [list(rng.permutation(g.index)) for _, g in pool.groupby("bin")]
    for i in range(needed):
        parents.loc[buckets[i % len(buckets)].pop(), "split"] = role
parents["split"] = parents.split.fillna("train")
triplets = pd.read_csv(source / "dose_triplets.csv").merge(labels[["drug_label","parent_group"]], left_on="drug",right_on="drug_label",validate="many_to_one")
lines = triplets.groupby("line").agg(labels=("drug","nunique"),parents=("parent_group","nunique"))
meta = pd.read_parquet(root / "RawData/Tahoe/metadata/cell_line_metadata.parquet")
lines["organ"] = meta.drop_duplicates("cell_name").set_index("cell_name").Organ.reindex(lines.index)
assert lines.organ.notna().all()
lines["split"] = "train"
prior = {"A549","HT-29","SW480","C32","A-172","BT-474"}
eligible = lines[(lines.labels >= 300) & ~lines.index.isin(prior)]
# Six distinct organs per held-out set; keep a training representative of each organ.
for role in ("validation","test"):
    remaining = lines[lines.split=="train"].groupby("organ").size()-1
    capacity = eligible.groupby("organ").size().clip(upper=remaining)
    organs = capacity[capacity>0].sample(frac=1,random_state=rng).sort_values(ascending=False,kind="stable").index[:6]
    assert len(organs)==6
    chosen = [rng.choice(eligible.index[eligible.organ==org]) for org in organs]
    lines.loc[chosen,"split"] = role
    eligible = eligible.drop(chosen)
parents.to_csv(out/"drug_parent_splits.csv");lines.to_csv(out/"cell_line_splits.csv")
d=triplets.assign(drug_split=triplets.parent_group.map(parents.split),line_split=triplets.line.map(lines.split))
d["cells"]=d[["0.05","0.5","5.0"]].sum(axis=1).astype(int)
s=d.groupby(["drug_split","line_split"]).agg(cells=("cells","sum"),label_line_pairs=("cells","size"))
s.to_csv(out/"axis_intersections.csv")
print(lines[lines.split!="train"].to_string());print(s.to_string())
