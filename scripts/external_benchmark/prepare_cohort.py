"""Freeze the 24-hour OP3 or MIX-Seq cohort directly from the public cell metadata."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize


def op3(obs):
    frame = pd.DataFrame(index=np.arange(len(obs)))
    frame["line"] = obs.cell_type.astype(str).to_numpy()
    frame["plate"] = obs[["donor_id", "plate_name", "row"]].astype(str).agg("|".join, axis=1).to_numpy()
    frame["drug"] = obs.sm_name.astype(str).replace("Dimethyl Sulfoxide", "DMSO").to_numpy()
    frame["dose"] = obs.dose_uM.to_numpy()
    structs = obs[["sm_name", "SMILES"]].drop_duplicates().set_index("sm_name").SMILES
    return frame.loc[obs.timepoint_hr.to_numpy() == 24], structs


def mixseq(obs, sample_sheet):
    drug = obs.perturbation.astype(str).str.split(",").str[0]
    time = obs.time.astype(str)
    barcode = pd.Series(obs.index.str[:16], index=obs.index)
    block = ((drug != drug.shift()) | (time != time.shift()) | (barcode < barcode.shift())).cumsum()
    size = block.map(block.value_counts())
    sheet = pd.read_csv(sample_sheet).iloc[:, :6].copy()
    sheet.columns = ["exp", "name", "time", "lines", "barcodes", "singlets"]
    sheet = sheet.set_index("barcodes", verify_integrity=True)
    exp = size.map(sheet.exp)
    name = size.map(sheet.name).astype(object)
    hashed = time.str.contains(",") & drug.eq("Trametinib")
    exp.loc[hashed] = 5
    name.loc[hashed] = "Trametinib/DMSO"
    channels = exp.isna()
    assert pd.to_numeric(obs.channel[channels], errors="coerce").notna().all()
    exp.loc[channels] = 10
    name.loc[channels] = drug[channels].replace("control", "DMSO")
    actual = pd.DataFrame({"exp": exp, "name": name}).value_counts().sort_index()
    expected = sheet.reset_index().groupby(["exp", "name"]).barcodes.sum()
    assert actual.to_dict() == expected.to_dict(), actual.subtract(expected).dropna().loc[lambda x:x!=0]
    label = obs.hash_assignment.astype(str).str.extract(r"^(Tram|DMSO|Untreated)_(\d+)hr$")
    name.loc[hashed] = label.loc[hashed, 0].replace("Tram", "Trametinib")
    hours = pd.to_numeric(time, errors="coerce").where(~hashed, pd.to_numeric(label[1]))
    keep = obs.cell_quality.eq("normal") & hours.eq(24) & name.notna() & name.ne("Untreated")
    frame = pd.DataFrame({"line": obs.cell_line.astype(str), "plate": exp.astype(int).astype(str),
                          "organ": obs.singlet_ID.astype(str).str.split("_", n=1).str[1],
                          "drug": name, "dose": pd.to_numeric(obs.dose_value)}, index=obs.index)
    frame.loc[name.eq("DMSO"), "dose"] = 0
    frame.loc[name.eq("BRD3379"), "dose"] = 10
    # Supplementary Data 3 lists the MCL1 inhibitor as AZD5991 at 2 uM.
    # Keep the released sample label to join its ChEMBL structure.
    frame.loc[name.eq("AZD5591"), "dose"] = 2
    return frame.reset_index(drop=True).loc[keep.to_numpy()]


def assign_split(conditions, axis):
    rng = np.random.default_rng(20261121)
    groups = conditions.groupby(axis).agg(cells=("n_cells", "sum"), drugs=("drug", "nunique"))
    groups["split"] = "train"
    size = round(len(groups) / 8)
    if axis == "parent_group":
        groups["stratum"] = pd.qcut(groups.cells.rank(method="first"), 8, labels=False)
    else:
        groups["stratum"] = conditions.groupby(axis).organ.first()
    for split in ["validation", "test"]:
        chosen = []
        for _ in range(size):
            pool = groups[groups.split.eq("train")]
            used = groups.loc[chosen, "stratum"].value_counts()
            names = list(pool.stratum.unique())
            rng.shuffle(names)
            names = [n for n in names if axis != "line" or (pool.stratum == n).sum() >= 2]
            name = min(names, key=lambda n: (used.get(n, 0), -(pool.stratum == n).sum()))
            idx = rng.choice(pool.index[pool.stratum == name])
            groups.loc[idx, "split"] = split
            chosen.append(idx)
    return groups


def prepare(kind, frame, structures, out):
    control = frame.drug.eq("DMSO")
    keys = ["line", "plate"]
    cond = frame[~control].groupby(keys + ["drug", "dose"]).size().rename("n_cells").reset_index()
    ctrl = frame[control].groupby(keys).size().rename("dmso_n").reset_index()
    cond = cond.merge(ctrl, on=keys).query("n_cells >= 20 and dmso_n >= 20").copy()
    if kind == "op3":
        parents = {}
        for drug in cond.drug.unique():
            mol = Chem.MolFromSmiles(structures[drug])
            parents[drug] = Chem.MolToInchiKey(rdMolStandardize.ChargeParent(mol))
        cond["parent_group"] = cond.drug.map(parents)
        structures.rename("smiles").to_csv(out / "structures.csv")
        axis = "parent_group"
    else:
        cond["parent_group"] = cond.drug
        cond["organ"] = cond.line.map(frame.groupby("line").organ.first())
        if structures is not None:
            structures.to_csv(out / "structures.csv", index=False)
        axis = "line"
    groups = assign_split(cond, axis)
    if kind=="op3":
        # new_drug evaluates a novel parent at doses represented during training.
        unique=cond[["dose",axis]].drop_duplicates()
        sole=set(unique.loc[~unique.dose.duplicated(keep=False),axis])
        for parent in sorted(sole):
            role=groups.loc[parent,"split"]
            if role!="train":
                peers=groups[(groups.split=="train")&(groups.stratum==groups.loc[parent,"stratum"])].drop(index=list(sole),errors="ignore")
                replacement=(peers.cells-groups.loc[parent,"cells"]).abs().idxmin()
                groups.loc[parent,"split"]="train"
                groups.loc[replacement,"split"]=role
    cond["split"] = cond[axis].map(groups.split)
    cond["cond_id"] = np.arange(len(cond))
    groups.to_csv(out / "split.csv")
    cond.to_csv(out / "conditions.csv", index=False)
    if kind == "op3":
        valid_drugs = set(structures.index.astype(str))
    elif structures is not None:
        valid_drugs = set(structures["drug"].astype(str))
    else:
        valid_drugs = set(cond.drug.astype(str))
    used_cond = cond[cond.drug.astype(str).isin(valid_drugs)].copy()
    used_cond.to_csv(out / "used_conditions.csv", index=False)
    rows = frame.rename_axis("raw_row").reset_index()
    treated = rows.merge(cond[keys + ["drug", "dose", "cond_id", "split"]], on=keys + ["drug","dose"])
    vehicle = rows[rows.drug.eq("DMSO")].merge(cond[keys].drop_duplicates(), on=keys)
    vehicle["cond_id"] = -1
    vehicle["split"] = vehicle.line.map(groups.split) if axis == "line" else "train"
    vehicle["pool_use"] = "input_and_reference"
    pd.concat([treated, vehicle], ignore_index=True).sort_values("raw_row").to_parquet(out/"rows.parquet",index=False)
    dropped = sorted(set(cond.drug.astype(str)) - valid_drugs)
    if dropped:
        print("Excluded drugs without molecular structures from used_conditions.csv:", dropped, flush=True)
    print(groups.split.value_counts().to_dict(), used_cond.groupby("split").n_cells.agg(["size","sum"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["op3", "mixseq"])
    p.add_argument("h5ad", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--sample-sheet", type=Path,
                   default=Path(__file__).resolve().with_name("mixseq_sample_sheet.csv"))
    p.add_argument("--structures-csv", type=Path,
                   default=Path(__file__).resolve().with_name("mixseq_structures.csv"))
    a = p.parse_args()
    import anndata as ad
    obs = ad.read_h5ad(a.h5ad, backed="r").obs
    if a.kind == "op3":
        frame, structures = op3(obs)
    else:
        frame = mixseq(obs, a.sample_sheet)
        structures = pd.read_csv(a.structures_csv) if a.structures_csv and a.structures_csv.is_file() else None
    a.out.mkdir(parents=True, exist_ok=True)
    prepare(a.kind, frame, structures, a.out)
