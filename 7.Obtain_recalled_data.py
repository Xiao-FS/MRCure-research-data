import os
import sys

from typing import Tuple

import numpy as np
import pandas as pd

REQUIRED_PREDICT_COLUMNS = {"read_id", "predict", "Sequence_flag", "clone_id"}

RAW_MIN_QUERY_POS_F = 24

RECALLED_PERCENTAGE_FILE = "recalled_reads_isotypes_percentage.csv"
ALL_RECALLED_FILE = "all_recalled_id.csv"
ALL_DISCARDED_FILE = "all_discarded_id.csv"
TOP_RECALLED_FILE = "top{num}_recalled_id.csv"
TOP_DISCARDED_FILE = "top{num}_discarded_id.csv"
PRIMER_INCLUDED_FILE = "{samplename}_all_recalled_ID_including_primerserror.csv"

def read_predict(outdir: str, samplename: str, isotype: str) -> pd.DataFrame:
    path = os.path.join(outdir, samplename, isotype, f"{samplename}_discarded_predict.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path, sep="\t")
    missing = REQUIRED_PREDICT_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"predict文件缺列: {missing}")
    return df

def flag_per_read(df: pd.DataFrame) -> pd.Series:
    n_bad = int((df.groupby("read_id")["Sequence_flag"].nunique() > 1).sum())
    if n_bad:
        print(f"[警告] {n_bad}个read_id存在多个Sequence_flag, 已取众数", flush=True)
    return df.groupby("read_id")["Sequence_flag"].agg(lambda s: s.mode().iloc[0]).rename("Sequence_flag")

def get_recalled(outdir: str, samplename: str, isotype: str, num: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = read_predict(outdir, samplename, isotype)
    df["read_id_count"] = 1
    id_sta = df.groupby("read_id").agg(predict=("predict", "sum"),
                                       read_id_count=("read_id_count", "sum")).reset_index()
    id_sta["error_rate"] = id_sta["predict"] / id_sta["read_id_count"]
    id_sta = id_sta.merge(flag_per_read(df), on="read_id", how="left")
    id_sta = id_sta.merge(df.groupby("read_id")["clone_id"].first().rename("clone_id"),
                          on="read_id", how="left")

    discarded_id = id_sta[id_sta["predict"] > 0].copy()
    recalled_id = id_sta[id_sta["predict"] == 0].copy()

    name = f"{samplename}_{isotype}"
    all_flag = id_sta.groupby("Sequence_flag").size().reset_index(name=f"{name}_ori")
    rec_flag = recalled_id.groupby("Sequence_flag").size().reset_index(name=name)
    fi = rec_flag.merge(all_flag, on="Sequence_flag", how="right").fillna({name: 0})
    ori = fi[f"{name}_ori"]
    fi[f"{name}_Percentage"] = np.where(ori > 0, fi[name] / ori, 0.0).round(4)
    outdir_iso = os.path.join(outdir, samplename, isotype)
    fi.to_csv(os.path.join(outdir_iso, RECALLED_PERCENTAGE_FILE), sep="\t", index=False)

    recalled_id = recalled_id.sort_values(["read_id_count", "clone_id"],
                                          ascending=False).reset_index(drop=True)
    discarded_id = discarded_id.sort_values(["error_rate", "read_id_count", "predict"],
                                            ascending=False).reset_index(drop=True)
    top_recalled = recalled_id[(recalled_id["clone_id"] < num) & (recalled_id["clone_id"] >= 0)]
    top_discarded = discarded_id[(discarded_id["clone_id"] < num) & (discarded_id["clone_id"] >= 0)]

    recalled_id.to_csv(os.path.join(outdir_iso, ALL_RECALLED_FILE), sep="\t", index=False)
    top_recalled.to_csv(os.path.join(outdir_iso, TOP_RECALLED_FILE.format(num=num)), sep="\t", index=False)
    discarded_id.to_csv(os.path.join(outdir_iso, ALL_DISCARDED_FILE), sep="\t", index=False)
    top_discarded.to_csv(os.path.join(outdir_iso, TOP_DISCARDED_FILE.format(num=num)), sep="\t", index=False)
    return discarded_id, recalled_id

def merge_primer_filtered(datadir: str, outdir: str, samplename: str, isotype: str,
                          file_name: str, recalled_id: pd.DataFrame) -> None:
    raw_path = os.path.join(datadir, samplename, f"Raw_{isotype}", file_name)
    if not os.path.exists(raw_path):
        raise FileNotFoundError(raw_path)
    alldata_ori = pd.read_csv(raw_path, sep="\t")
    if "query_pos_f" not in alldata_ori.columns:
        raise ValueError("Raw文件缺列 query_pos_f")
    alldata = alldata_ori.loc[alldata_ori["query_pos_f"] > RAW_MIN_QUERY_POS_F]
    primer_error_ids = set(alldata_ori["read_id"]) - set(alldata["read_id"])
    total_ids = sorted(set(recalled_id["read_id"]) | primer_error_ids)
    pd.DataFrame({"read_id": total_ids}).to_csv(
        os.path.join(outdir, samplename, isotype,
                     PRIMER_INCLUDED_FILE.format(samplename=samplename)),
        sep="\t", index=False)

def main(datadir: str, samplename: str, outdir: str, isotype: str, file_name: str,
         num: int, skip_primer: bool = False) -> None:
    os.makedirs(os.path.join(outdir, samplename, isotype), exist_ok=True)
    discarded_id, recalled_id = get_recalled(outdir, samplename, isotype, num)
    if not skip_primer:
        merge_primer_filtered(datadir, outdir, samplename, isotype, file_name, recalled_id)

if __name__ == "__main__":
    try:
        samplename = sys.argv[1]
        datadir = sys.argv[2]
        outdir = sys.argv[3]
        isotype = sys.argv[4]

        file_name = "ReAddClone.Discard2.model.txt"
        num = 5
        skip_primer = len(sys.argv) > 5 and sys.argv[5] == "skip"
        main(datadir, samplename, outdir, isotype, file_name, num, skip_primer)
    except IndexError:
        raise ValueError("Missing command-line arguments: samplename, datadir, outdir, isotype")
