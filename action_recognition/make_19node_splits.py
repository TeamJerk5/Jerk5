"""
make_19node_splits.py — 17노드 splits CSV를 19노드 path로 swap해 새 폴더로 저장.

input:  data_v8_day5_v5/splits/cv5/{lift}_fold{k}_{split}.csv
        - npy_path 컬럼: 'C:\\...\\day5_v5\\skeleton_stgcn_*.npy' (17노드)
output: data_v8_day5_v5_19node/splits/cv5/{lift}_fold{k}_{split}.csv
        - npy_path 컬럼: 'C:\\...\\day5_v5\\skeleton_19node\\skeleton_stgcn_*.npy' (19노드)

merge_19node.py 실행 후에 돌려야 npy_path가 실제 존재함 (--verify 옵션).
"""
import argparse
import glob
import os
import sys

import pandas as pd

SRC = r"C:\Users\<user>\HSB\Jerk5\data_v8_day5_v5\splits\cv5"
DST = r"C:\Users\<user>\HSB\Jerk5\data_v8_day5_v5_19node\splits\cv5"
NODE19_DIR = r"C:\Users\<user>\HSB\Jerk5\day5_v5\skeleton_19node"


def find_19node_path(clip_name):
    """clip_name (KNSF_dayN_NUM) 기준으로 19node npy path 찾기. ID 무시 (shift fix로 ID 매핑 깨진 케이스 보정)."""
    pattern = os.path.join(NODE19_DIR, f"skeleton_stgcn_*_{clip_name}.npy")
    matches = glob.glob(pattern)
    return matches[0] if matches else ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true",
                   help="새 npy_path가 실제로 존재하는지 검증 (merge_19node.py 완료 후만)")
    args = p.parse_args()

    os.makedirs(DST, exist_ok=True)
    csvs = sorted(glob.glob(os.path.join(SRC, "*.csv")))
    print(f"[init] found {len(csvs)} csv in {SRC}")
    if not csvs:
        print("[error] no source csv found")
        return 1

    total_rows = 0
    total_missing = 0
    for src_csv in csvs:
        df = pd.read_csv(src_csv)
        before_sample = df["npy_path"].iloc[0]
        # clip_name 기준으로 19node path를 glob으로 찾음 (shift fix로 깨진 ID 매핑 보정)
        df["npy_path"] = df["clip_name"].apply(find_19node_path)
        after_sample = df["npy_path"].iloc[0]

        if args.verify:
            exists_mask = df["npy_path"].apply(lambda p: bool(p) and os.path.exists(p))
            n_missing = int((~exists_mask).sum())
            if n_missing > 0:
                total_missing += n_missing
                miss = df.loc[~exists_mask, "clip_name"].head(5).tolist()
                print(f"  drop {n_missing} missing rows in {os.path.basename(src_csv)}: {miss}")
            df = df[exists_mask].reset_index(drop=True)
            df["has_npy"] = True

        out = os.path.join(DST, os.path.basename(src_csv))
        df.to_csv(out, index=False, encoding="utf-8")
        total_rows += len(df)

    print(f"[done] wrote {len(csvs)} csv ({total_rows} rows total) to {DST}")
    if args.verify:
        print(f"[verify] total missing npy: {total_missing}")
        if total_missing > 0:
            print("[hint] merge_19node.py 먼저 실행해서 19노드 npy 생성하세요.")
    print()
    print("[sample path swap]")
    print(f"  before: {before_sample}")
    print(f"  after : {after_sample}")
    return 1 if (args.verify and total_missing > 0) else 0


if __name__ == "__main__":
    sys.exit(main())
