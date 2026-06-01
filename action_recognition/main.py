"""
main.py — Jerk5 ST-GCN++ 학습 entry point.

사용:
  python main.py --lift snatch     --target-T 333 --batch-size 16 --cv 5 --cv-fold 0
  python main.py --lift clean_jerk --target-T 666 --batch-size 16 --cv 5 --cv-fold 0

환경변수 (선택):
  JERK5_DATA_ROOT   data 디렉토리 (default: ./data)
  JERK5_RUNS_DIR    학습 결과 저장 (default: ./runs)
  WANDB_API_KEY     wandb 로그 (없으면 자동 비활성)
  WANDB_ENTITY      (default: jerk5)
  WANDB_PROJECT     (default: Jerk5_STGCN)
  WANDB_RUN_GROUP   (default: baseline-v1)

데이터 가정:
  data/splits/cv{K}/{lift}_fold{k}_{train,valid,test}.csv (CV 모드)
  또는 data/by_lift/{lift}/{split}/{label}/*.npy (단일 split 모드)
"""
import argparse
import json
import os
import random
from datetime import datetime

# CUBLAS workspace config는 torch import 전에 설정되어야 cuBLAS 결정성 적용됨
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch

from config import LIFT_TYPES, LENGTH_POLICIES, RUNS_DIR, SPLITS_DIR
from dataset import WeightliftingDataset, ANGLE_MODES_KNOWN
from trainer import train_one_fold, summarize_folds, build_config_dirname


def seed_everything(seed):
    """Reproducible 학습용 seed + cuDNN 결정성 강제."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # cuDNN 결정성: conv backward의 atomicAdd 비결정성 제거
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # 기타 비결정 op는 warn_only로 (실패 시 학습 중단 방지)
    torch.use_deterministic_algorithms(True, warn_only=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lift", choices=LIFT_TYPES, required=True)
    p.add_argument("--length-policy", choices=list(LENGTH_POLICIES), default="stretch")
    p.add_argument("--target-T", type=int, required=True,
                   help="모델 입력 시퀀스 길이 (lift별 median frame 수)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=0,
                   help="0이면 main process 단독 (Windows에서 가장 안전, 정책 default — 다른 branch와 통일). "
                        "-1이면 os.cpu_count()//2 자동 (>0은 Windows spawn cost로 ~28× slowdown 위험). "
                        ">0일 때도 worker_init_fn+generator로 fold 결정성은 유지됨.")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--tag", type=str, default="")
    p.add_argument("--cv", type=int, default=0,
                   help="K>=2면 K-fold CV (data/splits/cv{K}/ CSV 사용)")
    p.add_argument("--cv-fold", type=int, default=None,
                   help="CV 모드에서 특정 fold 하나만 학습")
    p.add_argument("--class-weight", choices=["none", "balanced", "inverse"], default="none")
    p.add_argument("--backbone-tag", type=str, default="stgcn++",
                   help="run/group name에 들어가는 모델 식별자 (stgcn/stgcn++/ctrgcn/msg3d 등)")
    p.add_argument("--pretrained-backbone", type=str, default=None,
                   help="SSL pretrained STGCN++ backbone .pth 경로. "
                        "제공 시 backbone weight만 load (fc head는 from-scratch).")
    p.add_argument("--backbone-lr-ratio", type=float, default=0.1,
                   help="--pretrained-backbone 사용 시 backbone LR을 head LR의 몇 배로 할지 "
                        "(default 0.1 → head 1e-3 시 backbone 1e-4). full FT differential LR.")
    p.add_argument("--simple-run-name", action="store_true",
                   help="run name을 '{lift}_{backbone}_fold{k}' 형식으로 단순화. "
                        "group name도 '{lift}_{backbone}'로 단순화.")
    p.add_argument("--add-angle-features", action="store_true",
                   help="[DEPRECATED, --angle-mode 사용] Phase 3 첫 실험: 7-angle all-joints. "
                        "--angle-mode 미지정 시 'all'로 자동 매핑 (backward compat).")
    p.add_argument("--angle-mode", choices=ANGLE_MODES_KNOWN, default="none",
                   help="Phase 3 angle features 모드. "
                        "none(C=3) / all(7 triplet, C=5) / "
                        "elbow_only(2 elbow, C=5, A) / "
                        "elbow_amplify(log-inverse angle, C=5, A') / "
                        "elbow_rich(angle+vel+accel+proj+sigmoid, C=8, B). "
                        "SSL pretrained ckpt load 시 첫 conv/data_bn은 shape mismatch로 random init.")
    p.add_argument("--sigmoid-slope", type=float, default=20.0,
                   help="elbow_rich mode의 sigmoid emphasis slope. "
                        "큰 값일수록 transition 가파름 (default 20 ≈ ±10° 전환폭).")
    p.add_argument("--sigmoid-center-deg", type=float, default=178.0,
                   help="elbow_rich mode의 sigmoid emphasis center 각도(°). default 178.")
    # ── Adaptive class weight (controller on val recall_fail) ──
    p.add_argument("--adaptive-cw", action="store_true",
                   help="매 epoch val recall_fail < target-rf 면 w_fail multiplicative ↑, "
                        "충족 시 살짝 ↓ (proportional controller). "
                        "Type I 오류 α=1-target-rf 통제 목적.")
    p.add_argument("--target-rf", type=float, default=0.95,
                   help="--adaptive-cw target val recall_fail. default 0.95 (α=0.05).")
    p.add_argument("--cw-step-up", type=float, default=1.10,
                   help="--adaptive-cw rF<target 시 w_fail multiplier.")
    p.add_argument("--cw-step-down", type=float, default=0.97,
                   help="--adaptive-cw rF>=target 시 w_fail multiplier (overshoot 방지).")
    p.add_argument("--cw-max", type=float, default=10.0,
                   help="--adaptive-cw w_fail 상한.")
    p.add_argument("--cw-min", type=float, default=0.5,
                   help="--adaptive-cw w_fail 하한.")
    # ── 3-class + fail_etc oversampling (subtype-aware training) ──
    p.add_argument("--num-classes", type=int, default=2, choices=[2, 3],
                   help="2 = binary (default). 3 = (fail_drop, fail_etc, success) — "
                        "필요시 --subtype-csv 로 sub-label 공급. evaluation 은 "
                        "fail_drop+fail_etc → fail 으로 collapse 한 binary metric 동시 제공.")
    p.add_argument("--subtype-csv", type=str, default=None,
                   help="failure_subtype 컬럼 가진 CSV (clip_name 기준). "
                        "--num-classes 3 이거나 --oversample-fail-etc 시 필수.")
    p.add_argument("--oversample-fail-etc", action="store_true",
                   help="WeightedRandomSampler 로 fail_etc 비중 증대. --subtype-csv 필수.")
    p.add_argument("--fail-etc-weight", type=float, default=8.0,
                   help="fail_etc sample weight (다른 클래스는 1.0). default 8.0 ≈ "
                        "fail_drop:fail_etc 7:1 비율 보정.")
    p.add_argument("--constrained-es", action="store_true",
                   help="early stopping/best ckpt: val rF>=target-rf feasible 중 accuracy max. "
                        "feasible 없으면 max val rF 로 fallback. "
                        "Neyman-Pearson 식 'α 통제 하 best' 선택 정책 (user pick: accuracy).")
    p.add_argument("--es-grace-period", type=int, default=0,
                   help="--constrained-es 와 함께. N>0이면 N epoch 안에 feasible (rF>=target-rf) "
                        "못 찾으면 즉시 학습 중단하고 max-acc ckpt (best_acc.pth) 를 best 로 채택. "
                        "feasible 찾으면 정상 모드로 patience 작동. 0이면 grace 없음 (영구 suspend).")
    args = p.parse_args()

    # Backward compat: --add-angle-features 단독 사용은 --angle-mode all 과 동등
    if args.add_angle_features and args.angle_mode == "none":
        args.angle_mode = "all"
        print("[train] --add-angle-features set; angle_mode → 'all'")

    # Validate subtype-aware flags
    if (args.num_classes == 3 or args.oversample_fail_etc) and not args.subtype_csv:
        raise SystemExit("--num-classes 3 또는 --oversample-fail-etc 시 --subtype-csv 필수")
    if args.subtype_csv and not os.path.exists(args.subtype_csv):
        raise SystemExit(f"--subtype-csv 파일 없음: {args.subtype_csv}")

    if args.num_workers < 0:
        args.num_workers = max(1, (os.cpu_count() or 2) // 2)
    print(f"[train] num_workers={args.num_workers} angle_mode={args.angle_mode}")

    seed_everything(args.seed)
    cfg_name = build_config_dirname(args)
    cfg_dir = os.path.join(RUNS_DIR,
                           cfg_name + "-" + datetime.now().strftime("%y%m%d-%H%M%S"))
    os.makedirs(cfg_dir, exist_ok=True)
    print(f"[train] config dir: {cfg_dir}")
    print(f"[train] lift={args.lift} policy={args.length_policy} "
          f"T={args.target_T} bs={args.batch_size} cv={args.cv}")

    if args.cv and args.cv >= 2:
        cv_dir = os.path.join(SPLITS_DIR, f"cv{args.cv}")
        if not os.path.isdir(cv_dir):
            raise FileNotFoundError(
                f"CV split dir not found: {cv_dir}. Prepare CSV splits first.")
        if args.simple_run_name:
            group_name = f"{args.lift}_{args.backbone_tag}"
        else:
            group_name = f"cv{args.cv}-{args.lift}-{args.length_policy}-T{args.target_T}"
            if args.tag:
                group_name += f"-{args.tag}"

        fold_results = []
        for k in range(args.cv):
            if args.cv_fold is not None and k != args.cv_fold:
                continue
            # 각 fold 시작 시 reseed — 이전 fold 학습이 RNG state를 소비해서
            # fold 1+가 비결정적이 되는 것 방지. 모든 fold가 같은 seed로 출발.
            seed_everything(args.seed)
            train_csv = os.path.join(cv_dir, f"{args.lift}_fold{k}_train.csv")
            valid_csv = os.path.join(cv_dir, f"{args.lift}_fold{k}_valid.csv")
            test_csv  = os.path.join(cv_dir, f"{args.lift}_fold{k}_test.csv")
            train_ds = WeightliftingDataset(args.lift, "train", args.target_T,
                                            length_policy=args.length_policy,
                                            csv_path=train_csv, path_col="npy_path",
                                            angle_mode=args.angle_mode,
                                            sigmoid_slope=args.sigmoid_slope,
                                            sigmoid_center_deg=args.sigmoid_center_deg,
                                            num_classes=args.num_classes,
                                            subtype_csv_path=args.subtype_csv)
            valid_ds = WeightliftingDataset(args.lift, "valid", args.target_T,
                                            length_policy=args.length_policy,
                                            csv_path=valid_csv, path_col="npy_path",
                                            angle_mode=args.angle_mode,
                                            sigmoid_slope=args.sigmoid_slope,
                                            sigmoid_center_deg=args.sigmoid_center_deg,
                                            num_classes=args.num_classes,
                                            subtype_csv_path=args.subtype_csv)
            test_ds  = WeightliftingDataset(args.lift, "test",  args.target_T,
                                            length_policy=args.length_policy,
                                            csv_path=test_csv,  path_col="npy_path",
                                            angle_mode=args.angle_mode,
                                            sigmoid_slope=args.sigmoid_slope,
                                            sigmoid_center_deg=args.sigmoid_center_deg,
                                            num_classes=args.num_classes,
                                            subtype_csv_path=args.subtype_csv)
            test_df = pd.read_csv(test_csv)
            if args.simple_run_name:
                run_name = f"{args.lift}_{args.backbone_tag}_fold{k}"
            else:
                run_name = f"{args.lift}-{args.length_policy}-T{args.target_T}-fold{k}"
                if args.tag:
                    run_name += f"-{args.tag}"
            fold_dir = os.path.join(cfg_dir, f"fold{k}")
            res = train_one_fold(args, train_ds, valid_ds, test_ds, test_df,
                                 fold_dir, run_name, group_name, fold_id=k)
            fold_results.append(res)
            with open(os.path.join(cfg_dir, "cv_summary.json"), "w", encoding="utf-8") as f:
                json.dump(summarize_folds(fold_results, args), f, indent=2)

        summary = summarize_folds(fold_results, args)
        with open(os.path.join(cfg_dir, "cv_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print("\n========= CV SUMMARY =========")
        print(json.dumps(summary["test_aggregate"], indent=2))
        print(f"saved: {os.path.join(cfg_dir, 'cv_summary.json')}")
    else:
        # 단일 split (folder mode)
        train_ds = WeightliftingDataset(args.lift, "train", args.target_T,
                                        length_policy=args.length_policy)
        valid_ds = WeightliftingDataset(args.lift, "valid", args.target_T,
                                        length_policy=args.length_policy)
        test_ds  = WeightliftingDataset(args.lift, "test",  args.target_T,
                                        length_policy=args.length_policy)
        test_csv = os.path.join(SPLITS_DIR, f"{args.lift}_test.csv")
        test_df = pd.read_csv(test_csv) if os.path.exists(test_csv) else None
        run_name = f"{args.lift}-stgcn++-baseline-{args.length_policy}-T{args.target_T}"
        if args.tag:
            run_name += f"-{args.tag}"
        group_name = os.environ.get("WANDB_RUN_GROUP", "baseline-v1")
        train_one_fold(args, train_ds, valid_ds, test_ds, test_df,
                       cfg_dir, run_name, group_name, fold_id=None)


if __name__ == "__main__":
    main()
