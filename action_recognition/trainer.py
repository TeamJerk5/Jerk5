"""
trainer.py — 학습 loop + fold 처리 + 결과 집계.

핵심 entry: train_one_fold(args, train_ds, valid_ds, test_ds, test_df, ...)
  → 한 fold (또는 단일 split)의 학습 + valid early stopping + test on best ckpt.
"""
import json
import os
import random as _random
import shutil

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.optim.lr_scheduler import CosineAnnealingLR

from model import STGCNPlusPlusClassifier, count_parameters
from metrics import compute_metrics, build_criterion
from dataset import angle_mode_channel_count
import wandb_logger


def _seed_worker(worker_id):
    """DataLoader worker 결정성: torch가 worker별 base_seed+worker_id를 자동 부여하므로
    그 값으로 numpy/random도 동기화. num_workers>0에서 fold-bit-exact 재현 보장."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    _random.seed(worker_seed)


# ============================================================
# 학습/평가 1 epoch
# ============================================================
def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    """train=False면 eval 모드. 반환: (metrics, y_true, y_pred, probs)."""
    model.train() if train else model.eval()
    total_loss = 0.0
    n_seen = 0
    all_logits, all_y = [], []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            n_seen += x.size(0)
            all_logits.append(logits.detach().cpu())
            all_y.append(y.detach().cpu())
    logits = torch.cat(all_logits).numpy()
    y_true = torch.cat(all_y).numpy()
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    y_pred = probs.argmax(axis=1)
    metrics = compute_metrics(y_true, y_pred, probs, total_loss / max(n_seen, 1))
    return metrics, y_true, y_pred, probs


# ============================================================
# 한 fold 학습 + valid + test
# ============================================================
def train_one_fold(args, train_ds, valid_ds, test_ds, test_df,
                   fold_dir, run_name, group_name, fold_id=None):
    os.makedirs(fold_dir, exist_ok=True)
    best_ckpt_path = os.path.join(fold_dir, "best.pth")
    last_ckpt_path = os.path.join(fold_dir, "last.pth")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"\n[fold={fold_id}] device={device} | "
          f"train={len(train_ds)} valid={len(valid_ds)} test={len(test_ds)}")
    print(f"[fold={fold_id}] train class={train_ds.class_counts()} | "
          f"valid class={valid_ds.class_counts()} | test class={test_ds.class_counts()}")

    # train_loader shuffle용 generator는 fold seed로 명시 초기화 (global RNG 의존 X)
    train_gen = torch.Generator()
    train_gen.manual_seed(args.seed)

    # WeightedRandomSampler (--oversample-fail-etc) 또는 일반 shuffle
    sampler = None
    use_shuffle = True
    if getattr(args, "oversample_fail_etc", False):
        weights = train_ds.sample_weights(
            weight_fail_etc=getattr(args, "fail_etc_weight", 8.0),
            weight_fail_drop=1.0, weight_success=1.0)
        sampler = WeightedRandomSampler(weights=weights, num_samples=len(train_ds),
                                        replacement=True, generator=train_gen)
        use_shuffle = False
        print(f"[oversample] fail_etc weight={getattr(args, 'fail_etc_weight', 8.0)} "
              f"(subtype counts: {train_ds.subtype_counts()})")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=use_shuffle,
                              sampler=sampler,
                              num_workers=args.num_workers, pin_memory=True, drop_last=False,
                              worker_init_fn=_seed_worker, generator=train_gen)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True,
                              worker_init_fn=_seed_worker)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True,
                              worker_init_fn=_seed_worker)

    # in_channels = 3 (좌표) + angle features 채널 수
    angle_mode = getattr(args, "angle_mode", "none") or "none"
    if getattr(args, "add_angle_features", False) and angle_mode == "none":
        angle_mode = "all"   # backward compat
    in_channels = 3 + angle_mode_channel_count(angle_mode)
    num_classes = getattr(args, "num_classes", 2)
    print(f"[train] angle_mode={angle_mode} in_channels={in_channels} num_classes={num_classes}")
    model = STGCNPlusPlusClassifier(num_classes=num_classes, in_channels=in_channels,
                                    dropout=args.dropout).to(device)

    if getattr(args, "pretrained_backbone", None):
        ckpt = torch.load(args.pretrained_backbone, map_location=device, weights_only=False)
        backbone_sd = ckpt["backbone"] if "backbone" in ckpt else ckpt
        # Shape-mismatched keys 필터링 (e.g., in_channels=3 vs 5인 경우 첫 conv/data_bn).
        # strict=False는 key 없는 경우만 처리, size mismatch는 RuntimeError → 직접 제거.
        model_sd = model.backbone.state_dict()
        filtered = {k: v for k, v in backbone_sd.items()
                    if k in model_sd and v.shape == model_sd[k].shape}
        skipped = [k for k in backbone_sd if k not in filtered]
        missing, unexpected = model.backbone.load_state_dict(filtered, strict=False)
        print(f"[pretrained] loaded {args.pretrained_backbone}")
        print(f"[pretrained] missing keys: {len(missing)}, unexpected: {len(unexpected)}")
        if skipped:
            print(f"[pretrained] skipped (shape mismatch, random init): {skipped}")
        if missing:
            print(f"  missing[:5]: {missing[:5]}")
        if unexpected:
            print(f"  unexpected[:5]: {unexpected[:5]}")

    n_params = count_parameters(model)
    criterion = build_criterion(args.class_weight, train_ds, device)
    # Adaptive class weight controller state (rebuilt criterion each epoch if --adaptive-cw)
    if criterion.weight is not None:
        w_fail, w_success = [float(x) for x in criterion.weight.detach().cpu().tolist()]
    else:
        w_fail, w_success = 1.0, 1.0
    if getattr(args, "adaptive_cw", False):
        print(f"[adaptive-cw] init w_fail={w_fail:.4f} target_rF={args.target_rf} "
              f"step_up={args.cw_step_up} step_down={args.cw_step_down} "
              f"clip=[{args.cw_min}, {args.cw_max}]")

    if getattr(args, "pretrained_backbone", None):
        backbone_lr = args.lr * args.backbone_lr_ratio
        param_groups = [
            {"params": model.backbone.parameters(), "lr": backbone_lr,
             "weight_decay": args.weight_decay},
            {"params": model.fc.parameters(), "lr": args.lr,
             "weight_decay": args.weight_decay},
        ]
        optimizer = torch.optim.AdamW(param_groups)
        print(f"[pretrained] differential LR: backbone {backbone_lr}, head {args.lr}")
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    wandb_run = wandb_logger.maybe_init(args, model, fold_id, run_name, group_name,
                                        train_ds, valid_ds, test_ds, n_params, fold_dir)
    use_wandb = wandb_run is not None
    if use_wandb:
        import wandb

    best_val_f1 = -1.0          # legacy mode (constrained_es=False)
    best_feasible_acc = None    # constrained mode: max acc among rF>=target_rf
    best_fallback_rf = -1.0     # constrained mode: max rF when no feasible epoch yet
    # Grace-period parallel tracking (used when --es-grace-period > 0)
    best_acc_overall = -1.0
    best_acc_overall_epoch = 0
    best_acc_overall_metrics = None
    best_acc_ckpt_path = os.path.join(fold_dir, "best_acc.pth")
    grace_period = getattr(args, "es_grace_period", 0) or 0
    track_overall_acc = (getattr(args, "constrained_es", False) and grace_period > 0)

    best_valid_metrics = None
    best_epoch = 0
    epochs_no_improve = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_m, _, _, _ = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        valid_m, y_true_v, y_pred_v, probs_v = run_epoch(
            model, valid_loader, criterion, optimizer, device, train=False)
        scheduler.step()

        # ── Adaptive class weight update (proportional controller on val rF) ──
        if getattr(args, "adaptive_cw", False):
            if valid_m["recall_fail"] < args.target_rf:
                w_fail *= args.cw_step_up
            else:
                w_fail *= args.cw_step_down
            w_fail = float(np.clip(w_fail, args.cw_min, args.cw_max))
            new_weight = torch.tensor([w_fail, w_success], dtype=torch.float32, device=device)
            criterion = torch.nn.CrossEntropyLoss(weight=new_weight)

        # ── Parallel: track max acc overall (for --es-grace-period fallback swap at end) ──
        rF, acc = valid_m["recall_fail"], valid_m["acc"]
        if track_overall_acc and acc > best_acc_overall + 1e-6:
            best_acc_overall = acc
            best_acc_overall_epoch = epoch
            best_acc_overall_metrics = valid_m
            torch.save({"epoch": epoch, "model": model.state_dict(),
                        "valid_metrics": valid_m, "args": vars(args)}, best_acc_ckpt_path)

        log = {"epoch": epoch, "lr": scheduler.get_last_lr()[0],
               "adaptive_cw/w_fail": w_fail, "adaptive_cw/w_success": w_success}
        log.update({f"train/{k}": v for k, v in train_m.items()})
        log.update({f"valid/{k}": v for k, v in valid_m.items()})
        if track_overall_acc:
            log["constrained/best_acc_overall"] = best_acc_overall
            log["constrained/best_acc_overall_epoch"] = best_acc_overall_epoch
            log["constrained/feasible_found"] = int(best_feasible_acc is not None)
        if use_wandb:
            wandb.log(log, step=epoch)
        history.append(log)

        # ── Best/improvement decision ──
        if getattr(args, "constrained_es", False):
            if rF >= args.target_rf:
                # feasible: maximize accuracy (priority over any fallback)
                if best_feasible_acc is None or acc > best_feasible_acc + 1e-6:
                    best_feasible_acc = acc
                    improved = True
                else:
                    improved = False
            elif best_feasible_acc is not None:
                improved = False  # feasible already found, ignore infeasible drops
            else:
                # No feasible yet — track max rF as fallback ckpt during search
                if rF > best_fallback_rf + 1e-6:
                    best_fallback_rf = rF
                    improved = True
                else:
                    improved = False
        else:
            improved = valid_m["macro_f1"] > best_val_f1 + 1e-6
            if improved:
                best_val_f1 = valid_m["macro_f1"]

        msg = (f"[fold={fold_id} ep {epoch:3d}] "
               f"trL {train_m['loss']:.4f} trA {train_m['acc']:.3f} trF1 {train_m['macro_f1']:.3f} | "
               f"vaL {valid_m['loss']:.4f} vaA {valid_m['acc']:.3f} "
               f"vaF1 {valid_m['macro_f1']:.3f} vaAUC {valid_m['auc']:.3f} "
               f"vaRf {valid_m['recall_fail']:.3f}")
        if getattr(args, "adaptive_cw", False):
            msg += f" w_f {w_fail:.3f}"
        print(msg + ("  *best*" if improved else ""))

        if improved:
            best_valid_metrics = valid_m
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save({"epoch": epoch, "model": model.state_dict(),
                        "valid_metrics": valid_m, "args": vars(args)}, best_ckpt_path)
            if use_wandb:
                wandb_logger.log_best_valid(epoch, valid_m, y_true_v, y_pred_v, probs_v)
        else:
            # Constrained ES: patience suspended while no feasible epoch found yet
            # (give model time to enter rF>=target region; grace-stop below caps this).
            if getattr(args, "constrained_es", False) and best_feasible_acc is None:
                pass
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= args.patience:
                    print(f"[fold={fold_id}] early stopping at epoch {epoch}")
                    break

        # ── Grace deadline: feasible 못 찾고 grace_period epoch 도달 시 즉시 stop ──
        if (getattr(args, "constrained_es", False)
                and grace_period > 0
                and epoch >= grace_period
                and best_feasible_acc is None):
            print(f"[fold={fold_id}] [grace-stop] {grace_period} epoch 안에 "
                  f"feasible (rF>={args.target_rf}) 못 찾음. 학습 중단, "
                  f"max-acc ckpt 채택 예정 (epoch {best_acc_overall_epoch}, "
                  f"acc {best_acc_overall:.4f}).")
            break

    torch.save({"epoch": epoch, "model": model.state_dict()}, last_ckpt_path)

    # ── Grace-period swap: feasible 한번도 못 찾았으면 best.pth ← best_acc.pth ──
    if (track_overall_acc and best_feasible_acc is None
            and best_acc_overall_metrics is not None
            and os.path.exists(best_acc_ckpt_path)):
        shutil.copyfile(best_acc_ckpt_path, best_ckpt_path)
        best_valid_metrics = best_acc_overall_metrics
        best_epoch = best_acc_overall_epoch
        print(f"[fold={fold_id}] [grace-fallback] no feasible epoch within {grace_period}; "
              f"swapped best.pth → max-acc ckpt (epoch {best_acc_overall_epoch}, "
              f"acc {best_acc_overall:.4f}, rF {best_acc_overall_metrics['recall_fail']:.4f})")

    with open(os.path.join(fold_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with open(os.path.join(fold_dir, "valid_results.json"), "w", encoding="utf-8") as f:
        json.dump({"best_epoch": best_epoch, "best_valid_metrics": best_valid_metrics},
                  f, indent=2)

    # Test on held-out (best ckpt)
    print(f"[fold={fold_id}] testing best ckpt (epoch {best_epoch}) on held-out test set...")
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test_m, y_true_t, y_pred_t, probs_t = run_epoch(
        model, test_loader, criterion, optimizer, device, train=False)
    print(f"[fold={fold_id}] TEST  L {test_m['loss']:.4f} "
          f"A {test_m['acc']:.3f} F1 {test_m['macro_f1']:.3f} AUC {test_m['auc']:.3f}")

    if use_wandb:
        wandb_logger.log_test(test_m, y_true_t, y_pred_t, probs_t, test_ds, test_df,
                              best_ckpt_path, best_epoch, args.lift, fold_id)

    # 로컬 test 산출물
    test_results = {"best_epoch": best_epoch, "metrics": test_m, "n": len(test_ds)}
    with open(os.path.join(fold_dir, "test_results.json"), "w", encoding="utf-8") as f:
        json.dump(test_results, f, indent=2)
    if test_df is not None:
        out_df = test_df.copy().reset_index(drop=True)
        if probs_t.shape[1] == 3:
            # 3-class: store 3-class pred + collapsed binary
            out_df["pred_3class"] = y_pred_t      # 0=fail_drop 1=fail_etc 2=success
            out_df["pred"] = (y_pred_t == 2).astype(int)  # collapsed binary (label 컬럼과 호환)
            out_df["prob_fail_drop"] = probs_t[:, 0]
            out_df["prob_fail_etc"] = probs_t[:, 1]
            out_df["prob_success"] = probs_t[:, 2]
            out_df["prob_fail"] = probs_t[:, 0] + probs_t[:, 1]
        else:
            out_df["pred"] = y_pred_t
            out_df["prob_fail"] = probs_t[:, 0]
            out_df["prob_success"] = probs_t[:, 1]
        out_df["correct"] = (out_df["pred"].values == out_df["label"].astype(int).values).astype(int)
        out_df.to_csv(os.path.join(fold_dir, "test_predictions.csv"),
                      index=False, encoding="utf-8-sig")

    return {
        "fold_id": fold_id, "best_epoch": best_epoch,
        "valid_best": best_valid_metrics, "test": test_m,
        "n_train": len(train_ds), "n_valid": len(valid_ds), "n_test": len(test_ds),
    }


# ============================================================
# Fold 결과 집계 + run dir 이름 생성
# ============================================================
def summarize_folds(fold_results, args):
    """fold별 test metrics → mean/std."""
    keys = ("loss", "acc", "macro_f1", "auc",
            "precision_fail", "precision_success", "recall_fail", "recall_success")
    test_agg = {}
    for k in keys:
        vals = [fr["test"].get(k, float("nan")) for fr in fold_results]
        vals_clean = [v for v in vals if v == v]
        if vals_clean:
            test_agg[k] = {
                "mean": float(np.mean(vals_clean)),
                "std": float(np.std(vals_clean, ddof=1)) if len(vals_clean) > 1 else 0.0,
                "values": vals,
            }
        else:
            test_agg[k] = {"mean": float("nan"), "std": float("nan"), "values": vals}
    return {
        "config": {
            "lift": args.lift, "length_policy": args.length_policy,
            "target_T": args.target_T, "cv": args.cv, "epochs": args.epochs,
            "batch_size": args.batch_size, "lr": args.lr,
            "weight_decay": args.weight_decay, "seed": args.seed,
            "class_weight": args.class_weight,
        },
        "n_folds": len(fold_results), "folds": fold_results,
        "test_aggregate": test_agg,
    }


def build_config_dirname(args):
    base = f"{args.lift}_{args.length_policy}_T{args.target_T}"
    if args.cv:
        base = f"cv{args.cv}_{base}"
    if args.tag:
        base = f"{base}_{args.tag}"
    return base
