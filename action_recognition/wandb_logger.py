"""
wandb_logger.py — wandb 초기화 + train/test 로그 헬퍼.

WANDB_API_KEY 환경변수 미설정 시 wandb 비활성 (None 반환).

환경변수:
  WANDB_API_KEY    필수 (없으면 disabled)
  WANDB_ENTITY     default: jerk5
  WANDB_PROJECT    default: Jerk5_STGCN
"""
import os
import numpy as np
import wandb

from config import LABEL_NAMES

LABEL_NAMES_3CLASS = ("fail_drop", "fail_etc", "success")


def _binary_collapse(y_true, y_pred, probs):
    """3-class → binary 변환 (0,1 = fail / 2 = success). probs (N,3) → (N,2)."""
    y_true_b = (np.asarray(y_true) == 2).astype(int)
    y_pred_b = (np.asarray(y_pred) == 2).astype(int)
    probs_b = np.column_stack([probs[:, 0] + probs[:, 1], probs[:, 2]])
    return y_true_b, y_pred_b, probs_b


def _build_plots(y_true, y_pred, probs):
    """confusion matrix + PR + ROC. 3-class 자동 감지 (CM은 3-class, PR/ROC는 binary collapse)."""
    n_classes = probs.shape[1] if probs.ndim == 2 else 2
    if n_classes == 3:
        y_true_b, _, probs_b = _binary_collapse(y_true, y_pred, probs)
        cm = wandb.plot.confusion_matrix(
            probs=None, y_true=y_true, preds=y_pred, class_names=list(LABEL_NAMES_3CLASS))
        pr = wandb.plot.pr_curve(y_true_b, probs_b, labels=list(LABEL_NAMES))
        roc = wandb.plot.roc_curve(y_true_b, probs_b, labels=list(LABEL_NAMES))
    else:
        cm = wandb.plot.confusion_matrix(
            probs=None, y_true=y_true, preds=y_pred, class_names=list(LABEL_NAMES))
        pr = wandb.plot.pr_curve(y_true, probs, labels=list(LABEL_NAMES))
        roc = wandb.plot.roc_curve(y_true, probs, labels=list(LABEL_NAMES))
    return cm, pr, roc


def maybe_init(args, model, fold_id, run_name, group_name,
               train_ds, valid_ds, test_ds, n_params, fold_dir):
    """WANDB_API_KEY 없으면 None 반환. wandb 비활성 모드."""
    api_key = os.environ.get("WANDB_API_KEY")
    if not api_key:
        try:
            from wandb_config import WANDB_API_KEY as api_key  # type: ignore
        except ImportError:
            pass
    if not api_key:
        print("[wandb] disabled (set WANDB_API_KEY env var or wandb_config.py)")
        return None
    cw_tag = f"cw-{args.class_weight}" if args.class_weight != "none" else "no-class-weight"
    tags = ["from-scratch", "no-amp", cw_tag,
            args.length_policy, f"T{args.target_T}", args.lift]
    if fold_id is not None:
        tags += [f"cv{args.cv}", f"fold{fold_id}"]
    if args.tag:
        tags.append(args.tag)
    if getattr(args, "adaptive_cw", False):
        tags.append("adaptive-cw")
        tags.append(f"target-rf-{args.target_rf}")
    if getattr(args, "constrained_es", False):
        tags.append("constrained-es-acc")
        if getattr(args, "es_grace_period", 0) > 0:
            tags.append(f"grace-{args.es_grace_period}")
    if getattr(args, "angle_mode", "none") != "none":
        tags.append(f"angle-{args.angle_mode}")
    if getattr(args, "num_classes", 2) == 3:
        tags.append("3class")
    if getattr(args, "oversample_fail_etc", False):
        tags.append(f"oversample-fail-etc-{args.fail_etc_weight}")
    wandb.login(key=api_key)
    run = wandb.init(
        entity=os.environ.get("WANDB_ENTITY", "jerk5"),
        project=os.environ.get("WANDB_PROJECT", "Jerk5_STGCN"),
        group=group_name, name=run_name, tags=tags,
        config={
            **vars(args), "n_params": n_params, "fold_id": fold_id,
            "train_n": len(train_ds), "valid_n": len(valid_ds), "test_n": len(test_ds),
            "train_class_counts": train_ds.class_counts(),
            "valid_class_counts": valid_ds.class_counts(),
            "test_class_counts":  test_ds.class_counts(),
            "model": "mmaction2 STGCN + H36M graph + Linear head",
            "graph_layout": "H36M_17", "amp": False, "fold_dir": fold_dir,
        },
        settings=wandb.Settings(_disable_stats=False),
        reinit=True,
    )
    wandb.watch(model, log="gradients", log_freq=200)
    return run


def log_best_valid(epoch, valid_m, y_true_v, y_pred_v, probs_v):
    """best_epoch 갱신 시 wandb summary + plots. 3-class 자동 감지 (probs.shape[1])."""
    wandb.run.summary["best_epoch"] = epoch
    for k, v in valid_m.items():
        wandb.run.summary[f"best_valid/{k}"] = v
    cm, pr, roc = _build_plots(y_true_v, y_pred_v, probs_v)
    wandb.log({
        "valid/confusion_matrix": cm,
        "valid/pr_curve": pr,
        "valid/roc_curve": roc,
    }, step=epoch)


def log_test(test_m, y_true_t, y_pred_t, probs_t, test_ds, test_df,
             best_ckpt_path, best_epoch, lift, fold_id):
    """test 결과 + predictions table + model artifact.

    test scalar는 wandb auto-step으로 log (현재 step보다 자동으로 다음으로 진행).
    plot은 scalar와 분리 log (같은 dict에 두면 scalar가 잘 안 잡힘).
    """
    # auto-step (명시적 step= 안 줌) — 학습 마지막 step + 1로 자동 진행됨
    wandb.log({f"test/{k}": v for k, v in test_m.items()})
    cm, pr, roc = _build_plots(y_true_t, y_pred_t, probs_t)
    wandb.log({"test/confusion_matrix": cm, "test/pr_curve": pr, "test/roc_curve": roc})
    for k, v in test_m.items():
        wandb.run.summary[f"test/{k}"] = v
    wandb.run.summary["test/n"] = len(test_ds)

    if test_df is not None:
        meta_cols = [c for c in ["clip_name", "lift_type", "success_fail", "judge_result",
                                 "gender", "age_group", "weight_class"]
                     if c in test_df.columns]
        cols = ["true_label", "pred_label", "correct",
                "prob_fail", "prob_success"] + meta_cols
        table = wandb.Table(columns=cols)
        for i, row in test_df.iterrows():
            base = [int(y_true_t[i]), int(y_pred_t[i]),
                    bool(y_true_t[i] == y_pred_t[i]),
                    float(probs_t[i, 0]), float(probs_t[i, 1])]
            base += [row[c] for c in meta_cols]
            table.add_data(*base)
        wandb.log({"test/predictions": table})

    art = wandb.Artifact(
        name=f"{lift}-stgcn-best{'-fold'+str(fold_id) if fold_id is not None else ''}",
        type="model", description=f"best.pth at epoch {best_epoch}")
    art.add_file(best_ckpt_path)
    wandb.log_artifact(art)
    wandb.finish()
