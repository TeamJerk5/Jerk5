"""
metrics.py — 분류 metric 계산 + class-weighted CrossEntropyLoss.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    f1_score, roc_auc_score, precision_score, recall_score,
)


def compute_metrics(y_true, y_pred, probs, loss_value):
    """분류 metrics. Binary 또는 3-class 자동 감지 (probs.shape[1]).

    3-class convention: 0=fail_drop, 1=fail_etc, 2=success. 'fail' = {0, 1} 로 collapse.
    Binary mode: 0=fail, 1=success (기존 유지).

    Args:
      y_true, y_pred: (N,) int. probs: (N, C) float. loss_value: scalar.
    Returns:
      dict — 항상 binary 지표 (rF, rS, F1, AUC 등) 포함. 3-class 인 경우 추가로
      per-subtype recall (recall_fail_drop, recall_fail_etc, recall_success_3c).
    """
    C = probs.shape[1] if probs.ndim == 2 else 2
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if C == 3:
        # Collapse to binary: 0,1 → fail(0); 2 → success(1)
        y_true_b = (y_true == 2).astype(int)
        y_pred_b = (y_pred == 2).astype(int)
        prob_success_b = probs[:, 2]
        # Per-subtype recall (only meaningful where ground truth has that class)
        sub_metrics = {}
        for lab, name in [(0, "recall_fail_drop"), (1, "recall_fail_etc"), (2, "recall_success_3c")]:
            mask = (y_true == lab)
            if mask.sum() > 0:
                if lab == 2:
                    sub_metrics[name] = float((y_pred[mask] == 2).mean())
                else:
                    sub_metrics[name] = float((y_pred[mask] != 2).mean())  # caught as fail (0 or 1)
            else:
                sub_metrics[name] = float("nan")
    else:
        y_true_b = y_true
        y_pred_b = y_pred
        prob_success_b = probs[:, 1]
        sub_metrics = {}

    metrics = {
        "loss": float(loss_value),
        "acc": float((y_pred_b == y_true_b).mean()),
        "macro_f1": float(f1_score(y_true_b, y_pred_b, average="macro", zero_division=0)),
        "precision_fail": float(precision_score(y_true_b, y_pred_b, pos_label=0, zero_division=0)),
        "precision_success": float(precision_score(y_true_b, y_pred_b, pos_label=1, zero_division=0)),
        "recall_fail": float(recall_score(y_true_b, y_pred_b, pos_label=0, zero_division=0)),
        "recall_success": float(recall_score(y_true_b, y_pred_b, pos_label=1, zero_division=0)),
    }
    try:
        metrics["auc"] = float(roc_auc_score(y_true_b, prob_success_b))
    except ValueError:
        metrics["auc"] = float("nan")
    metrics.update(sub_metrics)
    return metrics


def build_criterion(class_weight: str, train_ds, device):
    """class_weight 옵션 반영한 CrossEntropyLoss. 2-class / 3-class 자동 감지.

    balanced: w = N / (C * count_c)        (sklearn 식)
    inverse:  fail class 들에 success/fail_count 비율 (3-class 모드는 'none' 권장)
    none:     uniform
    """
    cc = train_ds.class_counts()
    num_classes = getattr(train_ds, "num_classes", 2)
    if class_weight == "balanced":
        if num_classes == 3:
            n = cc["fail_drop"] + cc["fail_etc"] + cc["success"]
            w = [n / (3.0 * max(cc["fail_drop"], 1)),
                 n / (3.0 * max(cc["fail_etc"], 1)),
                 n / (3.0 * max(cc["success"], 1))]
        else:
            n = cc["fail"] + cc["success"]
            w = [n / (2.0 * cc["fail"]), n / (2.0 * cc["success"])]
    elif class_weight == "inverse" and num_classes == 2:
        w = [cc["success"] / cc["fail"], 1.0]
    else:
        w = None
    if w is not None:
        weight = torch.tensor(w, dtype=torch.float32, device=device)
        print(f"[cw] {class_weight}: w={[round(x, 4) for x in w]}")
        return nn.CrossEntropyLoss(weight=weight)
    return nn.CrossEntropyLoss()
