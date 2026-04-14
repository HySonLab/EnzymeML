"""Shared metric functions for EC number prediction evaluation.

Consolidates metric computation from train, evaluate, and accelerated
modules into a single source of truth.

Functions:
    threshold_sweep_f1_max: CLEAN-style threshold-sweep F1-max.
    compute_auroc_ovr: One-vs-rest AUROC per class via trapezoidal rule.
    compute_metrics: Unified metric computation with optional extras.
"""

import torch


def threshold_sweep_f1_max(logits, targets, num_classes, num_thresholds=51):
    """Threshold-sweep F1-max (CLEAN-style).

    Sweeps confidence thresholds on softmax probabilities and reports the
    macro-F1 at the optimal threshold.  Samples whose max probability falls
    below the threshold receive no prediction (treated as incorrect).
    """
    probs = torch.softmax(logits, dim=-1)
    max_probs, max_classes = probs.max(dim=-1)
    thresholds = torch.linspace(0.0, 1.0, num_thresholds)
    best_f1 = 0.0
    for t in thresholds:
        preds = torch.where(max_probs >= t, max_classes,
                            torch.full_like(max_classes, -1))
        # macro-F1 over classes present in targets
        present = targets.unique()
        f1_sum = 0.0
        count = 0
        for c in present:
            c = c.item()
            tp = ((preds == c) & (targets == c)).float().sum()
            fp = ((preds == c) & (targets != c)).float().sum()
            fn = ((preds != c) & (targets == c)).float().sum()
            precision = tp / (tp + fp).clamp(min=1e-8)
            recall = tp / (tp + fn).clamp(min=1e-8)
            f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-8)
            f1_sum += f1.item()
            count += 1
        macro_f1_t = f1_sum / max(count, 1)
        best_f1 = max(best_f1, macro_f1_t)
    return best_f1


def compute_auroc_ovr(logits, targets, num_classes):
    """Compute one-vs-rest AUROC per class via trapezoidal rule.

    Returns:
        Dict mapping ``"class_{c}"`` to AUROC float for each class with
        at least one positive and one negative sample.
    """
    probs = torch.softmax(logits, dim=-1)
    auroc = {}

    for c in range(num_classes):
        y_true = (targets == c).float()
        y_score = probs[:, c]

        if y_true.sum() == 0 or y_true.sum() == len(y_true):
            continue

        sorted_indices = y_score.argsort(descending=True)
        sorted_true = y_true[sorted_indices]

        tps = sorted_true.cumsum(0)
        fps = (1 - sorted_true).cumsum(0)

        total_pos = y_true.sum()
        total_neg = len(y_true) - total_pos

        tpr = tps / total_pos.clamp(min=1)
        fpr = fps / total_neg.clamp(min=1)

        tpr = torch.cat([torch.zeros(1), tpr])
        fpr = torch.cat([torch.zeros(1), fpr])

        auc = torch.trapezoid(tpr, fpr).item()
        auroc[f"class_{c}"] = auc

    return auroc


def compute_metrics(logits, targets, num_classes, *,
                    per_class=False, auroc=False, ece=False,
                    micro_f1=False, coverage=False):
    """Compute evaluation metrics for EC prediction (single-label).

    Always computes: ``f1_max``, ``macro_f1``, ``macro_precision``,
    ``macro_recall``, ``accuracy``, ``top_k`` (k=1,3,5).

    Args:
        logits: Raw predictions ``[N, C]``.
        targets: Class indices ``[N]``.
        num_classes: Total number of classes.
        per_class: Include per-class precision/recall/f1/support dict.
        auroc: Compute per-class and macro AUROC (one-vs-rest).
        ece: Compute Expected Calibration Error (10-bin).
        micro_f1: Compute micro-averaged F1.
        coverage: Compute fraction of classes with F1 > 0.5 and
            include ``per_class_f1`` list.

    Returns:
        Dict with metric values. When ``per_class=True``, includes a
        ``"per_class"`` sub-dict keyed by ``"class_{c}"``.
    """
    preds = logits.argmax(dim=-1)
    accuracy = (preds == targets).float().mean().item()

    # Per-class statistics
    f1_scores = []          # F1 for classes present in targets or preds (sklearn-style)
    precision_scores = []
    recall_scores = []
    all_class_f1 = []       # F1 for every class (including absent), for coverage
    per_class_data = {} if per_class else None
    tp_total, fp_total, fn_total = 0.0, 0.0, 0.0

    for c in range(num_classes):
        tp = ((preds == c) & (targets == c)).float().sum()
        fp = ((preds == c) & (targets != c)).float().sum()
        fn = ((preds != c) & (targets == c)).float().sum()

        tp_val = tp.item()
        fp_val = fp.item()
        fn_val = fn.item()

        if micro_f1:
            tp_total += tp_val
            fp_total += fp_val
            fn_total += fn_val

        prec_val = tp_val / max(tp_val + fp_val, 1e-8)
        rec_val = tp_val / max(tp_val + fn_val, 1e-8)
        f1_val = (2 * prec_val * rec_val / max(prec_val + rec_val, 1e-8)
                  if (prec_val + rec_val) > 0 else 0.0)

        if coverage:
            all_class_f1.append(f1_val)

        if tp_val + fp_val + fn_val > 0:
            # Class present in targets or predictions — include in macro average
            f1_scores.append(f1_val)
            precision_scores.append(prec_val)
            recall_scores.append(rec_val)

        if per_class:
            support = int((targets == c).sum().item())
            per_class_data[f"class_{c}"] = {
                "precision": round(prec_val, 4),
                "recall": round(rec_val, 4),
                "f1": round(f1_val, 4),
                "support": support,
            }

    macro_f1 = sum(f1_scores) / max(len(f1_scores), 1)
    macro_precision = sum(precision_scores) / max(len(precision_scores), 1)
    macro_recall = sum(recall_scores) / max(len(recall_scores), 1)

    # Threshold-sweep F1-max (CLEAN-style)
    f1_max = threshold_sweep_f1_max(logits, targets, num_classes)

    # Top-k accuracy
    top_k = {}
    for k in [1, 3, 5]:
        if k <= num_classes:
            top_k_preds = logits.topk(k, dim=-1).indices
            hits = (top_k_preds == targets.unsqueeze(-1)).any(dim=-1).float().mean().item()
            top_k[f"top_{k}"] = round(hits, 4)

    result = {
        "f1_max": f1_max,
        "macro_f1": macro_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "accuracy": accuracy,
        **top_k,
    }

    # Optional: micro F1
    if micro_f1:
        micro_prec = tp_total / max(tp_total + fp_total, 1e-8)
        micro_rec = tp_total / max(tp_total + fn_total, 1e-8)
        result["micro_f1"] = (2 * micro_prec * micro_rec
                              / max(micro_prec + micro_rec, 1e-8))

    # Optional: coverage (fraction of classes with F1 > 0.5)
    if coverage:
        result["coverage"] = sum(1 for f1 in all_class_f1 if f1 > 0.5) / max(num_classes, 1)
        result["per_class_f1"] = [round(f, 4) for f in all_class_f1]

    # Optional: ECE (Expected Calibration Error, 10 bins)
    if ece:
        probs = torch.softmax(logits, dim=-1)
        confidences, predicted = probs.max(dim=-1)
        correct = (predicted == targets).float()
        ece_val = 0.0
        n_bins = 10
        for i in range(n_bins):
            lo = i / n_bins
            hi = (i + 1) / n_bins
            in_bin = (confidences > lo) & (confidences <= hi)
            if in_bin.sum() > 0:
                bin_acc = correct[in_bin].mean().item()
                bin_conf = confidences[in_bin].mean().item()
                ece_val += in_bin.float().sum().item() * abs(bin_acc - bin_conf)
        ece_val /= max(len(targets), 1)
        result["ece"] = ece_val

    # Optional: AUROC (one-vs-rest)
    if auroc:
        auroc_scores = compute_auroc_ovr(logits, targets, num_classes)
        macro_auroc = (sum(auroc_scores.values()) / max(len(auroc_scores), 1)
                       if auroc_scores else 0.0)
        result["macro_auroc"] = macro_auroc
        if per_class and per_class_data:
            for c_name, auc_val in auroc_scores.items():
                if c_name in per_class_data:
                    per_class_data[c_name]["auroc"] = round(auc_val, 4)

    # Add per-class data if requested
    if per_class:
        result["per_class"] = per_class_data

    return result
