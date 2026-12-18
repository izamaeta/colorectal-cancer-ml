"""Matplotlib figures shared by all models."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve  # noqa: E402

DPI = 150


def _save(path, tight=False):
    plt.tight_layout()
    plt.savefig(path, dpi=DPI, bbox_inches="tight" if tight else None)
    plt.close()


def clinical_cm(ax, m, title):
    """Confusion matrix with clinical cell labels (rows actual, cols predicted)."""
    cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
    labels = np.array([
        [f"{m['TN']}\n(TN)\nCorrect: No Tumor", f"{m['FP']}\n(FP)\nFalse Alarm"],
        [f"{m['FN']}\n(FN)\nMissed Tumor", f"{m['TP']}\n(TP)\nCorrect: Tumor"],
    ])
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted:\nNo Tumor", "Predicted:\nTumor"], fontsize=10)
    ax.set_yticklabels(["Actual:\nNo Tumor", "Actual:\nTumor"], fontsize=10)
    ax.set_title(title, fontsize=11)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, labels[i, j], ha="center", va="center", fontsize=9, linespacing=1.3,
                color="white" if v > cm.max() / 2 else "black")


def confusion_pair(m_left, m_right, titles, suptitle, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    clinical_cm(axes[0], m_left, titles[0])
    clinical_cm(axes[1], m_right, titles[1])
    fig.suptitle(suptitle, fontsize=12, y=1.02)
    _save(path, tight=True)


def roc(y, proba, name, threshold, path, title=None):
    """ROC curve with the operating point at `threshold` marked."""
    fpr, tpr, _ = roc_curve(y, proba)
    pred = proba >= threshold
    sens = np.sum(pred & (y == 1)) / max(np.sum(y == 1), 1)
    spec = np.sum(~pred & (y == 0)) / max(np.sum(y == 0), 1)
    plt.figure(figsize=(6.5, 5.5))
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc_score(y, proba):.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", alpha=0.6, label="Random classifier")
    plt.scatter(1 - spec, sens, color="red", s=80, zorder=5,
                label=f"Youden = {threshold:.3f}\n(Sens={sens:.2f}, Spec={spec:.2f})")
    plt.xlabel("1 - Specificity (FPR)"); plt.ylabel("Sensitivity (TPR)")
    plt.title(title or f"ROC Curve - {name}")
    plt.legend(loc="lower right", fontsize=9); plt.grid(alpha=0.3)
    _save(path)


def roc_comparison(y, probas, name, path):
    plt.figure(figsize=(7, 7))
    for label, p in probas.items():
        fpr, tpr, _ = roc_curve(y, p)
        plt.plot(fpr, tpr, lw=2, label=f"{label} (AUC={roc_auc_score(y, p):.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", alpha=0.5, label="Random classifier")
    plt.xlabel("1 - Specificity (FPR)"); plt.ylabel("Sensitivity (TPR)")
    plt.title(f"ROC Comparison - {name}")
    plt.legend(loc="lower right", fontsize=9); plt.grid(alpha=0.3)
    _save(path)


def calibration(y, probas, name, n_bins, path, title=None):
    """Reliability curves (quantile bins) for one or more probability vectors."""
    plt.figure(figsize=(7.5, 6))
    for label, p in probas.items():
        pt, pp = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
        plt.plot(pp, pt, "o-", lw=2, markersize=7,
                 label=f"{label} (Brier={brier_score_loss(y, p):.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", alpha=0.6, label="Perfect calibration")
    plt.xlabel("Mean Predicted Probability"); plt.ylabel("Fraction of Positives")
    plt.title(title or f"Calibration Comparison - {name}")
    plt.legend(loc="upper left", fontsize=9); plt.grid(alpha=0.3)
    _save(path)


def barh(labels, values, colors, xlabel, title, path, figsize=(8.5, 6.5)):
    plt.figure(figsize=figsize)
    plt.barh(labels, values, color=colors)
    plt.axvline(0, color="black", lw=0.8)
    plt.xlabel(xlabel); plt.title(title, fontsize=11)
    plt.grid(axis="x", alpha=0.3)
    _save(path)


def bootstrap_hists(boot_by_threshold, default_label, youden_label, name, path):
    """AUC (threshold-free) and Sensitivity/Specificity at Youden."""
    specs = [("AUC", default_label, "Bootstrap AUC Distribution (threshold-independent)"),
             ("Sensitivity", youden_label, "Bootstrap Sensitivity @ Youden"),
             ("Specificity", youden_label, "Bootstrap Specificity @ Youden")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (metric, label, title) in zip(axes, specs):
        vals = boot_by_threshold[label][metric].dropna().values
        ax.set_title(f"{title} - {name}", fontsize=10)
        if len(vals) < 10:
            ax.text(0.5, 0.5, "Distribution\ncollapsed\n(see Wilson CI)", ha="center",
                    va="center", fontsize=14, color="red", transform=ax.transAxes)
            continue
        ax.hist(vals, bins=40, color="steelblue", alpha=0.75, edgecolor="black", linewidth=0.4)
        lo, hi = np.percentile(vals, [2.5, 97.5])
        ax.axvline(lo, color="red", ls="--", lw=1.5, label=f"2.5% = {lo:.3f}")
        ax.axvline(hi, color="red", ls="--", lw=1.5, label=f"97.5% = {hi:.3f}")
        ax.axvline(vals.mean(), color="black", lw=1.5, label=f"Mean = {vals.mean():.3f}")
        ax.set_xlabel(metric); ax.set_ylabel("Frequency")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
    _save(path)


def roc_with_band(y, proba, band, threshold, name, n_iter, path):
    fpr_grid, lo, hi = band
    fpr, tpr, _ = roc_curve(y, proba)
    pred = proba >= threshold
    sens = np.sum(pred & (y == 1)) / np.sum(y == 1)
    fpr_pt = np.sum(pred & (y == 0)) / np.sum(y == 0)
    plt.figure(figsize=(7, 6))
    plt.fill_between(fpr_grid, lo, hi, alpha=0.25, color="steelblue", label="95% Bootstrap CI Band")
    plt.plot(fpr, tpr, color="navy", lw=2, label=f"{name} (AUC = {roc_auc_score(y, proba):.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", alpha=0.6, label="Random classifier")
    plt.scatter(fpr_pt, sens, color="red", s=80, zorder=5, label=f"Youden = {threshold:.3f}")
    plt.xlabel("1 - Specificity (FPR)"); plt.ylabel("Sensitivity (TPR)")
    plt.title(f"ROC with Bootstrap 95% CI - {name} (n_iter={n_iter})")
    plt.legend(loc="lower right", fontsize=9); plt.grid(alpha=0.3)
    _save(path)


def decision_curve(dca_df, threshold, name, path):
    plt.figure(figsize=(8, 5.5))
    plt.plot(dca_df.Threshold, dca_df.NB_Model, "-", lw=2.5, color="navy", label="Model")
    plt.plot(dca_df.Threshold, dca_df.NB_Treat_All, "--", lw=1.8, color="darkorange", label="Treat All")
    plt.plot(dca_df.Threshold, dca_df.NB_Treat_None, "-", lw=1.8, color="gray", label="Treat None")
    plt.axvline(threshold, color="red", ls=":", alpha=0.5, label=f"Youden = {threshold:.3f}")
    plt.xlabel("Threshold Probability (pt)"); plt.ylabel("Net Benefit")
    plt.title(f"Decision Curve Analysis - {name}")
    plt.legend(loc="upper right", fontsize=9); plt.grid(alpha=0.3)
    plt.ylim(bottom=min(dca_df.NB_Treat_All.min() * 1.1, -0.05))
    _save(path)
