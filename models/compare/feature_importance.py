"""Cross-model SHAP importance comparison (run after every stage 4)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from crc import config, plots

MODELS = {"rf": "Random Forest", "lr": "Logistic Regression", "lasso": "Lasso"}
TOP_K = 5


def load_importances(out_root):
    imps = {}
    for key, name in MODELS.items():
        path = out_root / key / "stage4" / "shap_importance.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run models/{key}/stage4_explainability.py")
        imps[name] = pd.read_csv(path).set_index("feature").shap_mean_abs
    return pd.DataFrame(imps).fillna(0.0)


def heatmap(df, fmt, cmap, title, cbar, path):
    plt.figure(figsize=(7, 0.45 * len(df) + 1.5))
    plt.imshow(df.values, cmap=cmap, aspect="auto")
    plt.colorbar(label=cbar)
    plt.xticks(range(df.shape[1]), df.columns, rotation=15); plt.yticks(range(len(df)), df.index)
    for (i, j), v in np.ndenumerate(df.values):
        if not np.isnan(v):
            plt.text(j, i, fmt(v), ha="center", va="center", fontsize=9)
    plt.title(title)
    plt.tight_layout(); plt.savefig(path, dpi=plots.DPI); plt.close()


def main():
    args = config.build_parser(__doc__).parse_args()
    out = config.stage_dir(args.out, "compare", "feature_importance")
    imp = load_importances(args.out)

    normalized = imp / imp.sum()
    normalized = normalized.loc[normalized.mean(axis=1).sort_values(ascending=False).index]
    normalized.to_csv(out / "shap_importance_normalized.csv")
    heatmap(normalized, lambda v: f"{v:.2f}", "Blues",
            "Normalized Mean |SHAP| by Model", "Share of total |SHAP|",
            out / "importance_heatmap_normalized.png")

    ranks = imp.rank(ascending=False, method="first")
    top = sorted(set().union(*(ranks.index[ranks[c] <= TOP_K] for c in ranks.columns)),
                 key=lambda f: ranks.loc[f].min())
    top_ranks = ranks.loc[top].where(ranks.loc[top] <= TOP_K)
    heatmap(top_ranks, lambda v: f"{int(v)}", "viridis_r",
            f"Top-{TOP_K} SHAP Rank by Model (blank = outside top {TOP_K})", "Rank",
            out / "top_rank_heatmap.png")

    pair = normalized[["Random Forest", "Logistic Regression"]].head(10).iloc[::-1]
    pos = np.arange(len(pair))
    plt.figure(figsize=(8.5, 6))
    plt.barh(pos - 0.2, pair["Random Forest"], height=0.4, label="Random Forest", color="#2ca02c")
    plt.barh(pos + 0.2, pair["Logistic Regression"], height=0.4, label="Logistic Regression",
             color="#1f77b4")
    plt.yticks(pos, pair.index); plt.xlabel("Share of total |SHAP|")
    plt.title("SHAP Importance: Random Forest vs Logistic Regression")
    plt.legend(); plt.grid(axis="x", alpha=0.3)
    plt.tight_layout(); plt.savefig(out / "rf_vs_lr.png", dpi=plots.DPI); plt.close()


if __name__ == "__main__":
    main()
