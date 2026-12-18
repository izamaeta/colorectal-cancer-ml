"""Write a random dataset with the expected schema, for smoke-testing the pipeline only."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ONE_HOT = {"TANI": 4, "LOKALİZASYON": 3, "TEDAVİ": 4}
N_CT = 5


def make(n, prevalence, seed):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"YAŞ": rng.integers(25, 90, n), "CİNSİYET": rng.integers(0, 2, n)})
    for prefix, k in ONE_HOT.items():
        cat = rng.integers(0, k, n)
        for j in range(k):
            df[f"{prefix}_{j + 1}"] = (cat == j).astype(int)
    for j in range(N_CT):
        df[f"BATIN BT BULGUSU_{j + 1}"] = (rng.random(n) < 0.3).astype(int)
    logit = -2.2 + 0.03 * (df["YAŞ"] - 60) + 1.2 * df["BATIN BT BULGUSU_1"] + rng.normal(0, 1, n)
    p = 1 / (1 + np.exp(-logit))
    y = (p > np.quantile(p, 1 - prevalence)).astype(int)
    df["YAŞ"] = (df["YAŞ"] - df["YAŞ"].mean()) / df["YAŞ"].std()
    df["TÜMÖR"] = y
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/synthetic.csv"))
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--prevalence", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    make(args.n, args.prevalence, args.seed).to_csv(args.out, index=False)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
