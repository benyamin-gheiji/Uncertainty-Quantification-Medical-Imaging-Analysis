"""Recompute every number and figure reported for the LLM evaluation.

    python scripts/analyze.py [--results results] [--n-boot 5000]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uqmia_eval import ROOT, load_config  # noqa: E402
from uqmia_eval import analysis as A  # noqa: E402
from uqmia_eval import figures as F  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    cfg = load_config()
    res = Path(args.results)
    out, figs = res / "analysis", res / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    df = A.load_responses(cfg, res)
    print(f"{df.model.nunique()} models x {df.qid.nunique()} items x {df.condition.nunique()} conditions")

    pm = A.per_model(df, n_boot=args.n_boot)
    pool = A.pooled(pm, df, n_boot=max(1000, args.n_boot // 5))
    sens = A.sensitivity(pool, n_models=len(pm), n_metrics=len(A.PRIMARY))
    glmm = A.item_level_glmm(df)
    cat = A.by_category(df)

    pm.to_csv(out / "per_model.csv", index=False)
    pool.to_csv(out / "pooled.csv", index=False)
    sens.to_csv(out / "sensitivity.csv", index=False)
    glmm.to_csv(out / "item_level_model.csv", index=False)
    cat.to_csv(out / "by_category.csv", index=False)

    F.slopes(pm, pool, figs / "paired_slopes.png")

    import pandas as pd
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.precision", 4):
        print("\nPOOLED\n", pool)
        print("\nSENSITIVITY\n", sens)
        print("\nITEM-LEVEL\n", glmm)
        print("\nBY CATEGORY\n", cat)
    print(f"\nwrote {out} and {figs}")


if __name__ == "__main__":
    main()
