"""Analysis of the no-context vs tutorial comparison.

Run with ``python scripts/analyze.py``. Reads ``results/responses/*.jsonl``
for the models listed in ``config.yaml`` and writes tables to
``results/analysis`` and figures to ``results/figures``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import metrics as M
from . import response_path

LETTERS = ["A", "B", "C", "D"]
METRICS = ["accuracy", "auroc", "ece", "brier", "nll"]   # computed per model
# Outcomes compared across models (Holm family). Brier score is the single measure of
# confidence quality: ECE binning is unstable with 100 items and NLL is unbounded.
PRIMARY = ["accuracy", "auroc", "brier"]
HIGHER_IS_BETTER = {"accuracy": True, "auroc": True, "ece": False, "brier": False, "nll": False}
LABEL = {"accuracy": "Accuracy", "auroc": "AUROC", "ece": "ECE",
         "brier": "Brier score", "nll": "NLL"}


# -------------------------------------------------------------------- data
def load_responses(cfg: dict, results_dir: Path) -> pd.DataFrame:
    rows = []
    for m in cfg["models"]:
        p = response_path(results_dir, m["hf_id"])
        if not p.exists():
            raise FileNotFoundError(f"missing responses for {m['hf_id']}: {p}")
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            probs = [r["probs"][L] for L in LETTERS]
            rows.append({
                "model": m["name"], "family": m["family"], "params_b": m["params_b"],
                "condition": r["condition"], "qid": r["qid"], "category": r["category"],
                "correct": int(r["is_correct"]), "conf": float(r["p_pred"]),
                "key": LETTERS.index(r["correct_letter"]),
                "pred": LETTERS.index(r["pred_letter"]),
                **{f"p_{L}": v for L, v in zip(LETTERS, probs)},
            })
    df = pd.DataFrame(rows)
    n = df.groupby(["model", "condition"]).qid.nunique()
    if n.nunique() != 1:
        raise ValueError(f"unequal item counts per model/condition:\n{n}")
    return df


def _arrays(sub: pd.DataFrame):
    sub = sub.sort_values("qid")
    probs = sub[[f"p_{L}" for L in LETTERS]].to_numpy()
    return (sub.correct.to_numpy(), sub.conf.to_numpy(), probs, sub.key.to_numpy())


def _metric_values(correct, conf, probs, key) -> dict:
    from sklearn.metrics import roc_auc_score
    return {
        "accuracy": correct.mean(),
        "auroc": roc_auc_score(correct, conf) if 0 < correct.sum() < len(correct) else np.nan,
        "ece": M.ece(correct, conf),
        "brier": M.brier(probs, key),
        "nll": M.nll(probs, key),
    }


# ---------------------------------------------------------- per model
def per_model(df: pd.DataFrame, n_boot: int = 5000) -> pd.DataFrame:
    out = []
    for (model, family, params), sm in df.groupby(["model", "family", "params_b"], sort=False):
        a = _arrays(sm[sm.condition == "no_context"])
        b = _arrays(sm[sm.condition == "tutorial"])
        row = {"model": model, "family": family, "params_b": params, "n_items": len(a[0])}
        for tag, arr in (("ctx0", a), ("ctx1", b)):
            c, s, p, k = arr
            v = _metric_values(*arr)
            row[f"accuracy_{tag}"] = v["accuracy"]
            row[f"accuracy_{tag}_lo"], row[f"accuracy_{tag}_hi"] = M.wilson_ci(int(c.sum()), len(c))
            auc, lo, hi = M.auroc_delong(c, s)
            row[f"auroc_{tag}"], row[f"auroc_{tag}_lo"], row[f"auroc_{tag}_hi"] = auc, lo, hi
            row[f"ece_{tag}"] = v["ece"]
            row[f"ece_{tag}_lo"], row[f"ece_{tag}_hi"] = M.bootstrap_ci(M.ece, c, s, n_boot=n_boot, seed=1)
            row[f"brier_{tag}"], row[f"nll_{tag}"] = v["brier"], v["nll"]

        # paired differences (tutorial - no context), items resampled jointly
        rng = np.random.default_rng(7)
        n = len(a[0])
        boots = {m: [] for m in METRICS}
        for _ in range(n_boot):
            i = rng.integers(0, n, n)
            va = _metric_values(*(x[i] for x in a))
            vb = _metric_values(*(x[i] for x in b))
            for m in METRICS:
                boots[m].append(vb[m] - va[m])
        for m in METRICS:
            row[f"d_{m}"] = row[f"{m}_ctx1"] - row[f"{m}_ctx0"]
            arr = np.asarray(boots[m])
            arr = arr[~np.isnan(arr)]
            row[f"d_{m}_lo"], row[f"d_{m}_hi"] = np.percentile(arr, [2.5, 97.5])

        # exact McNemar on the paired correctness
        b01 = int(((a[0] == 1) & (b[0] == 0)).sum())
        b10 = int(((a[0] == 0) & (b[0] == 1)).sum())
        row["mcnemar_lost"], row["mcnemar_gained"] = b01, b10
        row["mcnemar_p"] = (stats.binomtest(b10, b01 + b10).pvalue if b01 + b10 else 1.0)
        out.append(row)
    return pd.DataFrame(out)


# ------------------------------------------------------------- pooled
def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def hodges_lehmann_ci(d, alpha=0.05):
    """Hodges-Lehmann pseudo-median of paired differences with the exact
    Wilcoxon-based confidence interval (via Walsh averages)."""
    d = np.sort(np.asarray(d, float))
    n = len(d)
    walsh = np.sort([(d[i] + d[j]) / 2 for i in range(n) for j in range(i, n)])
    # k = number of signed-rank values t with P(T <= t) <= alpha/2; the CI is
    # [W_(k), W_(N-k+1)] in 1-based order statistics of the Walsh averages
    cdf = np.cumsum(_signed_rank_null(n))
    k = int(np.searchsorted(cdf, alpha / 2, side="right"))
    return np.median(walsh), walsh[k - 1], walsh[len(walsh) - k]


def _signed_rank_null(n):
    """Exact null distribution of the Wilcoxon signed-rank statistic."""
    counts = np.zeros(n * (n + 1) // 2 + 1)
    counts[0] = 1
    for r in range(1, n + 1):
        counts[r:] = counts[r:] + counts[:-r].copy()
    return counts / counts.sum()


def crossed_bootstrap(df: pd.DataFrame, n_boot: int = 2000, seed: int = 11) -> dict:
    """95% CI for the mean (over models) paired difference of every metric,
    resampling models and items independently (two-way crossed bootstrap) so
    that both sources of variation are reflected."""
    rng = np.random.default_rng(seed)
    models = list(df.model.unique())
    n_items = df.qid.nunique()
    cache = {m: (_arrays(df[(df.model == m) & (df.condition == "no_context")]),
                 _arrays(df[(df.model == m) & (df.condition == "tutorial")])) for m in models}
    vals = {m: [] for m in PRIMARY}
    for _ in range(n_boot):
        it = rng.integers(0, n_items, n_items)
        per_model = {}
        for m in models:  # each model's difference on this item draw
            a, b = cache[m]
            va = _metric_values(*(x[it] for x in a))
            vb = _metric_values(*(x[it] for x in b))
            per_model[m] = {k: vb[k] - va[k] for k in PRIMARY}
        ms = rng.choice(len(models), len(models), replace=True)
        for k in PRIMARY:
            vals[k].append(np.nanmean([per_model[models[j]][k] for j in ms]))
    return {k: tuple(np.percentile(v, [2.5, 97.5])) for k, v in vals.items()}


def pooled(pm: pd.DataFrame, df: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    rows = []
    cb = crossed_bootstrap(df, n_boot=n_boot)
    for m in PRIMARY:
        d = pm[f"d_{m}"].to_numpy()
        improved = (d > 0) if HIGHER_IS_BETTER[m] else (d < 0)
        # exact null distribution when the differences have no ties or zeros;
        # otherwise the normal approximation with tie-corrected variance
        dr = np.round(d, 10)
        exact = len(d) <= 50 and len(np.unique(dr)) == len(dr) and not (dr == 0).any()
        w = stats.wilcoxon(d, alternative="two-sided", method="exact" if exact else "approx")
        hl, hl_lo, hl_hi = hodges_lehmann_ci(d)
        lo, hi = cb[m]
        rows.append({
            "metric": m, "n_models": len(d),
            "no_context": pm[f"{m}_ctx0"].mean(), "tutorial": pm[f"{m}_ctx1"].mean(),
            "mean_diff": d.mean(), "boot2way_lo": lo, "boot2way_hi": hi,
            "median_diff": np.median(d), "hl_diff": hl, "hl_lo": hl_lo, "hl_hi": hl_hi,
            "sd_diff": d.std(ddof=1), "dz": d.mean() / d.std(ddof=1),
            "n_improved": int(improved.sum()), "wilcoxon_method": "exact" if exact else "normal approx.",
            "p_wilcoxon": w.pvalue,
        })
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p_wilcoxon)
    return out


# ------------------------------------------------------- sensitivity
def wilcoxon_mde(n: int, alpha: float, power: float = 0.80, n_sim: int = 4000, seed: int = 3) -> float:
    """Smallest standardized paired effect (d_z) detectable by a two-sided
    exact Wilcoxon signed-rank test with n pairs, normal differences."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_sim, n))
    lo, hi = 0.0, 3.0
    for _ in range(25):
        mid = (lo + hi) / 2
        p = np.array([stats.wilcoxon(r + mid, method="exact").pvalue for r in z])
        if (p < alpha).mean() >= power:
            hi = mid
        else:
            lo = mid
    return hi


def sensitivity(pool: pd.DataFrame, n_models: int, n_metrics: int) -> pd.DataFrame:
    """Minimal detectable effect at 80% power for the model-level test, at the
    nominal alpha and at the strictest Holm threshold (alpha / n_metrics)."""
    mde_nom = wilcoxon_mde(n_models, 0.05)
    mde_holm = wilcoxon_mde(n_models, 0.05 / n_metrics)
    rows = []
    for _, r in pool.iterrows():
        rows.append({
            "metric": r.metric, "observed_dz": r.dz, "sd_diff": r.sd_diff,
            "mde_dz_alpha05": mde_nom, "mde_raw_alpha05": mde_nom * r.sd_diff,
            "mde_dz_holm": mde_holm, "mde_raw_holm": mde_holm * r.sd_diff,
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------- item level
def item_level_glmm(df: pd.DataFrame) -> pd.DataFrame:
    """Logistic mixed model: correct ~ condition + (1|model) + (1|item),
    fitted by variational Bayes (statsmodels BinomialBayesMixedGLM), with a
    fixed-effects logistic model (model and item dummies, SEs clustered by
    item) as a frequentist check."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    d = df.assign(tutorial=(df.condition == "tutorial").astype(int))
    glmm = BinomialBayesMixedGLM.from_formula(
        "correct ~ tutorial", {"model": "0 + C(model)", "item": "0 + C(qid)"}, d).fit_vb()
    i = list(glmm.model.exog_names).index("tutorial")
    b, se = glmm.fe_mean[i], glmm.fe_sd[i]

    fe = smf.glm("correct ~ tutorial + C(model) + C(qid)", d,
                 family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d.qid)[0]})
    b2, ci2 = fe.params["tutorial"], fe.conf_int().loc["tutorial"]
    return pd.DataFrame([
        {"model": "GLMM (VB), crossed random intercepts model + item",
         "log_or": b, "or": np.exp(b), "or_lo": np.exp(b - 1.96 * se), "or_hi": np.exp(b + 1.96 * se),
         "p": 2 * stats.norm.sf(abs(b / se))},
        {"model": "Fixed-effects logistic, item-clustered SE",
         "log_or": b2, "or": np.exp(b2), "or_lo": np.exp(ci2[0]), "or_hi": np.exp(ci2[1]),
         "p": fe.pvalues["tutorial"]},
    ])


def by_category(df: pd.DataFrame) -> pd.DataFrame:
    g = (df.groupby(["category", "condition", "model"]).correct.mean()
           .unstack("condition").assign(diff=lambda x: x.tutorial - x.no_context))
    return (g.groupby("category")
             .agg(no_context=("no_context", "mean"), tutorial=("tutorial", "mean"),
                  mean_diff=("diff", "mean"), n_models_improved=("diff", lambda s: int((s > 0).sum())))
             .reset_index())
