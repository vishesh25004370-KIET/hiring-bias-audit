"""
Case Study 5: Bias Audit of a Hiring Algorithm
==============================================
Pipeline
  1. Build a synthetic hiring dataset with historical gender bias baked in
  2. Train a baseline classifier (gender column NOT used as a feature)
  3. Audit with IBM AI Fairness 360: Demographic Parity + Equalized Odds
  4. Mitigate: (a) Reweighing (pre-processing)
               (b) Equalized-Odds post-processing
  5. Compare all models (fairness vs accuracy trade-off)
  6. Explain individual decisions with SHAP

Run:  python bias_audit.py
Outputs go to ./outputs/
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from aif360.algorithms.postprocessing import EqOddsPostprocessing
from aif360.algorithms.preprocessing import Reweighing
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
SEED = 42
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

PROTECTED = "gender"            # 1 = male (privileged), 0 = female (unprivileged)
LABEL = "hired"                 # 1 = hired (favourable outcome)
PRIV = [{PROTECTED: 1}]
UNPRIV = [{PROTECTED: 0}]
FEATURES = ["experience_yrs", "education_level", "test_score",
            "num_projects", "referral", "employment_gap_yrs"]


# ----------------------------------------------------------------------
# 1. DATA
# ----------------------------------------------------------------------
def make_hiring_data(n=6000, seed=SEED):
    """Synthetic hiring data. Past recruiters penalised women directly, and
    two features (referral, employment gaps) act as proxies for gender."""
    rng = np.random.default_rng(seed)
    male = rng.binomial(1, 0.5, n)
    experience = np.clip(rng.normal(5, 3, n), 0, 20)
    education = rng.choice([0, 1, 2, 3], n, p=[0.15, 0.45, 0.30, 0.10])  # HS, BSc, MSc, PhD
    test_score = np.clip(rng.normal(60, 15, n), 0, 100)
    projects = rng.poisson(3, n)
    referral = rng.binomial(1, 0.12 + 0.20 * male)               # proxy: men get more referrals
    gap = rng.poisson(0.2 + 0.9 * (1 - male))                    # proxy: women have more gaps

    logit = (-4.3 + 0.20 * experience + 0.45 * education + 0.035 * test_score
             + 0.15 * projects + 0.9 * referral - 0.55 * gap
             - 0.9 * (1 - male))                                  # direct historical bias
    hired = rng.binomial(1, 1 / (1 + np.exp(-logit)))

    return pd.DataFrame({
        "experience_yrs": experience.round(1), "education_level": education,
        "test_score": test_score.round(1), "num_projects": projects,
        "referral": referral, "employment_gap_yrs": gap,
        PROTECTED: male, LABEL: hired})


def to_bld(df, scores=None, labels=None):
    """pandas -> AIF360 BinaryLabelDataset (optionally replacing labels/scores)."""
    d = df[FEATURES + [PROTECTED, LABEL]].copy()
    if labels is not None:
        d[LABEL] = labels
    bld = BinaryLabelDataset(df=d, label_names=[LABEL],
                             protected_attribute_names=[PROTECTED],
                             favorable_label=1, unfavorable_label=0)
    if scores is not None:
        bld.scores = scores.reshape(-1, 1).astype(float)
    return bld


# ----------------------------------------------------------------------
# 2. METRICS
# ----------------------------------------------------------------------
def audit(true_bld, pred_bld, name):
    """Return the fairness + accuracy metrics for one model."""
    m = ClassificationMetric(true_bld, pred_bld,
                             unprivileged_groups=UNPRIV, privileged_groups=PRIV)
    tpr_diff = m.true_positive_rate(False) - m.true_positive_rate(True)
    fpr_diff = m.false_positive_rate(False) - m.false_positive_rate(True)
    return {
        "Model": name,
        "Accuracy": m.accuracy(),
        # --- Demographic parity ---
        "DP diff (SPD)": m.statistical_parity_difference(),
        "Disparate Impact": m.disparate_impact(),
        # --- Equalized odds = equal TPR AND equal FPR across groups ---
        "TPR diff": tpr_diff,
        "FPR diff": fpr_diff,
        "EqOdds gap (max)": max(abs(tpr_diff), abs(fpr_diff)),
        "Avg Odds diff": m.average_odds_difference(),
    }


def selection_rates(pred_bld):
    m = BinaryLabelDatasetMetric(pred_bld, unprivileged_groups=UNPRIV,
                                 privileged_groups=PRIV)
    return m.base_rate(False), m.base_rate(True)


# ----------------------------------------------------------------------
# 3. MAIN
# ----------------------------------------------------------------------
def main():
    df = make_hiring_data()
    print(f"Dataset: {len(df)} applicants | hire rate {df[LABEL].mean():.1%}")
    print(df.groupby(PROTECTED)[LABEL].agg(["mean", "count"])
            .rename(index={0: "female", 1: "male"}), "\n")

    # 60 / 20 / 20 split: train (fit), val (fit post-processor), test (report)
    train, tmp = train_test_split(df, test_size=0.4, random_state=SEED, stratify=df[[PROTECTED, LABEL]])
    val, test = train_test_split(tmp, test_size=0.5, random_state=SEED, stratify=tmp[[PROTECTED, LABEL]])
    train, val, test = (x.reset_index(drop=True) for x in (train, val, test))

    def make_model():
        return GradientBoostingClassifier(n_estimators=150, max_depth=3,
                                          learning_rate=0.1, random_state=SEED)

    # ---------------- Baseline ----------------
    base = make_model().fit(train[FEATURES], train[LABEL])
    p_val, p_test = base.predict_proba(val[FEATURES])[:, 1], base.predict_proba(test[FEATURES])[:, 1]
    y_val, y_test = (p_val >= 0.5).astype(int), (p_test >= 0.5).astype(int)

    test_true = to_bld(test)
    results = [audit(test_true, to_bld(test, p_test, y_test), "Baseline")]

    # ---------------- (a) Reweighing ----------------
    rw = Reweighing(unprivileged_groups=UNPRIV, privileged_groups=PRIV)
    train_rw = rw.fit_transform(to_bld(train))
    w = train_rw.instance_weights
    rew = make_model().fit(train[FEATURES], train[LABEL], sample_weight=w)
    p_rw = rew.predict_proba(test[FEATURES])[:, 1]
    y_rw = (p_rw >= 0.5).astype(int)
    results.append(audit(test_true, to_bld(test, p_rw, y_rw), "Reweighing"))

    # ---------------- (b) Equalized-odds post-processing ----------------
    post = EqOddsPostprocessing(unprivileged_groups=UNPRIV, privileged_groups=PRIV, seed=SEED)
    post.fit(to_bld(val), to_bld(val, p_val, y_val))
    pp_pred = post.predict(to_bld(test, p_test, y_test))
    results.append(audit(test_true, pp_pred, "Post-processing (EqOdds)"))

    # ---------------- (c) Both combined ----------------
    p_val_rw = rew.predict_proba(val[FEATURES])[:, 1]
    y_val_rw = (p_val_rw >= 0.5).astype(int)
    post2 = EqOddsPostprocessing(unprivileged_groups=UNPRIV, privileged_groups=PRIV, seed=SEED)
    post2.fit(to_bld(val), to_bld(val, p_val_rw, y_val_rw))
    both_pred = post2.predict(to_bld(test, p_rw, y_rw))
    results.append(audit(test_true, both_pred, "Reweighing + Post-proc"))

    res = pd.DataFrame(results).set_index("Model").round(3)
    res.to_csv(f"{OUT}/fairness_results.csv")
    print("=== FAIRNESS AUDIT (test set) ===")
    print(res.T.to_string(), "\n")

    # Selection rates per group
    rates = {}
    for name, pred in [("Baseline", to_bld(test, p_test, y_test)), ("Reweighing", to_bld(test, p_rw, y_rw)),
                       ("Post-processing (EqOdds)", pp_pred), ("Reweighing + Post-proc", both_pred)]:
        f, m_ = selection_rates(pred)
        rates[name] = {"female": f, "male": m_}
    rates = pd.DataFrame(rates).T
    print("=== SELECTION RATE (P[hired]) BY GROUP ===")
    print(rates.round(3).to_string(), "\n")

    # ---------------- Plots ----------------
    plot_fairness(res, rates)

    # ---------------- 4. SHAP ----------------
    explain_with_shap(base, rew, test, p_test, p_rw)
    print(f"\nDone. Figures + CSV saved in ./{OUT}/")


# ----------------------------------------------------------------------
# 4. PLOTS
# ----------------------------------------------------------------------
def plot_fairness(res, rates):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))

    rates.plot.bar(ax=ax[0], color=["#d6604d", "#4393c3"], rot=20)
    ax[0].set_title("Selection rate by gender")
    ax[0].set_ylabel("P(hired)")

    res[["DP diff (SPD)"]].plot.bar(ax=ax[1], color="#7b3294", legend=False, rot=20)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_title("Demographic parity difference (0 = fair)")

    res[["TPR diff", "FPR diff"]].plot.bar(ax=ax[2], rot=20, color=["#1b7837", "#e08214"])
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].set_title("Equalized odds gaps (0 = fair)")

    for a in ax:
        a.set_xlabel("")
    plt.tight_layout()
    plt.savefig(f"{OUT}/fairness_comparison.png", dpi=150)
    plt.close()

    fig, a = plt.subplots(figsize=(6.5, 4))
    res["Accuracy"].plot.bar(ax=a, color="#636363", rot=20)
    a.set_ylim(res["Accuracy"].min() - 0.05, 1)
    a.set_title("Accuracy cost of each mitigation")
    a.set_xlabel("")
    plt.tight_layout()
    plt.savefig(f"{OUT}/accuracy_tradeoff.png", dpi=150)
    plt.close()


# ----------------------------------------------------------------------
# 5. SHAP EXPLANATIONS
# ----------------------------------------------------------------------
def explain_with_shap(base, rew, test, p_base, p_rew):
    X = test[FEATURES]
    exp_base = shap.TreeExplainer(base)
    exp_rew = shap.TreeExplainer(rew)
    sv_base, sv_rew = exp_base(X), exp_rew(X)

    # Global importance (baseline vs reweighed)
    for sv, tag in [(sv_base, "baseline"), (sv_rew, "reweighed")]:
        plt.figure()
        shap.plots.beeswarm(sv, show=False)
        plt.title(f"SHAP global feature impact - {tag}")
        plt.tight_layout()
        plt.savefig(f"{OUT}/shap_summary_{tag}.png", dpi=150)
        plt.close()

    # Do proxies matter more for women? Mean |SHAP| of proxy features by group
    g = test[PROTECTED].values
    proxy_df = pd.DataFrame({
        "female_mean_SHAP": sv_base.values[g == 0].mean(0),
        "male_mean_SHAP": sv_base.values[g == 1].mean(0)}, index=FEATURES).round(3)
    print("=== MEAN SHAP (baseline log-odds) BY GROUP: proxy features push groups apart ===")
    print(proxy_df.to_string(), "\n")
    proxy_df.to_csv(f"{OUT}/shap_group_means_baseline.csv")

    # Individual decision: a REJECTED woman with a near-threshold baseline score
    # (employment gap >= 1 so the proxy-feature story is visible)
    cand = np.where((g == 0) & (p_base < 0.5) & (X["employment_gap_yrs"].values >= 1))[0]
    i = cand[np.argsort(-p_base[cand])[0]]  # strongest rejected female applicant
    print("=== INDIVIDUAL EXPLANATION (rejected female applicant, test idx %d) ===" % i)
    print(X.iloc[i].to_string(), "\n")

    for sv, p, tag in [(sv_base, p_base, "baseline"), (sv_rew, p_rew, "reweighed")]:
        plt.figure()
        shap.plots.waterfall(sv[i], show=False)
        plt.title(f"Applicant #{i} - {tag} model (P(hire)={p[i]:.2f})")
        plt.tight_layout()
        plt.savefig(f"{OUT}/shap_waterfall_{tag}.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(stakeholder_text(sv[i], p[i], tag))

    # Counterfactual sanity check: same person, no employment gap
    X_cf = X.iloc[[i]].copy()
    X_cf["employment_gap_yrs"] = 0
    print(f"Counterfactual: if employment gap were 0, baseline P(hire) "
          f"{p_base[i]:.2f} -> {base.predict_proba(X_cf)[0, 1]:.2f}\n")


def stakeholder_text(sv_row, prob, tag, top_k=3):
    """Plain-language explanation of one decision for HR / candidates."""
    contrib = pd.Series(sv_row.values, index=FEATURES).sort_values()
    neg, pos = contrib[contrib < 0].head(top_k), contrib[contrib > 0].tail(top_k)[::-1]
    lines = [f"[{tag}] Predicted hiring probability: {prob:.0%} "
             f"({'HIRE' if prob >= 0.5 else 'REJECT'})"]
    lines.append("  Factors that helped: " + (", ".join(f"{k} ({v:+.2f})" for k, v in pos.items()) or "none"))
    lines.append("  Factors that hurt:   " + (", ".join(f"{k} ({v:+.2f})" for k, v in neg.items()) or "none"))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
