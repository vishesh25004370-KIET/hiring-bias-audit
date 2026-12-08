# Bias Audit of a Hiring Algorithm

**Course:** MLE – Case Study 5  
**Tools:** IBM AI Fairness 360 (AIF360), SHAP, scikit-learn

Audits a hiring classifier for gender bias, measures **Demographic Parity** and **Equalized Odds**, mitigates the bias with **Reweighing** (pre-processing) and **Equalized-Odds post-processing**, and explains individual decisions with **SHAP**.

---

## 1. Problem & Data

A hiring model trained on historical decisions will copy the bias in those decisions. I generate a synthetic applicant dataset (6,000 rows) that mimics this:

| Feature | Notes |
|---|---|
| `experience_yrs`, `education_level`, `test_score`, `num_projects` | Legitimate, gender-independent |
| `referral` | **Proxy**: men receive more referrals |
| `employment_gap_yrs` | **Proxy**: women have more career gaps |
| `gender` | **Protected attribute** (1 = male, privileged; 0 = female, unprivileged). *Not* given to the model |
| `hired` | Label (1 = favourable). Historical decisions include a direct penalty on women |

Why synthetic: the bias is known and controlled, so the audit can be verified, and the project runs offline with no dataset download. The same pipeline works on Adult/German Credit by swapping `make_hiring_data()`.

Split: 60% train / 20% validation (fits the post-processor) / 20% test (all reported numbers).

## 2. Method

1. **Baseline**: Gradient Boosting classifier, gender column **excluded** (fairness through unawareness).
2. **Audit** with AIF360 `ClassificationMetric`:
   - **Demographic Parity**: Statistical Parity Difference `P(ŷ=1|F) − P(ŷ=1|M)` (ideal 0) and Disparate Impact ratio (ideal 1, legal rule of thumb ≥ 0.8).
   - **Equalized Odds**: TPR gap and FPR gap between groups (both ideal 0). Reported as the max of the two, plus Average Odds Difference.
3. **Mitigation**
   - **Reweighing** (pre-processing): reweights training rows so label and gender are statistically independent; model retrained with `sample_weight`.
   - **EqOddsPostprocessing**: adjusts predicted labels per group (fit on validation set) to equalise TPR/FPR.
   - Both combined.
4. **SHAP** (`TreeExplainer`): global feature impact, group-wise mean SHAP, and a per-applicant waterfall + plain-language explanation + counterfactual.

## 3. Results (test set)

| Metric | Baseline | Reweighing | Post-processing | Reweigh + Post |
|---|---|---|---|---|
| Accuracy | 0.708 | 0.713 | 0.649 | 0.683 |
| Statistical Parity Diff (→0) | −0.176 | −0.133 | −0.044 | −0.068 |
| Disparate Impact (→1) | 0.550 | 0.612 | 0.886 | 0.803 |
| TPR diff (→0) | −0.123 | −0.063 | −0.087 | −0.048 |
| FPR diff (→0) | −0.065 | −0.027 | +0.094 | +0.054 |
| Equalized-odds gap (max) | 0.123 | 0.063 | 0.094 | 0.054 |
| Average Odds diff (→0) | −0.094 | −0.045 | 0.004 | 0.003 |

Selection rate (P[hired]): female 21.5% vs male 39.1% at baseline → 34.6% vs 39.1% after post-processing.

(Exact figures come from `outputs/fairness_results.csv`; seeds are fixed so reruns reproduce them.)

### Key findings
- **Baseline is biased even without the gender column.** Disparate Impact is 0.55, well below the 0.8 threshold. SHAP shows why: `employment_gap_yrs` and `referral` act as **proxies** (mean SHAP ≈ −0.33 for women vs +0.39 for men on gaps).
- **Reweighing** roughly halves the equalized-odds gap with *no accuracy loss*, but demographic parity only improves partly.
- **Post-processing** gives the best demographic parity / average-odds balance but costs ~6 points of accuracy.
- **Combining both** gives the smallest equalized-odds gap (0.054) with a moderate accuracy cost.
- **Trade-off:** demographic parity and equalized odds are different definitions and generally cannot both be satisfied perfectly when base rates differ between groups. Post-processing here lowers the TPR gap and the SPD but swaps a small negative FPR gap for a small positive one.

### SHAP: individual decision (stakeholder explanation)
For a rejected female applicant (49% hire probability), the strongest negatives were `test_score` and `employment_gap_yrs`. A counterfactual with no employment gap raises her score from 0.49 to 0.58, which flips the decision. A candidate's career break should not outweigh her qualifications, so this is flagged to HR as proxy discrimination. After reweighing, the gap's penalty shrinks (−0.29 → −0.17).

Figures are in `outputs/`:
- `fairness_comparison.png`, `accuracy_tradeoff.png`
- `shap_summary_baseline.png`, `shap_summary_reweighed.png`
- `shap_waterfall_baseline.png`, `shap_waterfall_reweighed.png`

## 4. How to run

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python bias_audit.py
```

AIF360 may print warnings about optional modules (TensorFlow, fairlearn); they are not needed here.

## 5. Limitations
- Synthetic data: results show the method, not real-world hiring rates.
- Single protected attribute (binary gender); intersectional bias is not examined.
- Post-processing treats people in the same group probabilistically, which raises individual-fairness concerns and may be legally contested in some settings.
- Fairness metrics were not tuned jointly with hyperparameters.

## 6. Project structure
```
bias_audit.py        # full pipeline
requirements.txt
outputs/             # figures + CSV results
README.md
```
