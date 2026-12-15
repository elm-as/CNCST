<div align="center">

# CNCST - Concrete Strength: Mix-Grouped Validation, Monotone Gradient Boosting and Age Extrapolation
### 1,030 Specimens from 428 Mixes, Abrams Law vs Ridge vs LightGBM vs Monotone LightGBM, Row Folds vs Mix-Grouped Folds, Late-Age Holdout

<br/>

![Data](https://img.shields.io/badge/Data-UCI%20Concrete%20Strength-1E293B?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Models](https://img.shields.io/badge/Models-Abrams%20%7C%20Ridge%20%7C%20LightGBM-0F766E?style=flat-square)
![RMSE](https://img.shields.io/badge/Grouped%20RMSE-5.16%20MPa-B45309?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

<br/>

**How strong will a concrete mix be, and can a model trust its own answer for a mix it has never seen? The usual benchmark shuffles specimens, so the same mix tested at 7, 28 and 90 days lands on both sides of the split. This project groups specimens by mix, forces strength to rise with age, and tests what happens when a model trained on early tests must predict late strength.**

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>428</h2><sub>distinct mixes behind 1,030 specimens</sub></td>
<td align="center"><h2>4.10 → 5.16</h2><sub>LightGBM RMSE (MPa), row folds vs mix-grouped folds</sub></td>
<td align="center"><h2>0.90</h2><sub>R² on unseen mixes</sub></td>
<td align="center"><h2>-13 MPa</h2><sub>bias at 56-365 days when trained on ≤ 28 days</sub></td>
<td align="center"><h2>0</h2><sub>strength drops with age, monotone model</sub></td>
</tr>
</table>

---

## Table of Contents

1. [Problem & Protocol](#problem--protocol)
2. [Key Contributions](#key-contributions)
3. [Tech Stack](#tech-stack)
4. [System Architecture](#system-architecture)
5. [Data Dictionary & Audit](#data-dictionary--audit)
6. [Models & Hyperparameters](#models--hyperparameters)
7. [Mathematical Formulation](#mathematical-formulation)
8. [Results](#results)
9. [Visual Evidence](#visual-evidence)
10. [Quickstart & Reproduction](#quickstart--reproduction)
11. [Project Structure](#project-structure)
12. [Scientific Conclusion](#scientific-conclusion)
13. [Roadmap](#roadmap)
14. [Author](#author)

---

## Problem & Protocol

The **UCI Concrete Compressive Strength** dataset (id 165, Yeh, 1998) lists 1,030 laboratory specimens: seven quantities per cubic metre (cement, blast-furnace slag, fly ash, water, superplasticizer, coarse and fine aggregate), the age at test (1 to 365 days) and the measured compressive strength (MPa).

- **Audit first.** Identify mixes: specimens with the same seven quantities are the same recipe, whatever their age.
- **Two protocols.** Shuffled 5-fold over specimens vs 5-fold grouped by mix, each repeated 5 times.
- **Four models.** Abrams law (log strength linear in the water-cement ratio and log age), ridge on raw quantities plus engineering ratios, LightGBM, and LightGBM with monotone constraints (stronger with more cement and more age, weaker with more water).
- **Late-age holdout.** Train on specimens up to 28 days from mixes never tested later; predict every specimen of 56 days or more.
- **Physical sanity.** Trace predicted strength from 1 to 365 days for the median mix.

---

## Key Contributions

| Component | Implementation | Impact |
|---|---|---|
| **Mix Audit** | Group key on the seven quantities | 784 specimens share their mix with another row; 182 mixes are tested at several ages |
| **Grouped Validation** | `GroupKFold` on shuffled mix ids, 5 repeats | LightGBM RMSE rises 26% (4.10 → 5.16 MPa) once a mix cannot be memorized |
| **Engineering Ratios** | Water-cement, water-binder, binder, log age | Gives the linear model a fair chance (R² 0.82) |
| **Monotone Constraints** | LightGBM `monotone_constraints` | Removes every age reversal for 0.16 MPa of RMSE |
| **Late-Age Holdout** | Train ≤ 28 days, test ≥ 56 days | Trees stop at the oldest age they saw: 13 MPa too low |

---

## Tech Stack

| Layer | Tools |
|---|---|
| **Language & Shell** | Python 3.10+, PowerShell (`run.ps1`) |
| **Data** | `pandas`, `numpy` |
| **Models** | `scikit-learn` (`LinearRegression`, `Ridge`, `TransformedTargetRegressor`, `KFold`, `GroupKFold`), `lightgbm` |
| **Visualization** | `matplotlib` (300 DPI PNG) |
| **Notebook** | `jupyter`, `nbconvert` |
| **Testing** | `pytest` (11 tests: schema, mix ids, ratio features, metrics, grouped splits, monotone curve, `ELMAS.md` AST audit) |

---

## System Architecture

```mermaid
flowchart LR
    A["concrete.csv (1,030 specimens)"] --> B["Audit: 428 mixes, replicates, ages"]
    B --> C["Features: quantities, ratios, log age"]
    C --> D["Abrams law"]
    C --> E["Ridge"]
    C --> F["LightGBM"]
    C --> G["Monotone LightGBM"]
    D --> H["Row folds vs mix-grouped folds, 5 repeats"]
    E --> H
    F --> H
    G --> H
    H --> I["RMSE, MAE, R²"]
    C --> J["Late-age holdout: train ≤ 28 d, test ≥ 56 d"]
    C --> K["Age curve of the median mix"]

    style B fill:#FEF3C7,stroke:#B45309,color:#0F172A
    style G fill:#CCFBF1,stroke:#0F766E,color:#0F172A
    style J fill:#FEE2E2,stroke:#B91C1C,color:#0F172A
```

---

## Data Dictionary & Audit

| Column | Unit |
|---|---|
| `cement`, `slag`, `fly_ash`, `water`, `superplasticizer`, `coarse_agg`, `fine_agg` | kg per m³ of mix |
| `age_days` | days (1 to 365) |
| `strength_mpa` | compressive strength, MPa (target) |

| Check | Count | Action |
|---|---:|---|
| Specimens | 1,030 | kept |
| Distinct mixes | 428 | used as CV groups |
| Exact duplicate rows | 25 | kept as replicates, same group |
| Specimens sharing their mix with another row | 784 | grouped |
| Mixes tested at 2 ages or more | 182 | grouped |
| Specimens tested at 28 days | 425 | reference age |
| Specimens older than 90 days | 136 | kept, sparse |

---

## Models & Hyperparameters

| Model | Settings |
|---|---|
| Abrams law | OLS on `log(strength) ~ w/c + log(age)` |
| Ridge | Standardized quantities, ratios and log age, `alpha = 1` |
| LightGBM | 600 trees, learning rate 0.03, 15 leaves, min 10 rows per leaf, 80% subsampling |
| Monotone LightGBM | Same, increasing in cement, age and log age, decreasing in water, w/c and w/b |

---

## Mathematical Formulation

Abrams law with an age term:

$$\log f_c = \beta_0 + \beta_1 \frac{w}{c} + \beta_2 \log t$$

Monotone boosting constrains every tree so that $\partial \hat f_c / \partial t \ge 0$, $\partial \hat f_c / \partial c \ge 0$ and $\partial \hat f_c / \partial w \le 0$ hold for the whole ensemble.

Grouped validation: for mix $m(i)$ of specimen $i$, folds satisfy $m(\text{train}) \cap m(\text{test}) = \emptyset$.

---

## Results

Mean over 5 repeats of 5-fold (standard deviation ≤ 0.22 MPa):

| Model | RMSE rows | RMSE grouped | MAE grouped | R² grouped |
|---|---:|---:|---:|---:|
| Abrams law | 11.98 | 12.04 | 9.18 | 0.480 |
| Ridge | 6.98 | 7.10 | 5.55 | 0.819 |
| LightGBM | **4.10** | **5.16** | **3.61** | **0.904** |
| Monotone LightGBM | 4.28 | 5.31 | 3.70 | 0.899 |

Late-age holdout (train ≤ 28 days on other mixes, test ≥ 56 days):

| Model | RMSE | Mean bias |
|---|---:|---:|
| Abrams law | 41.5 | +27.4 |
| Ridge | 31.8 | +18.6 |
| LightGBM | **15.0** | -13.1 |
| Monotone LightGBM | 15.5 | -13.5 |

- **Row folds flatter flexible models only.** Linear models barely move (+0.1 MPa); LightGBM loses 1.05 MPa because it had been recognizing mixes.
- **Abrams law alone explains half the variance.** Water-cement ratio and age matter, but slag, fly ash and superplasticizer change the curve.
- **Monotone constraints are almost free.** The unconstrained model lets the median mix lose strength at 4 points of its age curve; the constrained one never does.
- **Nobody extrapolates well in age.** Log-linear models overshoot, trees freeze at their last age. Late strength needs late tests.

---

## Visual Evidence

<p align="center"><img src="images/cncst_rmse_by_protocol.png" width="80%"/></p>
<p align="center"><img src="images/cncst_late_age_error.png" width="80%"/></p>
<p align="center"><img src="images/cncst_age_curves.png" width="80%"/></p>

---

## Quickstart & Reproduction

```powershell
pip install -r requirements.txt
.\run.ps1                       # or: python main.py
python -m pytest -q             # 11 tests
jupyter notebook notebooks/cncst_concrete_strength_study.ipynb
```

The raw file is included in `data/raw/` (UCI `Concrete_Data.xls` saved as CSV, CC BY 4.0).

---

## Project Structure

```text
CNCST/
├── main.py
├── data/raw/concrete.csv
├── src/
│   ├── core/                                # frozen config, contracts
│   ├── ingestion/concrete_loader.py         # schema, mix ids, audit
│   ├── features/mix_features.py             # ratios, log age, Abrams design
│   ├── modeling/strength_models.py          # 4 models, row and grouped folds, late-age holdout, age curves
│   ├── evaluation/strength_evaluation.py    # RMSE, MAE, R², bias
│   └── visualization/cncst_static_figures.py
├── notebooks/cncst_concrete_strength_study.ipynb
├── tests/
└── images/
```

---

## Scientific Conclusion

On genuinely new mixes, gradient boosting predicts compressive strength within 5.2 MPa RMSE (R² 0.90), about 1 MPa worse than the shuffled benchmark suggests. Monotone constraints keep the model physically consistent at almost no cost. The weak point is age: a model trained on early tests underestimates late strength by 13 MPa, so a lab cannot skip the 56- or 90-day test on the strength of this model.

---

## Roadmap

- Gaussian-process or quantile model for a prediction interval per mix.
- Hybrid model: boosting on the 28-day strength, plus a fitted maturity curve for later ages.
- Inverse design: cheapest mix that reaches a target strength under monotone constraints.

---

## Author

**elm-as** · ElmasCore, "From Data to Systems" · part of the [DataScience hub](https://github.com/elm-as/DataScience)

Data: Yeh, I-C. (1998). *Modeling of strength of high-performance concrete using artificial neural networks*. Cement and Concrete Research 28(12). UCI Machine Learning Repository, Concrete Compressive Strength (id 165), CC BY 4.0.
