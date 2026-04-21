# Census Income Classification & Customer Segmentation

**Author**: Athang Bachhav  
**Client**: JPMC Banking Limited — Retail Business Division  
**Dataset**: U.S. Census Bureau Current Population Surveys, 1994–1995

Predicts whether individuals earn above or below $50,000/year using 40 demographic and employment features, and segments the population into distinct marketing groups. Built on ~200K weighted census records with a 92/8 class split.

## Project Structure

```
JPMC/
├── data/
│   ├── census-bureau.data              # Raw survey data (199,523 rows, no header)
│   ├── census-bureau.columns           # 42 column names (one per line)
│   └── census-bureau-merged.csv        # Merged CSV with headers
├── notebooks/
│   ├── demographic_analysis.ipynb      # EDA notebook (Sections 0–7, 35+ plots)
│   ├── 04_classification.ipynb         # Classification: 4 models, evaluation, SHAP
│   ├── 05_segmentation.ipynb           # Segmentation: K-Means, 5 customer profiles
│   └── 06_report.ipynb                 # 10-page client report (export to PDF)
├── src/
│   ├── config.py                       # Shared constants, paths, column definitions
│   ├── merge_census.py                 # Merges .columns + .data → merged CSV
│   └── preprocessing.py                # 6-step preprocessing pipeline
├── plots/
│   ├── demographic_analysis/           # 35 EDA visualizations (Sections 1–6)
│   ├── classification/                 # 11 model evaluation plots
│   └── segmentation/                   # 5 clustering plots
├── question/
│   └── ML-TakehomeProject.pdf          # Original take-home prompt
├── reports/
│   ├── generate_report.py              # PDF report generator script
│   └── project_report.pdf              # Final 9-page client report
├── README.md
└── requirements.txt
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS/Linux
pip install -r requirements.txt
```

## Execution (in order)

```bash
# 1. Merge raw data (only needed once — already done)
python src/merge_census.py

# 2. Verify preprocessing pipeline
python src/preprocessing.py

# 3. Train and evaluate classification models
python notebooks/04_classification.py

# 4. Build customer segmentation
python notebooks/05_segmentation.py
```

Alternatively, open the `.ipynb` notebooks in Jupyter and run all cells.

## Key Design Decisions

1. **Population scoping** — Removed 47,422 children (23.8%), who cannot earn income and saturate employment features with "Not in universe."
2. **Temporal train/test split** — Train on 1994, test on 1995. Mirrors real deployment and prevents data leakage that random splitting would introduce.
3. **PR-AUC as primary metric** — At 8% positive rate, a naive "predict everyone <$50K" baseline achieves 92% accuracy. PR-AUC directly measures performance on the minority class.
4. **Cost-sensitive learning** — Used class weights and `scale_pos_weight` rather than oversampling (SMOTE), preserving the true data distribution.
5. **"Not in universe" as structural category** — NiU means the question was inapplicable, not that data is missing. Kept as a category where informative, dropped columns with >90% NiU among adults.

## Results

### Classification

| Model | PR-AUC | ROC-AUC | F1 |
|-------|--------|---------|-----|
| **XGBoost** | **0.677** | **0.931** | **0.542** |
| Logistic Regression | 0.625 | 0.926 | 0.480 |
| Random Forest | 0.619 | 0.926 | 0.519 |
| SVM (RBF) | 0.538 | 0.907 | 0.495 |

Targeting the top 10% of population by model score captures 66.7% of all high earners (6.7x lift).

### Segmentation (5 customer groups)

| Segment | Size | P(>$50K) | Marketing Use |
|---------|------|----------|---------------|
| Peak Earners | 4.6% | 33.9% | Premium financial products, wealth management |
| Married Professionals | 34.7% | 15.3% | Family products, mortgages, insurance |
| Mid-Career Clerical | 7.4% | 4.8% | Value-tier offerings, promotions |
| Young Starters | 27.9% | 2.2% | Starter products, loyalty programs |
| Senior & Retired | 25.4% | 1.3% | Retirement products, healthcare |

## References

1. Kohavi, R. & Becker, B. (2000). Census-Income (KDD) Dataset. UCI ML Repository.
2. He, H. & Ma, Y. (2013). *Imbalanced Learning: Foundations, Algorithms, and Applications.* Wiley-IEEE.
3. Linoff, G.S. & Berry, M.J.A. (2011). *Data Mining Techniques for Marketing, Sales, and CRM.* Wiley.
4. Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD*.
5. Lundberg, S.M. & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*.
6. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*.
