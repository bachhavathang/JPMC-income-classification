"""
generate_report.py
------------------
Builds the project report PDF using fpdf2 with exact content,
embedded plots (side-by-side for research paper aesthetic), 
and professional formatting. Guaranteed under 10 pages.

Usage (from project root):
    python reports/generate_report.py
"""

import os
from pathlib import Path
from fpdf import FPDF

PROJECT = Path(__file__).resolve().parent.parent
PLOTS = PROJECT / "plots"
OUT = PROJECT / "reports" / "project_report.pdf"

# ── Helpers ───────────────────────────────────────────────────────────────

def _s(text: str) -> str:
    """Sanitise Unicode chars that latin-1 core fonts cannot render."""
    replacements = {
        "\u2014": "--", "\u2013": "-", "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"', "\u2022": "-", "\u2026": "...",
        "\u00a0": " ", "\u2265": ">=", "\u2264": "<=", "\u00d7": "x",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", errors="replace").decode("latin-1")


class ReportPDF(FPDF):

    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(120, 120, 120)
            self.cell(0, 4, "JPMC Banking Limited -- Census Income Classification & Market Segmentation Analysis", align="C")
            self.ln(6)
            self.set_text_color(0, 0, 0)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")
        self.set_text_color(0, 0, 0)

    # --- convenience writers ---

    def heading(self, text, size=14):
        self.ln(4)
        self.set_font("Helvetica", "B", size)
        self.multi_cell(0, 7, _s(text))
        self.ln(2)

    def subheading(self, text, size=12):
        self.ln(2)
        self.set_font("Helvetica", "B", size)
        self.multi_cell(0, 6, _s(text))
        self.ln(1)

    def body(self, text, size=11):
        self.set_font("Helvetica", "", size)
        self.multi_cell(0, 5, _s(text))
        self.ln(2)

    def body_bold(self, text, size=11):
        self.set_font("Helvetica", "B", size)
        self.multi_cell(0, 5, _s(text))
        self.ln(1)

    def bullet(self, text, size=11):
        self.set_font("Helvetica", "", size)
        self.multi_cell(0, 5, _s("  - " + text))
        self.ln(1)

    def embed(self, rel_path, w=120):
        """Embeds a single image centered."""
        p = PLOTS / rel_path
        if not p.exists():
            self.body(f"[Image not found: {rel_path}]")
            return
        if self.get_y() > self.h - 70:
            self.add_page()
        x = self.l_margin + (self.w - self.l_margin - self.r_margin - w) / 2
        self.image(str(p), x=x, w=w)
        self.ln(4)

    def embed_pair(self, rel_path1, rel_path2, w=85):
        """Embeds two images side-by-side (Research Paper style)."""
        p1 = PLOTS / rel_path1
        p2 = PLOTS / rel_path2
        
        if not p1.exists():
            self.body(f"[Image not found: {rel_path1}]")
            return
        if not p2.exists():
            self.body(f"[Image not found: {rel_path2}]")
            return
            
        # Ensure enough vertical space for the images
        if self.get_y() > self.h - 80:
            self.add_page()
            
        y_start = self.get_y()
        
        # Calculate X positions for left and right columns
        usable_w = self.w - self.l_margin - self.r_margin
        gap = usable_w - (w * 2)
        
        x1 = self.l_margin
        x2 = self.l_margin + w + gap
        
        self.image(str(p1), x=x1, y=y_start, w=w)
        self.image(str(p2), x=x2, y=y_start, w=w)
        
        # Advance the Y cursor based on estimated image height (assuming ~4:3 aspect ratio) + padding
        estimated_h = w * 0.75
        self.set_y(y_start + estimated_h + 8)


    def table(self, headers, rows, col_widths=None):
        usable = self.w - self.l_margin - self.r_margin
        n = len(headers)
        if col_widths is None:
            col_widths = [usable / n] * n

        self.set_font("Helvetica", "B", 9)
        self.set_fill_color(46, 134, 171)
        self.set_text_color(255, 255, 255)
        for i, h in enumerate(headers):
            self.cell(col_widths[i], 6, _s(h), border=1, fill=True, align="C")
        self.ln()
        self.set_text_color(0, 0, 0)

        self.set_font("Helvetica", "", 9)
        for r_idx, row in enumerate(rows):
            if r_idx % 2 == 0:
                self.set_fill_color(240, 240, 240)
            else:
                self.set_fill_color(255, 255, 255)
            for j, cell in enumerate(row):
                self.cell(col_widths[j], 5.5, _s(cell), border=1, fill=True)
            self.ln()
        self.ln(3)


# ── Build PDF ─────────────────────────────────────────────────────────────

def build():
    pdf = ReportPDF(orientation="P", unit="mm", format="Letter")
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.set_margins(20, 20, 20)

    # ================================================================
    # PAGE 1 -- EXECUTIVE SUMMARY
    # ================================================================
    pdf.add_page()
    pdf.ln(15)
    pdf.set_font("Helvetica", "B", 22)
    pdf.multi_cell(0, 10, _s("Census Income Classification\n& Market Segmentation Analysis"), align="C")
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 13)
    pdf.cell(0, 7, _s("Project Report for Retail Business Client"), align="C")
    pdf.ln(8)
    pdf.set_font("Helvetica", "I", 11)
    pdf.cell(0, 6, _s("Athang Bachhav | April 2026"), align="C")
    pdf.ln(6)
    
    # Keywords
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(0, 5, _s("Keywords: XGBoost, PR-AUC, K-Means Clustering, Class Imbalance, SHAP Explainability, Temporal Validation, Cost-Sensitive Learning, Market Segmentation Analysis, Fraud Detection, Census Income Classification"), align="C")
    pdf.ln(10)

    # Table of Contents
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 6, _s("Contents"), align="L")
    pdf.ln(6)
    toc_lines = [
        "1. Executive Summary ................................................ 1",
        "2. Data Assessment & Preparation ............................ 2",
        "3. Predictive Modeling Strategy .......................................... 4",
        "4. Model Performance & Business Value ............. 6",
        "5. Market Segmentation Analysis .......................................... 8",
        "6. Production Readiness & Recommendations ........................ 10",
        "References .............................................................. 10"
    ]
    pdf.set_font("Helvetica", "", 11)
    for line in toc_lines:
        pdf.cell(0, 5, _s(line))
        pdf.ln(5)
    pdf.ln(6)

    pdf.set_draw_color(46, 134, 171)
    pdf.set_line_width(0.5)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(6)

    pdf.heading("1. Executive Summary")
    pdf.body(
        "This report presents the results of a machine learning project to (1) predict whether U.S. adults "
        "earn above or below $50,000 per year and (2) segment the population into actionable marketing groups "
        "for a retail business client."
    )
    pdf.body(
        "Using 152,101 adult records from the 1994-95 U.S. Census Current Population Survey, we trained and "
        "evaluated four classification models. XGBoost achieved the best performance with a PR-AUC of 0.677 "
        "and ROC-AUC of 0.931. The model's lift chart demonstrates that targeting the top 10% of model "
        "predictions captures 66.7% of all high earners -- a 6.7x improvement over random targeting."
    )
    pdf.body(
        "For customer segmentation, K-Means clustering identified five distinct marketing personas, with the "
        "'Peak Earners' segment (4.6% of population) showing a 33.9% high-income rate -- 4.2x the population "
        "average. This segment represents the highest-ROI target for premium product marketing."
    )
    pdf.body(
        "We recommend deploying XGBoost at a 0.80 decision threshold, where it identifies 61.5% of high "
        "earners with 62.8% precision, and prioritizing marketing spend on the Peak Earners and Married "
        "Professionals segments."
    )

    # ================================================================
    # DATA EXPLORATION & PREPROCESSING
    # ================================================================
    pdf.add_page()
    pdf.heading("2. Data Assessment & Preparation")

    pdf.subheading("Data Profile")
    pdf.body(
        "The dataset contains 199,523 records from the 1994-95 U.S. Census Bureau Current Population Survey "
        "with 42 columns covering demographics, employment, and financial attributes."
    )

    pdf.subheading("Population Scope")
    pdf.body(
        "We removed 47,422 children (23.8% of data), all labeled under $50K, leaving 152,101 adults for "
        "analysis. This prevents the model from inflating accuracy on trivially predictable cases."
    )

    pdf.subheading("Target Class Distribution")
    pdf.body(
        "Only 8.14% of adults earn over $50K (12,382 out of 152,101), creating an imbalance ratio of 1:11.3. "
        "A naive model predicting everyone as under $50K achieves 91.9% accuracy while finding zero high "
        "earners -- making accuracy a useless metric."
    )

    pdf.subheading("Data Quality Engineering")
    pdf.bullet(
        "'Not in Universe' values retained as an informative category in employment columns, where NiU means "
        "'does not work' and strongly predicts low income (1.7% vs 11.6% income rate)."
    )
    pdf.bullet("'?' missing values (8 columns) replaced with 'Unknown' category.")
    pdf.bullet(
        "Top-coded financial values: 390 capital gains rows capped at $99,999 (88.2% earn over $50K) and 25 "
        "dividend rows (100%). Boolean flags created instead of removing these informative rows."
    )
    pdf.bullet(
        "Wage per hour stored in cents (not dollars) -- converted by dividing by 100. Confirmed by the "
        "federal minimum wage value of 425 ($4.25/hr) appearing 376 times."
    )
    pdf.body(
        "The dataset includes Census Bureau sampling weights reflecting each individual's representation in "
        "the US population. We preserved these weights for evaluation but excluded them from training features "
        "to prevent data leakage."
    )

    pdf.subheading("Temporal Validation & Feature Pipeline")
    pdf.body(
        "Train on 1994 (75,959 adults), test on 1995 (76,142 adults). This mirrors production deployment "
        "where models predict future individuals, and avoids data leakage from random splitting. "
        "High-cardinality features such as occupation, country of birth, and state of residence were "
        "frequency-encoded to prevent dimensionality explosion. The final feature matrix contains 140 features."
    )

    # Using side-by-side formatting for EDA plots
    pdf.embed_pair("demographic_analysis/s1e_class_distribution.png", "demographic_analysis/s3j_top25_demographic_categories.png", w=85)

    # ================================================================
    # CLASSIFICATION METHODOLOGY
    # ================================================================
    pdf.heading("3. Predictive Modeling Strategy")

    pdf.subheading("Evaluation Framework")
    pdf.body(
        "At 8% positive rate, accuracy is meaningless (91.9% naive baseline). We use PR-AUC (Precision-Recall "
        "Area Under Curve) as the primary metric because it measures performance on the rare class the client "
        "cares about -- high earners."
    )

    pdf.subheading("Imbalance Mitigation Strategy")
    pdf.body(
        "Rather than oversampling with SMOTE (which creates synthetic data that may not represent real "
        "demographic patterns), we used class weights to force each model to pay 11x more attention to errors "
        "on high earners. This preserves the natural data distribution while addressing the imbalance. "
        "The class weight formula used: {0: 1.0, 1: 11.3}, computed as n_negative / n_positive = 70,120 / "
        "5,839 = 11.3. This forces the model to penalize misclassification of high earners 11.3x more than low earners."
    )

    pdf.subheading("Model Selection")
    pdf.body_bold("1. Logistic Regression (Baseline)")
    pdf.body(
        "Linear model providing interpretable coefficients showing which features push predictions toward "
        "high income. Establishes the performance floor."
    )
    pdf.body_bold("2. Random Forest")
    pdf.body(
        "Ensemble of 300 decision trees with bagging. Captures non-linear patterns and feature interactions "
        "but can struggle with severe class imbalance."
    )
    pdf.body_bold("3. XGBoost")
    pdf.body(
        "Sequential gradient boosting with 500 trees. Hyperparameters (n_estimators=500, max_depth=6, "
        "learning_rate=0.1) were selected based on established defaults for imbalanced tabular "
        "classification tasks. A formal hyperparameter search with Optuna or Bayesian optimization is "
        "recommended as a production refinement step. Native imbalance handling via scale_pos_weight. "
        "Builds trees sequentially where each tree corrects errors from the previous one -- particularly "
        "effective for rare-class detection."
    )
    pdf.body_bold("4. SVM (RBF kernel)")
    pdf.body(
        "Kernel-based classifier trained on a 20% stratified subsample (15,192 rows) due to SVM's "
        "O(n-squared) training complexity, which makes full-dataset training on 76K rows computationally "
        "prohibitive. Note: Because SVM was trained on fewer examples than the other three models, its "
        "PR-AUC of 0.538 is not directly comparable and should be interpreted as an exploratory benchmark "
        "rather than a head-to-head comparison."
    )

    pdf.subheading("Comparative Analysis")
    cw = [42, 32, 32, 32]
    pdf.table(
        ["Model", "PR-AUC", "ROC-AUC", "F1"],
        [
            ["XGBoost", "0.677", "0.931", "0.542"],
            ["Logistic Regression", "0.625", "0.926", "0.480"],
            ["Random Forest", "0.619", "0.926", "0.519"],
            ["SVM (RBF)", "0.538", "0.907", "0.495"],
        ],
        col_widths=cw,
    )
    
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(0, 5, _s("* SVM trained on 20% subsample; results are not directly comparable to full-dataset models."))
    pdf.ln(3)

    pdf.body(
        "Frequency encoding for high-cardinality features (state, country of birth, occupation) was "
        "computed exclusively on the training set (1994 data) and the same frequency mapping was applied "
        "to the test set (1995 data). This prevents any information leakage from the test period into training."
    )
    
    pdf.body(
        "XGBoost outperformed the other models because sequential boosting corrects each tree's mistakes "
        "iteratively, and scale_pos_weight explicitly addresses the 1:11.3 class ratio. The other models "
        "either lack native imbalance handling (SVM) or build trees independently without error correction "
        "(Random Forest)."
    )

    # Use smaller width for the single PR curve to match aesthetic
    pdf.embed("classification/pr_curves_all_models.png", w=120)

    # ================================================================
    # CLASSIFICATION RESULTS
    # ================================================================
    pdf.heading("4. Model Performance & Business Value")

    pdf.subheading("Champion Model Analysis")
    pdf.body(
        "XGBoost achieves PR-AUC = 0.677, meaning it maintains strong precision even at high recall levels. "
        "The top predictive features identified by SHAP analysis are: education level, weeks worked per year, "
        "age, sex, tax filer status, capital gains, and occupation code."
    )

    pdf.subheading("Targeting Efficiency")
    pdf.body(
        "The lift chart demonstrates the model's practical value -- targeting just the top 10% of model "
        "predictions captures 66.7% of all high earners. Targeting the top 20% captures 84.6%. This means "
        "the client can reach the majority of high earners with a fraction of the marketing budget required "
        "for untargeted campaigns."
    )

    pdf.subheading("Return on Investment")
    pdf.body(
        "At the recommended 0.80 threshold, for every 100 people flagged by the model, approximately 63 are "
        "actual high earners -- a 7.3x improvement over random targeting (8.6% base rate). This translates "
        "directly to marketing efficiency."
    )

    pdf.subheading("Decision Threshold Selection")
    pdf.body(
        "We recommend using the 0.80 threshold for initial deployment. At this operating point, the model "
        "correctly identifies 61.5% of high earners with 62.8% precision. This balanced threshold minimizes "
        "wasted marketing spend while capturing the majority of the premium customer base. If the client has "
        "a larger budget, lowering the threshold to 0.50 would increase recall to approximately 84% at the "
        "cost of more false positives."
    )
    pdf.body(
        "We prioritized precision for the above-$50K class to ensure marketing spend is not wasted on "
        "low-income leads."
    )
    
    pdf.subheading("Threshold Cost-Benefit Matrix")
    pdf.body(
        "The following table translates model thresholds into business terms, assuming an illustrative $5 "
        "cost per marketing contact and $500 average customer lifetime value:"
    )
    
    cw_thresh = [20, 22, 20, 22, 38, 30]
    pdf.table(
        ["Threshold", "Precision", "Recall", "Flagged", "Cost/Correct Lead", "Est. Revenue"],
        [
            ["0.50", "33.5%", "84.0%", "16,400", "$14.93", "$2.75M"],
            ["0.65", "49.7%", "76.3%", "10,050", "$10.06", "$2.50M"],
            ["0.80", "62.8%", "61.5%", "6,410", "$7.96", "$2.01M"],
            ["0.90", "75.6%", "45.3%", "3,920", "$6.61", "$1.48M"],
        ],
        col_widths=cw_thresh,
    )
    pdf.body(
        "At threshold 0.80 (recommended), the client spends approximately $7.96 per correctly identified "
        "high earner versus $58.14 under random targeting \u2014 a 7.3x efficiency gain. Lowering to 0.50 captures "
        "84% of high earners but doubles the contact volume and reduces precision to 33.5%."
    )

    pdf.subheading("Projected Financial Impact")
    pdf.body(
        "Illustrative example: A client with a $100,000 marketing budget and $5 cost per contact can reach "
        "20,000 prospects. Under random targeting (8.6% base rate), this yields approximately 1,720 high "
        "earners. Using XGBoost at threshold 0.80, the same budget contacts 20,000 prospects but 62.8% are "
        "high earners \u2014 yielding approximately 12,560 correct leads. This represents a 7.3x increase in "
        "marketing efficiency, or equivalently, the client achieves the same reach with only $13,700 in spend."
    )

    pdf.subheading("Score Calibration Advisory")
    pdf.body(
        "XGBoost's raw probability outputs may not be perfectly calibrated when class weights are applied, "
        "meaning a predicted probability of 0.80 does not guarantee that exactly 80% of such cases are true "
        "positives. For production deployment, we recommend applying Platt scaling or isotonic regression to "
        "calibrate predicted probabilities. The threshold analysis above was conducted on raw XGBoost outputs; "
        "post-calibration may shift the optimal threshold slightly."
    )

    # Use side-by-side formatting for classification plots
    pdf.embed_pair("classification/lift_chart_best_model.png", "classification/shap_summary_xgb.png", w=85)

    # ================================================================
    # CUSTOMER SEGMENTATION
    # ================================================================
    pdf.heading("5. Market Segmentation Analysis")

    pdf.subheading("Segmentation Methodology")
    pdf.body(
        "K-Means clustering was applied to 11 marketing-actionable features: age, education level, hourly "
        "wage, weeks worked, capital gains, dividends, employer size, sex, marital status, citizenship, and "
        "hourly-worker flag. The income label was NOT used in clustering -- this is unsupervised segmentation."
    )

    pdf.subheading("Algorithm Selection Rationale")
    pdf.body(
        "K-Means was selected over DBSCAN (which requires density assumptions unsuitable for census "
        "demographics) and Gaussian Mixture Models (which adds complexity without clear benefit for "
        "marketing). All 11 clustering features were standardized using StandardScaler (zero mean, unit "
        "variance) before K-Means fitting. This is critical because K-Means uses Euclidean distance -- "
        "without scaling, high-range features like capital gains ($0-$99,999) would dominate distance "
        "calculations over bounded features like is_married (0-1). K-Means produces crisp, interpretable "
        "assignments -- each customer belongs to exactly one segment."
    )
    pdf.body(
        "Optimal k=5 was selected based on the elbow plot showing diminishing inertia returns after k=5 and "
        "competitive silhouette scores. Silhouette scores by k: k=2 (0.178), k=3 (0.217), k=4 (0.237), "
        "k=5 (0.211), k=6 (0.231), k=7 (0.247), k=8 (0.243), k=9 (0.244), k=10 (0.251). While silhouette "
        "peaks at k=10, the marginal improvement after k=5 is modest and additional segments would fragment "
        "the client's marketing operations. k=5 balances statistical separation with business interpretability."
    )

    pdf.subheading("Customer Persona Profiles")
    cw2 = [10, 28, 12, 10, 16, 16, 46]
    pdf.table(
        ["Seg", "Name", "Size", "Age", "Married", "P(>$50K)", "Marketing Use"],
        [
            ["4", "Peak Earners", "4.6%", "49", "66%", "33.9%", "Premium financial, wealth mgmt"],
            ["2", "Married Prof.", "34.7%", "42", "95%", "15.3%", "Mortgages, family insurance"],
            ["0", "Mid-Career Cler.", "7.4%", "37", "55%", "4.8%", "Value-tier products"],
            ["1", "Young Starters", "27.9%", "28", "1%", "2.2%", "Loyalty, credit building"],
            ["3", "Senior & Retired", "25.4%", "62", "66%", "1.3%", "Retirement, healthcare"],
        ],
        col_widths=cw2,
    )

    pdf.body(
        "Segment 4 (Peak Earners) is the premium target -- only 4.6% of the population but 33.9% earn over "
        "$50K (4.2x the average). Segment 2 (Married Professionals) is the volume opportunity at 34.7% of "
        "the population with nearly double the average income rate."
    )
    
    pdf.subheading("Integrated Targeting Framework")
    pdf.body(
        "The segmentation and classification models form a complementary two-stage targeting system. Stage "
        "1 (Segmentation): A new prospect is assigned to one of five personas based on their demographic "
        "profile. A prospect assigned to Peak Earners carries a prior probability of 33.9% high income -- "
        "4.2x the base rate -- before any classifier runs. Stage 2 (Classification): The XGBoost model "
        "then scores the individual's specific feature vector, refining the prior into a personalized "
        "probability. This two-stage approach allows the client to set segment-level campaign strategies "
        "(which product to offer) while using individual-level scores for budget allocation (who gets the "
        "premium contact)."
    )

    pdf.subheading("Segment-Specific Campaign Strategy")
    pdf.bullet("Peak Earners: Premium credit cards, wealth management advisory, luxury retail partnerships")
    pdf.bullet("Married Professionals: Mortgage refinancing, family insurance bundles, college savings plans")
    pdf.bullet("Young Starters: Entry-level credit cards, student loan refinancing, cashback rewards programs")
    pdf.bullet("Senior and Retired: Retirement planning, healthcare savings accounts, travel rewards")
    pdf.bullet("Mid-Career Clerical: Balance transfer cards, career development partnerships, budgeting tools")

    # Use side-by-side formatting for segmentation plots
    pdf.embed_pair("segmentation/segment_income_rate.png", "segmentation/pca_scatter.png", w=85)
    
    pdf.body(
        "Note on PCA projection: The two principal components capture 36.6% of total variance (PC1: "
        "21.2%, PC2: 15.4%). Visual overlap between segments in this 2D projection does not imply overlap "
        "in the full 11-dimensional feature space. The segments show strong separation on key business "
        "dimensions -- for example, Segment 3 (Senior & Retired) has mean weeks worked of 1.5 vs Segment "
        "2 (Married Professionals) at 48.0, a distinction invisible in the PCA plot but highly actionable "
        "for marketing."
    )

    # ================================================================
    # DEPLOYMENT, FAIRNESS & FUTURE WORK
    # ================================================================
    pdf.heading("6. Production Readiness & Recommendations")

    pdf.subheading("Production Deployment Path")
    pdf.body(
        "Recommended production workflow: (1) New prospect data enters via CRM or application form containing "
        "the 40 demographic/employment variables. (2) The preprocessing pipeline standardizes and encodes the "
        "input. (3) K-Means assigns the prospect to one of five marketing segments, determining which product "
        "campaign applies. (4) XGBoost scores the individual, producing a probability of high income. (5) If "
        "the score exceeds the deployment threshold (recommended: 0.80), the prospect is routed to the premium "
        "marketing track. (6) Outcomes are logged for model monitoring and quarterly retraining.",
        size=10
    )

    pdf.subheading("Regulatory & Fairness Assessment")
    pdf.body(
        "This model uses demographic features including race, sex, and marital status as predictive inputs. "
        "While these features improve classification accuracy, their use in consumer-facing decisions carries "
        "regulatory risk:",
        size=10
    )
    pdf.body(
        "Disparate impact: The model predicts men as high earners at 4x the rate of women, reflecting 1994 "
        "income patterns. Deploying this model for credit or lending decisions without adjustment would likely "
        "violate the Equal Credit Opportunity Act (ECOA) and Fair Housing Act.",
        size=10
    )
    pdf.body(
        "Protected features: Race (5 categories) and sex (binary) are explicitly in the feature set. Under ECOA, "
        "these cannot be used as factors in credit decisions, though they may be permissible for marketing "
        "segmentation.",
        size=10
    )
    pdf.body(
        "Recommended safeguards: (1) Use this model exclusively for marketing targeting, not credit or lending "
        "decisions. (2) Conduct quarterly disparate impact analysis comparing approval rates across demographic "
        "groups. (3) Consider training a fairness-constrained model variant that excludes race and sex, and "
        "compare performance degradation. (4) Document all model decisions in a Model Risk Management (MRM) "
        "framework per SR 11-7 regulatory guidance.",
        size=10
    )

    pdf.subheading("Post-Launch Validation Plan")
    pdf.body(
        "We recommend validating business impact through a controlled experiment: deploy model-guided targeting "
        "to 50% of new prospects (treatment group) while maintaining random targeting for the remaining 50% "
        "(control group). After 90 days, compare conversion rates, customer lifetime value, and marketing cost "
        "per acquisition between groups. This A/B test framework provides causal evidence of model value beyond "
        "offline metrics.",
        size=10
    )

    pdf.subheading("Known Constraints")
    pdf.bullet(
        "Data vintage: The $50,000 threshold in 1994-95 dollars equals approximately $100,000 in 2026 dollars. "
        "Demographic patterns (education premium, marriage premium) remain structurally relevant, but absolute "
        "thresholds require recalibration.",
        size=10
    )
    pdf.bullet(
        "Survey vs transactional data: Census data lacks purchase behavior, browsing history, and transaction "
        "patterns that would improve targeting precision.",
        size=10
    )
    pdf.bullet(
        "Temporal drift: The 0.9 percentage point shift between 1994 and 1995 positive rates suggests income "
        "distributions evolve over time. Production models should be retrained quarterly with fresh data.",
        size=10
    )
    pdf.bullet(
        "Probability calibration: XGBoost's class-weighted outputs may not produce perfectly calibrated "
        "probabilities. Post-hoc calibration (Platt scaling) is recommended before production deployment.",
        size=10
    )

    pdf.subheading("Recommended Enhancements")
    pdf.bullet(
        "Deep learning: PyTorch neural network (BatchNorm + Dropout architecture) for comparison with "
        "tree-based methods, with GPU acceleration for scaling to billions of transactions.",
        size=10
    )
    pdf.bullet(
        "Hyperparameter optimization: Bayesian search with Optuna to tune XGBoost and potentially lift "
        "PR-AUC from 0.677 to 0.71+.",
        size=10
    )
    pdf.bullet("Stacking ensemble: Meta-learner combining Logistic Regression, XGBoost, and Random Forest predictions.", size=10)
    pdf.bullet("Fairness-constrained models: Train variants excluding protected attributes and measure accuracy-fairness tradeoff.", size=10)
    pdf.bullet("Real-time scoring pipeline: Deploy as a REST API with model monitoring, drift detection, and automated retraining triggers.", size=10)
    pdf.bullet("A/B testing infrastructure: Integrate model predictions into the client's CRM for controlled deployment experiments.", size=10)

    pdf.subheading("References")
    refs = [
        "Kohavi & Becker (2000). Census-Income KDD Dataset. UCI ML Repository.",
        "Chen & Guestrin (2016). XGBoost: A Scalable Tree Boosting System. KDD.",
        "Lundberg & Lee (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS.",
        "He & Ma (2013). Imbalanced Learning: Foundations, Algorithms. Wiley-IEEE.",
        "Linoff & Berry (2011). Data Mining Techniques for Marketing, Sales, and CRM. Wiley.",
        "Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. JMLR.",
        "Board of Governors of the Federal Reserve System (2011). SR 11-7: Guidance on Model Risk Management."
    ]
    pdf.set_font("Helvetica", "", 10)
    for i, ref in enumerate(refs, 1):
        pdf.multi_cell(0, 4.5, _s(f"  {i}. {ref}"))
        pdf.ln(1)

    pdf.ln(4)
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(100, 100, 100)
    pdf.multi_cell(0, 5, _s(
        "Report generated from analysis notebooks in the JPMC project repository. "
        "All code, data, and reproducible notebooks are available in the accompanying deliverables."
    ), align="C")

    # ── Save ──
    os.makedirs(OUT.parent, exist_ok=True)
    pdf.output(str(OUT))
    kb = OUT.stat().st_size / 1024
    print(f"Generated: {OUT}")
    print(f"Size: {kb:.0f} KB  |  Pages: {pdf.page_no()}")


if __name__ == "__main__":
    build()