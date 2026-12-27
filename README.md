# Portuguese Wines As A Mispriced Asset: Are Portuguese Wines Systemically Undervalued in the US Consumer Market?

An empirical investigation, utilizing econometric and machine learning analysis techniques, into whether Portuguese wines, and particularly protected appellation wines (*Denominação de Origem Controlada*, or DOC, in Portugal), are systematically underpriced relative to international peers after controlling for critic quality ratings, wine style, chemical attributes, and terroir in the US consumer market. 

---

## Summary & Key Findings

* **Research Question:** Do Portuguese wines exhibit a statistically significant retail price discount compared to wines from peer wine-producing regions once quality, style, bottle format, and origin/prestige controls are accounted for?
* **Key Findings:**
  * **Statistically Significant Discount Under Quality-Only Controls (gb_quality_only):**  Once quality (points, points²), bottle format, critic fixed effects, and NLP-derived wine style clusters are controlled for—excluding both geography and grape variety—Portuguese wines exhibit a statistically significant -17.75% average price discount relative to international peers ($p < 0.0001$), spanning both flagship DOC wines (-15.27%, $p < 0.0001$) and non-DOC wines (-22.34%, $p < 0.0001$).
  * **Varietal Absorption & Non-DOC Residual Gap Without Geographic Controls (gb_no_geo):** Introducing grape variety absorbs 87% of the average discount, eliminating any statistically significant gap for Portuguese DOC wines (+0.25%, $p = 0.8727$) because endemic varieties act as an implicit proxy for origin and market tier. However, non-DOC Portuguese wines retain a statistically significant -6.85% discount ($p = 0.0014$) until explicit geographic controls are added, pointing to regional branding and reputation—rather than systematic market inefficiency—as the primary driver of the remaining discrepancy.  
  * **Methodology:** This project includes strict train/test isolation (preventing data leakage across text vectorization/clustering), feature extraction from critic reviews, regularized/tree-based machine learning benchmarks (Ridge, Lasso, Random Forest, Gradient Boosting, KNN), and OLS regressions with geographic and style fixed effects.
  * **External Validation (UN Comtrade, 2015–2017):** Comparing test-set predicted log prices against UN Comtrade export unit values (HS/customs code `2204.21`, bottled still wine $\le 2\text{ L}$) across 35 matched countries yields a Pearson correlation of $r = 0.656$ (Spearman $\rho = 0.491$). Among the 14 largest wine exporters, Portugal posts one of the sharpest mismatches between export unit value and US retail price.
  * **Model Performance:** Across OLS Linear Regression, Elastic Net, Random Forest, and Gradient Boosting variants on `log_price` (~97,000 train / ~24,000 test rows after dropping ~9,000 rows missing `price` or `country`), **Gradient Boosting** achieved the strongest out-of-sample accuracy (`gb_full`: Test $R^2 = 0.6458$, RMSE $= 0.3900$, MAE $= 0.2977$), followed by Random Forest (Test $R^2 = 0.6079$).

---

## Repository Structure

```text
├── README.md                                 # Project overview, methodology, and setup instructions
├── portuguese_wine_valuation.ipynb           # Main Jupyter Notebook (Sections 0.0 – 10.0)
└── data/                                     # Dataset directory (Wine Enthusiast reviews CSV)
```

---

## Notebook Pipeline Overview
* **Introduction:**  Text only; an overview of the code and project.
* **0 Setup & Libraries (`0.0`):**  Environment configuration, seed designation, and package/library imports.
* **1 Data Read-In & Train/Test Split (`1.0`):** Initial read-in of the *Wine Enthusiast* dataset, followed by an immediate train/test split to prevent data leakage.
* **2 Overview of Columns (`2.0`):** A quick, text-only overview of columns, both original to the data set and ones to be engineered.
* **3 Data Cleaning & Validation (`3.0-3.4`):** Data standardization, and replacement/removal of missing-value data points.
* **4 Feature Engineering (`4.0-4.1`):** Regex extraction of ABV and bottle volume from the unstructured text of critic reviews; binary encoding of major chemical/sensory tasting note descriptors (oak, aging potential, reserve status, fruit-forwardness, earth/mineral notes) and legal appellation status (`is_doc`).
* **5 Unsupervised NLP Style Clustering (`5.0-5.1`):** `TfidfVectorizer` $\rightarrow$ `TruncatedSVD` $\rightarrow$ `MiniBatchKMeans` pipeline fit on `train_df` review descriptions (excluding stopwords) to create geography-independent `style_cluster` features.
* **6 Models: Overview, Training, and Testing Methods (`6.0-6.1`):** Standardization of data for model training and testing.
* **7 Models and Training (`7.0-7.2`):**Training and evaluating OLS Linear Regression, Elastic Net (tuned via 5-fold CV on train_df), Random Forest, and Gradient Boosting (gb_quality_only, gb_no_geo, gb_full) using $R^2$, RMSE, and MAE.
* **8 Results (`8.0-8.3`):** Hypothesis testing & residual analysis; evaluating Portuguese vs. peer residual gaps across model specifications and segments using 1-sample t-tests, Wilcoxon signed-rank tests, and 2-sample Welch's t-tests.
* **9 Data Visualization (`9.0-9.2`):** Figure generation; price/log-price distributions, residual gap charts across feature specifications, actual vs. predicted plots, feature importances, and UN Comtrade comparison figures.
* **10 External Validation & Extensions (`10.0-10.4`):** UN Comtrade (2204.21, 2015–2017) export-to-retail benchmarking, limitations, and future expansions; generation of helpful figures.
* **11 Conclusion:** Text-only discussion of results and findings.
* **Appendix:** Text-only discussion of methods, project limitations, and ideas for future project expansions.

---

## Data & Setup

### Dataset
This project uses the *Wine Enthusiast* review dataset (~130,000 wine reviews scraped in 2017, including critic scores, prices, tasting notes, varietals, wineries, and geographic appellations). Place the raw CSV file inside the `data/` directory before running the notebook. It also uses secodary data in section 11 to validate its pricing models against external data from the UN on wine exports. This data will be read in automatically by the code (assuming internet connection), and is not necessary to the functionality of the rest of the project.

Primary Dataset: Wine Enthusiast wine reviews dataset (winemag-data-130k-v2.csv, originally compiled by Zack Thoutt on Kaggle), covering ~130,000 reviews from 1999–2017. Place the CSV in data/ before running the notebook.

External Validation: UN Comtrade export data (2015–2017, code 2204.21) used to benchmark predicted prices and country export unit values against US retail pricing.

### Installation & Usage
1. Clone this repository:
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```
2. Install required Python packages:
   ```bash
   pip install numpy pandas matplotlib seaborn scipy statsmodels scikit-learn jupyter  
   ```

3. Launch Jupyter and run all cells top-to-bottom (`Kernel` $\rightarrow$ `Restart & Run All`):
   ```bash
   jupyter notebook portuguese_wine_valuation.ipynb
   ```

---

## Limitations & Future Work

* **Geospatial & Terroir Enrichment:** Incorporate external elevation, soil, cimlate, and microclimate data to separate physical terroir from regional branding premiums.

* **Varietal Synonym & Diacritic Resolution:** Could potentially expand hardcoded varietal synonym mapping with fuzzy matching and standardized ampelographic tables to handle accent/diacritic marks and regional naming variants consistently, and consolidate international grape comparisons.

* **Critic Review Timestamping:** Investigate potential collinearity or specialization effects in taster_name (given the high importance for specific tasters in Random Forest in price prediction) and cluster prestige_tier empirically from pricing and critic scoring patterns.
