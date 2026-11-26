# SmartSpend: AI-Powered Personal Expense Tracker

A modern, offline-first personal financial management application built with **Python**, **CustomTkinter**, **SQLite**, **Pandas**, **Matplotlib**, and **scikit-learn**. Designed with clean modular architecture, 100% local execution on Windows, and zero paid API or cloud dependencies.

---

## Key Highlights

- **Currency First-Class Citizen**: Defaults to **Indian Rupee (`₹` / INR)** formatted with the Indian numbering system (Lakhs / Crores); easily configurable to USD (`$`), EUR (`€`), GBP (`£`), etc., via Settings.
- **Strict Demo Data Isolation**: Seed demo data (330+ realistic Indian transactions like Swiggy, Zomato, D-Mart, Uber, Electricity, Rent, Mutual Funds) is explicitly tagged with `is_demo=1`. Users can load or clear demo records at any time without touching real personal transactions.
- **Machine Learning, evaluated** (full results in [`EVALUATION.md`](EVALUATION.md)):
  1. **Category classifier**: merchant lookup + word/char TF-IDF + Multinomial Naive Bayes, chosen over Logistic Regression, Linear SVM, Random Forest and k-NN by cross-validation. 91.5% on a held-out test set (v1.0: 62%).
  2. **Anomaly detector**: recurring-payment aware, robust per-merchant/category baselines, Isolation Forest as a second opinion. 95% precision / 99% recall on injected anomalies, 0.8 false alarms per month (v1.0: 70% / 78%, 5.2 per month).
  3. **Month-end forecaster**: recurring payments scheduled on their due dates + weekday spending profile, with a bootstrap range and probability of exceeding the budget. Median error ₹3.2k vs ₹13.1k for a trailing-average baseline.
  4. **Merchant clustering (DBSCAN)**: groups bank/UPI spellings of the same shop ("SWIGGY*BLR", "UPI/DR/…/SWIGGY/ICIC") while keeping look-alikes apart (Swiggy vs Swiggy Instamart, Jio vs Ajio). Pairwise F1 0.99 vs 0.19 for exact names.
  5. **Weekly spending patterns (K-Means)**: groups past weeks into week types and says which one the current week resembles; shows nothing when weeks have no real structure (silhouette < 0.25).
  6. **Bank statement import with active learning**: import a CSV/Excel statement; the app categorises what it is sure about and asks only about the most uncertain merchants, one answer per merchant. 89% correct with no questions, 97% after 5.
- **Embedded Analytics**: Matplotlib Donut Breakdown, Monthly Spend Bars, and 30-Day Daily Trajectory Charts embedded directly inside the CustomTkinter UI.
- **Comprehensive Expense Management**: Budget health meters, savings goal milestones with contribution logging, recurring subscriptions with automated due dates, and 1-click export to CSV & ReportLab PDF statements.

---

## 1. Project Directory Structure

```
SmartSpend/
│
├── config.py                     # Global app settings, paths, INR currency defaults, theme palette
├── build_exe.ps1                 # Builds the Windows app with PyInstaller
├── EVALUATION.md                 # Generated model evaluation report (python -m ml.evaluate)
├── main.py                       # Desktop app entrypoint & CLI controller (--test-launch, --load-demo, etc.)
├── streamlit_app.py              # Web version (Streamlit), same ML/services code
├── .streamlit/config.toml        # Web theme and upload limit
├── requirements.txt              # Production Python package dependencies
├── README.md                     # Complete project documentation & viva/presentation guide
│
├── database/                     # SQLite persistence layer
│   ├── __init__.py
│   ├── db_manager.py             # SQLite connections, schema (7 tables), indexes, migrations
│   └── seed_data.py              # Realistic 6-month Indian demo data generator (is_demo=1 isolation)
│
├── ml/                           # Machine learning & statistics
│   ├── __init__.py
│   ├── category_classifier.py    # Merchant lookup + word/char TF-IDF + Naive Bayes
│   ├── anomaly_detector.py       # Robust baselines + recurring awareness + Isolation Forest
│   ├── spending_forecaster.py    # Recurring schedule + weekday profile + bootstrap range
│   ├── merchant_clustering.py    # DBSCAN grouping of merchant name spellings
│   ├── spending_patterns.py      # K-Means week types + current-week match
│   ├── active_learning.py        # Statement import question loop (uncertainty sampling + label propagation)
│   ├── recurring.py              # Detects rent/SIP/subscription payments
│   ├── synthetic.py              # Bank/UPI-style merchant spellings for demo data and evaluation
│   ├── text_utils.py             # UPI/bank narration normalisation
│   ├── baselines.py              # v1.0 models, kept only for comparison
│   ├── evaluate.py               # Reproducible evaluation → EVALUATION.md
│   └── data/                     # Labelled train / held-out test corpora
│
├── services/                     # Business logic and domain services
│   ├── __init__.py
│   ├── expense_service.py        # Expense CRUD, keyword search, multi-criteria filtering, aggregates
│   ├── budget_service.py         # Category spending limits, consumption %, threshold warnings
│   ├── goal_service.py           # Long-term savings goals, deposit contributions, timeline countdown
│   ├── recurring_service.py      # Subscriptions tracker, recurrence calculation, 1-click expense logger
│   ├── report_service.py         # CSV exporter and styled ReportLab PDF statement generator
│   ├── statement_import.py       # Bank statement parsing (CSV/XLS/XLSX), duplicate detection
│   └── settings_service.py       # Currency preference (₹, $, €, £), appearance mode, demo controls
│
├── ui/                           # CustomTkinter graphical user interface
│   ├── __init__.py
│   ├── app.py                    # Top-level CTk window, sidebar navigation, lazy view router
│   ├── components/               # Reusable UI widgets
│   │   ├── __init__.py
│   │   ├── stat_card.py          # Metric card with icons, currency formatting, and trend badges
│   │   ├── toast.py              # Non-blocking auto-dismissing toast notifications
│   │   ├── import_dialog.py      # Statement import window with the active-learning questions
│   │   └── expense_dialog.py     # Add/Edit modal with real-time AI category suggestions & anomaly alerts
│   └── views/                    # Application screen views (lazy-instantiated)
│       ├── __init__.py
│       ├── dashboard_view.py     # Executive overview: KPI cards, recent activity, demo banner
│       ├── expenses_view.py      # Paginated expense ledger, search, filters, edit/delete, statement import
│       ├── analytics_view.py     # Embedded Matplotlib figures (Donut, Monthly Bars, Daily Line)
│       ├── budgets_view.py       # Category budget progress meters, overspending warning banners
│       ├── goals_view.py         # Savings goal cards, progress bars, deposit modal
│       ├── recurring_view.py     # Subscriptions list, urgency badges, 1-click payment logging
│       ├── ai_insights_view.py   # AI Hub: forecast, category playground, anomalies, merchant groups, week patterns
│       ├── reports_view.py       # Date range selector, summary tables, CSV & PDF export
│       └── settings_view.py      # Currency switcher (₹ default), theme toggle, Load/Clear demo data
│
├── samples/
│   └── sample_bank_statement.csv # Synthetic 3-month statement to try the import feature
│
└── tests/                        # Automated unit testing suite
    ├── __init__.py
    ├── test_database.py          # Schema creation, CRUD, and strict demo data isolation tests
    ├── test_ml_models.py         # Classifier, anomaly, forecast, clustering, import & active learning tests
    └── test_services.py          # Business logic tests for budgets, goals, recurring, and reports
```

---

## 2. Purpose of Every File

| File | Purpose |
|---|---|
| [`config.py`](config.py) | Defines runtime file paths, supported currencies (`₹`, `$`, `€`, `£`, etc.), categories with icons and colors, theme palettes, and ML hyperparameters. |
| [`streamlit_app.py`](streamlit_app.py) | Web version: per-visitor temporary database with demo data; dashboard, expenses, statement import, AI insights and the evaluation report. |
| [`main.py`](main.py) | Desktop application entrypoint. Bootstraps SQLite database, processes CLI flags (`--test-launch`, `--load-demo`, `--clear-demo`), and starts the CustomTkinter event loop. |
| [`requirements.txt`](requirements.txt) | Lists required Python libraries (`customtkinter`, `scikit-learn`, `pandas`, `matplotlib`, `reportlab`, etc.). |
| [`database/db_manager.py`](database/db_manager.py) | Opens SQLite connections, applies small schema migrations (e.g. the `label_source` column), and manages the tables (`expenses`, `categories`, `budgets`, `savings_goals`, `goal_contributions`, `recurring_expenses`, `settings`), foreign keys, and indexes. |
| [`database/seed_data.py`](database/seed_data.py) | Generates 180 days of realistic Indian market demo records (330+ transactions) with `is_demo=1`. Provides clean `clear_demo_data()` leaving user data intact. |
| [`ml/category_classifier.py`](ml/category_classifier.py) | Merchant lookup + word/char TF-IDF + Multinomial Naive Bayes. Auto-suggests categories as users type; retrains on the user's own entries and reports holdout accuracy. |
| [`ml/anomaly_detector.py`](ml/anomaly_detector.py) | Recurring-aware anomaly detector: robust merchant/category baselines (median/MAD) plus an Isolation Forest second opinion, with plain-language explanations. |
| [`ml/merchant_clustering.py`](ml/merchant_clustering.py) | DBSCAN over character n-gram TF-IDF of cleaned merchant names, plus typo and bank-name passes; gives every transaction a canonical merchant used by the anomaly detector, forecaster and AI Insights. |
| [`ml/spending_patterns.py`](ml/spending_patterns.py) | K-Means over weekly spending vectors; k chosen by silhouette; names each week type and classifies the current week. |
| [`ml/active_learning.py`](ml/active_learning.py) | Statement import categorisation: groups rows by merchant, asks about the merchant with the most total uncertainty, propagates each answer to all its rows and retrains. |
| [`services/statement_import.py`](services/statement_import.py) | Reads bank statements (CSV/XLS/XLSX): finds the header row, maps date/description/amount columns, skips rows already imported. |
| [`ui/components/import_dialog.py`](ui/components/import_dialog.py) | Import window: summary, one question per merchant with suggested categories, review mode, "don't import" for transfers. |
| [`ml/spending_forecaster.py`](ml/spending_forecaster.py) | Month-end forecast: scheduled recurring payments + weekday spending profile, bootstrap P10–P90 range and budget-breach probability. Data sufficiency guardrail (≥ 14 days). |
| [`services/expense_service.py`](services/expense_service.py) | Core transaction business logic: CRUD, keyword search (title, notes, payment method), category/date filters, anomaly flags, and daily/monthly aggregations. |
| [`services/budget_service.py`](services/budget_service.py) | Computes category budget health, spent vs limit, % consumption, and threshold warning states (`Normal`, `Warning (>80%)`, `Exceeded`). |
| [`services/goal_service.py`](services/goal_service.py) | Tracks long-term savings goals, deposit logs, countdown days remaining, and percentage completion. |
| [`services/recurring_service.py`](services/recurring_service.py) | Manages recurring bills and subscriptions, calculates next due dates, urgency statuses (`Overdue`, `Due Today`, `Due Soon`), and automated expense logging. |
| [`services/report_service.py`](services/report_service.py) | Generates structured CSV data exports and compiles styled, formatted PDF statements using ReportLab. |
| [`services/settings_service.py`](services/settings_service.py) | Handles currency preferences (`₹` default), Indian numbering system formatting, dark/light appearance mode, and demo dataset isolation. |
| [`ui/app.py`](ui/app.py) | Top-level application shell with sidebar navigation, active button indicators, currency badge, and on-demand lazy view router. |
| [`ui/components/stat_card.py`](ui/components/stat_card.py) | Reusable KPI metric card with icon badge, formatted currency value, and trend/status subtext. |
| [`ui/components/toast.py`](ui/components/toast.py) | Floating, auto-dismissing toast notification for user action confirmations. |
| [`ui/components/expense_dialog.py`](ui/components/expense_dialog.py) | Add/Edit modal with real-time AI category suggestions on keystroke and live anomaly detection warnings before saving. |
| [`ui/views/dashboard_view.py`](ui/views/dashboard_view.py) | Executive telemetry dashboard: KPI cards, demo data warning banner, budget consumption meter, and recent transactions. |
| [`ui/views/expenses_view.py`](ui/views/expenses_view.py) | Full-featured transaction ledger with search, category filter, sorting, pagination (20 per page for high performance), edit/delete controls, and the 📄 Import Statement button. |
| [`ui/views/analytics_view.py`](ui/views/analytics_view.py) | Visual analytics tab embedding 3 native Matplotlib charts: Donut Category Distribution, Monthly Spend Bars, and 30-Day Daily Trajectory Line. |
| [`ui/views/budgets_view.py`](ui/views/budgets_view.py) | Category budget cards with color-coded progress bars, remaining balance indicators, and budget creation dialog. |
| [`ui/views/goals_view.py`](ui/views/goals_view.py) | Savings milestones with progress percentage, countdown days left, and `+ Deposit` dialog. |
| [`ui/views/recurring_view.py`](ui/views/recurring_view.py) | Subscription management view with urgency badges and `✓ Log Payment Now` action button. |
| [`ui/views/ai_insights_view.py`](ui/views/ai_insights_view.py) | AI console: month-end forecast chart, category prediction playground, anomaly audit table with explanations, merchant groups (DBSCAN) and weekly spending patterns (K-Means). |
| [`ui/views/reports_view.py`](ui/views/reports_view.py) | Date range filter, category breakdown summary table, and 1-click CSV & ReportLab PDF export. |
| [`ui/views/settings_view.py`](ui/views/settings_view.py) | Preferences for currency (INR `₹` default), dark/light theme, demo data load/clear controls, and system specifications. |
| [`tests/test_database.py`](tests/test_database.py) | Automated unit tests for database tables, default categories, and strict `is_demo=1` isolation. |
| [`tests/test_ml_models.py`](tests/test_ml_models.py) | Unit tests for the classifier, anomaly detector, forecaster, recurring detection, merchant clustering, week patterns, statement parsing and active learning. |
| [`tests/test_services.py`](tests/test_services.py) | Automated unit tests for expense CRUD, budget calculations, savings goal deposits, subscriptions, and settings. |

---

## Live Web Demo

Try it in the browser: **https://<your-app-name>.streamlit.app** (sample data only; each visitor gets a private demo that resets when the tab closes).

The web version (`streamlit_app.py`) reuses the same ML and services code as the desktop app: dashboard, expenses with live category suggestions, statement import with active learning, and all AI insights. Don't upload real bank statements to the public demo; the desktop app keeps your data on your own computer.

Run it locally: `streamlit run streamlit_app.py`

---

## Download (Windows)

Get `SmartSpend-Windows.zip` from the [Releases](../../releases) page, unzip it and run `SmartSpend.exe`. No Python needed.
Windows SmartScreen may warn because the app is not code-signed: click **More info → Run anyway**.
Your data is stored in `%APPDATA%\SmartSpend`, so it survives app updates.

---

## 3. Installation Commands (run from source)

Ensure Python 3.10+ (tested on Python 3.13 on Windows) is installed.

```powershell
# 1. Open a terminal in the project folder
cd SmartSpend-AI-Personal-Expense-Tracker

# 2. (Optional but recommended) Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install required dependencies
pip install -r requirements.txt
```

---

## 4. Run Commands

### Launching the Graphical Application
```powershell
python main.py
```

### CLI Helper Commands
```powershell
# Pre-load 6 months of realistic Indian market demo data
python main.py --load-demo

# Clear demo data (leaves real personal user transactions untouched)
python main.py --clear-demo

# Run GUI smoke test (opens the window, mounts all 9 views, then closes; needs a display)
python main.py --test-launch
```

### Running the Test Suite
```powershell
python -m unittest discover tests -v
```

### Reproducing the Model Evaluation
```powershell
python -m ml.evaluate --write   # takes a few minutes; rewrites EVALUATION.md
```

### Building the Windows App
```powershell
.\build_exe.ps1                 # output: dist\SmartSpend\SmartSpend.exe and dist\SmartSpend-Windows.zip
```

---

## 5. Required Setup Steps

1. **First Launch**: The application automatically creates `data/smartspend.db` (or `%APPDATA%\SmartSpend\data\smartspend.db` when running the packaged `.exe`), trains the ML models into `models/`, and configures the default currency to **Indian Rupee (`₹` / INR)** and theme to **Dark Mode**.
2. **Exploring with Demo Data**:
   - To immediately see graphs, budgets, and ML models in action, click **"Load Demo Data"** from the top banner or go to **Settings → Load Indian Demo Data (6 Months)**.
   - This seeds 330+ realistic transactions spanning 180 days across Indian merchants (Swiggy, Zomato, BigBasket, D-Mart, Uber, Ola, Airtel Fiber, Cult.fit, etc.) with `is_demo=1`.
   - Two unusually large purchases are included but **not pre-flagged**; the anomaly detector scans the data after loading and finds them on its own.
3. **Switching to Real Expenses**:
   - Whenever you want to track your real expenses, click **"Clear Demo Data Only"** in Settings or on the Dashboard banner.
   - All demo records are safely deleted, and your genuine transactions (`is_demo=0`) remain intact.
4. **Importing a Bank Statement**:
   - Go to **Expenses → 📄 Import Statement** and choose a CSV or Excel statement exported from net banking (PDF is not supported). To try it, use `samples/sample_bank_statement.csv`.
   - Answer the few questions the app asks (one per uncertain merchant), optionally review the rest, then click **Import**. Use **Don't import these** for transfers between your own accounts and credit-card bill payments.
   - Importing the same file again skips transactions that are already in the app.
5. **Customizing Currency**:
   - Go to **Settings → Currency Preferences** to switch to USD (`$`), EUR (`€`), GBP (`£`), etc., anytime.

---

## 6. How Each AI/ML Feature Works

All models run locally. Reproduce every number below with `python -m ml.evaluate` (writes `EVALUATION.md`).
`ml/baselines.py` keeps faithful copies of the v1.0 models so improvements are measured on identical data.
Settings are chosen on validation data; test data is only used for reporting.

### A. Category prediction (`ml/category_classifier.py`)
- **Preprocessing** (`ml/text_utils.py`): strips UPI/bank noise ("UPI/DR/402918/ZOMATO LTD/ICIC" → "zomato").
- **Merchant lookup**: unambiguous known merchants map straight to a category. Longer keys win, so "Swiggy Instamart" → Groceries while "Swiggy" → Food & Dining.
- **Model**: word (1–2 gram) + character (2–5 gram) TF-IDF → Multinomial Naive Bayes (alpha 0.1). Character n-grams handle spelling variants and unseen merchants.
- **Data**: 494 labelled examples (38 per category) in `ml/data/category_train.csv`; evaluated on 130 separately written examples in `ml/data/category_test.csv`.
- **Confidence threshold**: a suggestion is shown only at ≥ 60% confidence (chosen on cross-validation).
- **Personalisation**: "↻ Retrain on DB" adds your own labelled expenses (demo rows and unreviewed model guesses excluded) and, once you have 100+ labelled entries, reports accuracy on your most recent 20% before refitting.

**Algorithm comparison** (same features and data; selection by training-set cross-validation):

| Algorithm | CV accuracy | CV log-loss | Test accuracy |
|---|---|---|---|
| Logistic Regression | 74.7% | 1.058 | 85.4% |
| Linear SVM | 75.3% | n/a | 86.9% |
| **Multinomial Naive Bayes (shipped)** | 74.7% | **0.923** | 90.8% |
| Complement Naive Bayes | 73.7% | 1.063 | 90.8% |
| Random Forest | 59.9% | 1.458 | 70.8% |
| k-Nearest Neighbours | 60.7% | 4.815 | 75.4% |

The four linear models tie on accuracy; Naive Bayes is kept because its confidence values are the most trustworthy (lowest log-loss), which matters for the confidence threshold. With merchant lookup the shipped classifier scores **91.5%** (95% CI 86.9–96.2%) on the test set; v1.0 (also Naive Bayes, but 72 training sentences and word-only features) scored 62%. At the 60% threshold, 92% of test inputs get a suggestion and 95% of those are correct.

### B. Unusual spending detection (`ml/anomaly_detector.py`, `ml/recurring.py`)
1. **Merchant grouping** (section D) first, so all spellings of a shop share one history.
2. **Recurring payments** (same payee, regular monthly/weekly cadence, stable amount) are recognised and never flagged, unless the amount jumps (e.g. rent suddenly 1.5×).
3. **Robust baselines**: median and MAD of log-amounts at the most specific level with enough history: merchant (≥4) → category (≥5) → all spending.
4. **Isolation Forest** on scale-free features (robust z-scores, new-merchant flag, cyclic day-of-week) as a second opinion. A robust z ≥ 4.0 flags on its own; z ≥ 1.5 flags if the forest agrees (chosen on validation seeds).
5. **Alert threshold**: only overspends of at least ₹300 and 1.75× the typical amount are reported.
6. **Explanations**: e.g. *"Amount ₹14,500.00 is 46.7x higher than your typical 'Food & Dining' spend (₹311)."*

| Detector (test seeds) | Precision | Recall | False alarms / month |
|---|---|---|---|
| v1.0 (mean/std + IQR + Isolation Forest on raw features) | 70% | 78% | 5.2 |
| Shipped | 95% | 99% | 0.8 |

### C. Month-end forecast (`ml/spending_forecaster.py`)
- **Recurring payments** are scheduled on their usual day at their usual amount (from history and the Recurring tab).
- **Discretionary spending**: day-of-week profile over the last 56 days (zero-spend days included), shrunk toward the overall daily mean. One-off large purchases are excluded.
- **Uncertainty**: a two-stage bootstrap (2,000 runs) gives the P10–P90 range and the probability of exceeding your budget (budgeted categories only), which sets the risk level.
- **Guardrail**: no forecast until there are 14 distinct days over 2+ weeks and 20+ transactions.
- **Tried and rejected**: Ridge regression on lagged features (higher error) and a week-block bootstrap (no better calibrated).

| Method (rolling backtest, months without one-off purchases) | Median abs. error |
|---|---|
| v1.0 Ridge (leaky feature, recursive) | ₹7,372 (mean ₹16 lakh: runaway forecasts) |
| Trailing 56-day average | ₹13,131 |
| Ridge, lagged features | ₹11,806 |
| Shipped | ₹3,246 |

### D. Merchant clustering (`ml/merchant_clustering.py`)
1. Each title is reduced to a merchant "core": UPI/bank noise, city names and generic words removed. Descriptive words are **learned**: a word that follows many different merchant names ("dinner", "recharge") describes the purchase, not the shop.
2. Character 2–4-gram TF-IDF vectors → **DBSCAN** (cosine distance, eps 0.3 chosen on validation). DBSCAN needs no preset number of merchants.
3. A typo pass (spelling similarity ≥ 0.85, same first letter, 5+ letters: "Idian Oil" → "Indian Oil", but not "Ajio" → "Jio") and a bank-name pass (a typed "D-Mart monthly haul" joins the bank's "DMART").

| Method (56 merchants × 8 spellings, test seeds) | Precision | Recall | F1 |
|---|---|---|---|
| Exact name (v1.0 behaviour) | 100% | 10.4% | 0.19 |
| Cleaning + learned descriptive words | 100% | 86.0% | 0.93 |
| + DBSCAN + typo & bank-name passes (shipped) | 100% | 98.5% | 0.99 |

### E. Weekly spending patterns (`ml/spending_patterns.py`)
- Each past week becomes a vector: log spend, number of transactions, share spent on eating out & fun / essentials / shopping / travel, and weekend share. Recurring payments and one-off purchases are excluded.
- **K-Means** for k = 2–5; k chosen by **silhouette score**. Below 0.25 the app reports that weeks have no distinct types instead of inventing groups.
- Week types are named from their centroids (e.g. "Heavy week · Eating out & fun · weekend-heavy"), and the current week (after 3+ days) is matched to the nearest type.
- **Evaluation**: the demo generator plants party-weekend and grocery-stock-up weeks. Broad groups recover them partially (ARI 0.31; 0 = chance, 1 = perfect), versus ARI 0.05 when using all 13 category shares; silhouette 0.28 vs 0.19 on shuffled data. On the default demo dataset the weeks are too similar and the app says so.

### F. Statement import with active learning (`ml/active_learning.py`)
- **Group by merchant** (section D), so one answer labels every transaction of that merchant (label propagation).
- **Ask the most useful question first**: the merchant with the largest total uncertainty, i.e. the sum of (1 − confidence) over its rows (density-weighted uncertainty sampling). Merchants where every row is ≥ 60% confident are not asked.
- **Learn after each answer**: the classifier retrains with the answer (at most 3 spellings per answer, weight 1; both chosen on validation) and re-predicts the rest.
- **Review mode** continues past the uncertain merchants, least confident first, to catch confident mistakes (e.g. "District by Zomato", an events app, matched to Food by the "zomato" rule).
- **Label sources** are stored per expense: `user`, `propagated` or `model`. Unreviewed model guesses are never used to train or evaluate the classifier, because learning from its own guesses would reinforce its mistakes.

| Questions asked (simulated user, 5 test statements of ~200 rows) | 0 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| Merchant groups + propagation (shipped) | 89.0% | 94.3% | 97.0% | 98.3% | 98.8% |
| Single rows, lowest confidence first | 89.0% | 93.8% | 95.9% | 98.5% | 98.7% |
| Merchant groups in random order | 89.0% | 88.6% | 89.0% | 90.4% | 93.3% |

---

## 7. Limitations and Dependencies

### Dependencies
- **Python**: 3.10 to 3.13 (Native on Windows)
- **customtkinter (>=6.0.0)**: Modern themed widgets built on Tkinter
- **scikit-learn (>=1.4.0)**: TF-IDF, Naive Bayes, Isolation Forest, DBSCAN, K-Means
- **pandas (>=2.0.0)** & **numpy (>=1.24.0)**: Data manipulation and rolling series
- **matplotlib (>=3.8.0)**: Charts embedded in Tkinter via `FigureCanvasTkAgg`
- **pillow (>=10.0.0)**: Image manipulation for UI elements
- **reportlab (>=4.0.0)**: PDF generation engine
- **joblib (>=1.3.0)**: Model persistence
- **openpyxl (>=3.1.0)** & **xlrd (>=2.0.1)**: Reading Excel (.xlsx / .xls) bank statements
- **streamlit (>=1.36.0)**: Web version

### Limitations
1. **Local Desktop Only**: Designed as a standalone desktop application for Windows. It does not synchronize over cloud servers (a design choice ensuring 100% data privacy and zero hosting fees).
2. **Text-Based Categorization**: Category predictions rely on merchant titles and note text. Ambiguous descriptions like *"Payment to friend"* will produce lower confidence scores and fall back to user selection.
3. **Synthetic evaluation data**: model metrics come from the demo generator plus a hand-written test set, so they show the methods work and beat v1.0 on equal terms; accuracy on real bank data must be measured on real data (the classifier does this at retrain time).
4. **Forecast range is overconfident**: the P10–P90 range covers ~64–72% of outcomes instead of 80%. One-off purchases (a new phone) are not predictable and are reported by the anomaly detector instead.
5. **Local data is not encrypted**: the SQLite database is stored as a plain file on your computer.
6. **Statement import**: CSV and Excel only (no PDF). Column detection covers common Indian net-banking layouts; unusual formats may need exporting differently. Its accuracy figures come from simulated statements and a simulated user.

---

## 8. College Project Evaluation Guide (Viva / Presentation)

| Evaluation Criterion | Implementation Details |
|---|---|
| **Software Architecture** | Layered modular architecture: `database/` (DAO/persistence), `services/` (domain logic), `ml/` (AI models), `ui/` (CustomTkinter GUI), `tests/` (unit testing). |
| **Database Design** | SQLite with 7 relational tables, foreign key constraints (`ON DELETE CASCADE`), indexes on `date`, `category`, and `is_demo`; each expense records where its category came from (`label_source`). |
| **Machine Learning** | Supervised: TF-IDF + Naive Bayes classifier (compared with LR, SVM, RF, k-NN) with active learning for statement import. Unsupervised: DBSCAN merchant clustering, K-Means week types, Isolation Forest anomaly detection. Statistical recurring-aware forecaster with bootstrap uncertainty. Every model is compared against v1.0 and simple baselines in `EVALUATION.md`. |
| **User Experience (UX)** | High-DPI dark/light theme, non-blocking toast notifications, Indian Rupee formatting with Lakhs/Crores grouping, and paginated expense table. |
| **Evaluation** | Held-out test set, validation/test seed split for threshold tuning, rolling-origin forecast backtest, ablations against v1.0 (`python -m ml.evaluate`); unit tests via `python -m unittest discover tests -v`. |
