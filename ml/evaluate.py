"""
SmartSpend - Model evaluation.

    python -m ml.evaluate            # print report
    python -m ml.evaluate --write    # also write EVALUATION.md

1. Category classifier: accuracy on a held-out set (ml/data/category_test.csv) that was
   written separately from the training corpus, plus ablations (old model vs new).
2. Anomaly detector: synthetic anomalies injected into the last 30 days of demo data;
   precision / recall / false alarms per month. Thresholds are chosen on validation
   seeds and reported on different test seeds.
3. Forecaster: rolling-origin backtest. From every day in the past 3 complete months,
   predict the rest of that month's spend using only data up to that day.
4. Classifier algorithm comparison: LR vs SVM, Naive Bayes, Random Forest, k-NN on the
   same features.
5. Merchant clustering (DBSCAN): pairwise precision/recall against known merchants.
6. Weekly patterns (K-Means): silhouette vs a shuffled-data baseline, and agreement (ARI)
   with the week types planted in the demo generator.
7. Statement import with active learning: accuracy of the whole imported statement after
   N questions, for three question-picking strategies (simulated user).

Limitation: the transaction data is synthetic (the demo generator). These numbers show
the methods are sound and better than v1.0 on the same data; real accuracy has to be
measured on real user data (the classifier does this at retrain time).
"""

import argparse
import sys
import tempfile
import warnings
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import time

from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, classification_report, f1_score, log_loss,
                             silhouette_score)
from sklearn.model_selection import cross_val_predict
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import config  # noqa: E402
from database.db_manager import DatabaseManager  # noqa: E402
from database.seed_data import SeedDataManager  # noqa: E402
from ml import baselines  # noqa: E402
from ml.anomaly_detector import AnomalyDetector  # noqa: E402
from ml.category_classifier import CategoryClassifier, build_pipeline, load_corpus  # noqa: E402
from ml.recurring import find_recurring_patterns, match_pattern  # noqa: E402
from ml.spending_forecaster import SpendingForecaster  # noqa: E402
from ml.merchant_clustering import MerchantClusterer, learn_descriptive_words, merchant_core  # noqa: E402
from ml.spending_patterns import SpendingPatterns, weekly_features  # noqa: E402
from ml.synthetic import labelled_variants, sample_statement  # noqa: E402
from ml.active_learning import simulate  # noqa: E402
from services.statement_import import to_amount  # noqa: E402
from ml.text_utils import merchant_key  # noqa: E402

VAL_SEEDS = [101, 102]
TEST_SEEDS = [1, 2, 3, 4, 5]
TMP = Path(tempfile.mkdtemp())
out_lines = []


def emit(line: str = ""):
    print(line)
    out_lines.append(line)


def demo_history(seed: int) -> pd.DataFrame:
    db = DatabaseManager(TMP / f"demo_{seed}.db")
    SeedDataManager(db).load_demo_data(seed=seed)
    rows = db.fetch_all("SELECT title, amount, category, date FROM expenses WHERE category != 'Salary / Income'")
    df = pd.DataFrame(rows, columns=["title", "amount", "category", "date"])
    df["date"] = pd.to_datetime(df["date"])
    return df


# =====================================================================  1. classifier
def eval_classifier():
    emit("## 1. Category classifier")
    train, test = load_corpus("category_train.csv"), load_corpus("category_test.csv")
    Xtr, ytr = [t for t, _ in train], [c for _, c in train]
    Xte, yte = [t for t, _ in test], [c for _, c in test]
    emit(f"Training corpus: {len(train)} examples, 13 classes. Held-out test set: {len(test)} examples "
         f"(different phrasings, several unseen merchants).")
    emit()

    def acc(pred):
        return 100 * np.mean([p == y for p, y in zip(pred, yte)])

    legacy = baselines.legacy_classifier_pipeline().fit(Xtr, ytr)
    lr = build_pipeline(LogisticRegression(C=10, max_iter=3000, class_weight="balanced")).fit(Xtr, ytr)
    model_only = CategoryClassifier(model_path=TMP / "cat.joblib", use_rules=False)
    hybrid = CategoryClassifier(model_path=TMP / "cat.joblib", use_rules=True)

    rows = [
        ("v1.0 model (word TF-IDF + Naive Bayes), same new corpus", acc(legacy.predict(Xte))),
        ("Word + char TF-IDF + Logistic Regression (previous version)", acc(lr.predict(Xte))),
        ("Word + char TF-IDF + Naive Bayes", acc([model_only.predict(t)["predicted_category"] for t in Xte])),
        ("+ merchant rules (shipped)", acc([hybrid.predict(t)["predicted_category"] for t in Xte])),
    ]
    emit("| Model | Test accuracy |")
    emit("|---|---|")
    for name, a in rows:
        emit(f"| {name} | {a:.1f}% |")
    emit()

    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    classes = np.unique(ytr)
    for alpha in (0.03, 0.1, 0.3, 1.0):
        P = cross_val_predict(build_pipeline(MultinomialNB(alpha=alpha)), Xtr, ytr, cv=cv, method="predict_proba")
        emit(f"- 5-fold CV on training corpus, Naive Bayes alpha={alpha}: accuracy "
             f"{100 * np.mean(classes[P.argmax(1)] == np.array(ytr)):.1f}%, log-loss {log_loss(ytr, P, labels=classes):.3f}")
    emit("- alpha=0.1 is used (lowest log-loss). CV is lower than test accuracy because every training sentence is "
         "a distinct merchant/phrase, so each fold removes merchants entirely.")
    emit()

    preds = [hybrid.predict(t) for t in Xte]
    correct = np.array([p["predicted_category"] == y for p, y in zip(preds, yte)])
    rng = np.random.default_rng(0)
    boots = [correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(5000)]
    emit(f"- Shipped accuracy {100 * correct.mean():.1f}%, 95% bootstrap interval "
         f"{100 * np.percentile(boots, 2.5):.1f}–{100 * np.percentile(boots, 97.5):.1f}%. With {len(yte)} test items, "
         "differences smaller than about ±5 points between models are within noise.")
    thr = config.ML_CONFIG["suggestion_min_confidence"]
    shown = [(p["predicted_category"], y) for p, y in zip(preds, yte) if p["confidence"] >= thr]
    emit(f"- At the UI's {thr:.0f}% confidence threshold (chosen on CV, see section 4): suggestion shown for {100 * len(shown) / len(yte):.0f}% of "
         f"inputs, and {100 * np.mean([a == b for a, b in shown]):.1f}% of shown suggestions are correct.")
    emit()
    emit("Per-class results (shipped model):")
    emit("```")
    emit(classification_report(yte, [p["predicted_category"] for p in preds], digits=2, zero_division=0))
    emit("```")
    misses = [(t, y, p["predicted_category"]) for t, y, p in zip(Xte, yte, preds) if p["predicted_category"] != y]
    emit("Remaining errors: " + "; ".join(f"\"{t}\" ({y} → {p})" for t, y, p in misses))
    emit()


# =====================================================================  2. anomaly detector
def anomaly_case(seed: int):
    """Train on all but the last 30 days; test on the last 30 days + injected anomalies."""
    rng = np.random.default_rng(seed)
    df = demo_history(seed)
    cutoff = df["date"].max() - pd.Timedelta(days=30)
    train, test = df[df["date"] <= cutoff], df[df["date"] > cutoff].copy()
    planted = test["title"].isin(["Five Star Luxury Dinner & Drinks", "Apple Store - iPhone Purchase"])
    test["label"] = planted.values

    recurring = find_recurring_patterns(train)
    candidates = train[[match_pattern(recurring, t) is None for t in train["title"]]]
    merchants = [g for _, g in candidates.groupby(candidates["title"].map(merchant_key)) if len(g) >= 4]
    injected = []
    for _ in range(10):   # existing merchant, 2-6x its usual amount (and at least ₹500 more)
        g = merchants[rng.integers(len(merchants))]
        med = g["amount"].median()
        injected.append({"title": g["title"].iloc[0], "category": g["category"].iloc[0],
                         "amount": round(max(med * rng.uniform(2, 6), med + 500), 2)})
    cats = train.groupby("category")["amount"].median()
    for i in range(5):    # unseen merchant, 3-10x the category's typical amount
        cat = cats.index[rng.integers(len(cats))]
        injected.append({"title": f"Unknown Store {i}", "category": cat,
                         "amount": round(max(cats[cat] * rng.uniform(3, 10), cats[cat] + 500), 2)})
    for row in injected:
        row["date"] = cutoff + pd.Timedelta(days=int(rng.integers(1, 30)))
        row["label"] = True
    test = pd.concat([test, pd.DataFrame(injected)], ignore_index=True)
    return train, test


def score(flags, labels):
    flags, labels = np.asarray(flags), np.asarray(labels)
    tp, fp, fn = int((flags & labels).sum()), int((flags & ~labels).sum()), int((~flags & labels).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1, fp


def run_new(train, test, z=None, z_support=None, use_forest=True):
    det = AnomalyDetector(model_path=TMP / "anom.joblib")
    if z is not None:
        det.z_threshold = z
    if z_support is not None:
        det.z_support = z_support
    det.fit(train)
    if not use_forest:
        det.isolation_forest = None
    return [det.evaluate_transaction(r.amount, r.category, str(r.date.date()), title=r.title)["is_anomaly"]
            for r in test.itertuples()]


def eval_anomaly():
    emit("## 2. Anomaly detector")
    emit("Train on demo history up to 30 days ago; test on the last 30 days (~50 normal transactions incl. "
         "rent and SIP) plus the planted anomaly and 15 injected ones per seed: 10 at an existing merchant "
         "(2–6× its usual amount) and 5 at an unseen merchant (3–10× the category's usual amount).")
    emit()
    emit(f"Threshold grid on validation seeds {VAL_SEEDS} (z alone = robust z that flags on its own; "
         "z with ML = lower bar used when Isolation Forest also marks the transaction as an outlier):")
    emit()
    emit("| z alone | z with ML | Precision | Recall | F1 |")
    emit("|---|---|---|---|---|")
    val_cases = [anomaly_case(s) for s in VAL_SEEDS]
    labels = [l for _, te in val_cases for l in te["label"]]
    best = None
    for z in (3.0, 3.5, 4.0):
        for zs in (1.0, 1.5, 2.0, 2.5):
            flags = [f for tr, te in val_cases for f in run_new(tr, te, z=z, z_support=zs)]
            p, r, f1, _ = score(flags, labels)
            emit(f"| {z} | {zs} | {100 * p:.0f}% | {100 * r:.0f}% | {f1:.2f} |")
            key = (round(f1, 4), z, zs)   # ties -> stricter thresholds (fewer false alarms)
            if best is None or key > best:
                best = key
    emit()
    emit(f"Best on validation: z alone = {best[1]}, z with ML = {best[2]}. Config uses "
         f"{config.ML_CONFIG['robust_z_threshold']} and {config.ML_CONFIG['robust_z_with_ml_support']}.")
    emit()

    results = {"v1.0 (mean/std + IQR + Isolation Forest on raw features)": [],
               "New: robust statistics only": [], "New: robust statistics + Isolation Forest (shipped)": []}
    labels_all = []
    for seed in TEST_SEEDS:
        tr, te = anomaly_case(seed)
        legacy = baselines.LegacyAnomalyDetector().fit(tr)
        results["v1.0 (mean/std + IQR + Isolation Forest on raw features)"] += [
            legacy.is_anomaly(r.amount, r.category, r.date) for r in te.itertuples()]
        results["New: robust statistics only"] += run_new(tr, te, use_forest=False)
        results["New: robust statistics + Isolation Forest (shipped)"] += run_new(tr, te)
        labels_all += list(te["label"])
    n_months = len(TEST_SEEDS)
    emit(f"Results on test seeds {TEST_SEEDS} ({sum(labels_all)} anomalies, "
         f"{len(labels_all) - sum(labels_all)} normal transactions):")
    emit()
    emit("| Detector | Precision | Recall | F1 | False alarms / month |")
    emit("|---|---|---|---|---|")
    for name, flags in results.items():
        p, r, f1, fp = score(flags, labels_all)
        emit(f"| {name} | {100 * p:.0f}% | {100 * r:.0f}% | {f1:.2f} | {fp / n_months:.1f} |")
    emit()


# =====================================================================  3. forecaster
def backtest(seeds, fc):
    """Returns one row per forecast: errors of every method, interval hit, one-off flag."""
    methods = {
        "v1.0 Ridge (leaky rolling feature, recursive)": baselines.legacy_forecast_remaining,
        "Naive: trailing 56-day average": baselines.naive_forecast_remaining,
        "Ridge, lagged features, no leakage": baselines.ridge_lagged_forecast_remaining,
    }
    rows = []
    for seed in seeds:
        df = demo_history(seed)
        last = df["date"].max().date()
        m = (date(last.year, last.month, 1) - timedelta(days=1)).replace(day=1)
        for _ in range(3):
            m_end = baselines.month_end(m)
            for as_of in pd.date_range(m, m_end - timedelta(days=1)).date:
                future = df[(df["date"].dt.date > as_of) & (df["date"].dt.date <= m_end)]
                actual = float(future["amount"].sum())
                row = {"actual": actual, "one_off": bool(future["title"].isin(
                    ["Five Star Luxury Dinner & Drinks", "Apple Store - iPhone Purchase"]).any())}
                for name, f in methods.items():
                    row[name] = abs(f(df, as_of, m_end) - actual)
                res = fc.forecast_period(df, as_of, m_end)
                row[SHIPPED] = abs(res["expected_total"] - actual)
                row["covered"] = res["p10"] <= actual <= res["p90"]
                rows.append(row)
            m = (m - timedelta(days=1)).replace(day=1)
    return pd.DataFrame(rows)


SHIPPED = "New: recurring schedule + weekday profile (shipped)"


def eval_forecast():
    emit("## 3. Spending forecaster")
    emit("Rolling-origin backtest: for every day in the 3 most recent complete months, predict the rest of "
         "that month's spending using only data up to that day (what the app shows).")
    emit()
    emit(f"Range method chosen on validation seeds {VAL_SEEDS} (P10–P90 coverage, months without a one-off "
         "purchase; target 80%):")
    emit()
    emit("| Bootstrap variant | Coverage |")
    emit("|---|---|")
    for variant, label in (("day", "Resample single days"), ("day+level", "Days + resampled spending level (shipped)"),
                           ("week", "Resample whole weeks (block bootstrap)"), ("week+level", "Whole weeks + level")):
        v = backtest(VAL_SEEDS, SpendingForecaster(n_sims=500, bootstrap=variant))
        emit(f"| {label} | {100 * v.loc[~v.one_off, 'covered'].mean():.0f}% |")
    emit()
    emit("- Resampling whole weeks was tried because spending is correlated within a week; it did not improve "
         "coverage, so the simpler method is kept. All variants stay below 80%: the range is overconfident.")
    emit()
    fc = SpendingForecaster(n_sims=500)
    res = backtest(TEST_SEEDS, fc)
    names = [c for c in res.columns if c not in ("actual", "one_off", "covered")]
    normal = res[~res.one_off]
    emit(f"Test seeds {TEST_SEEDS}: {len(res)} forecasts; {len(normal)} in months without a one-off purchase "
         f"(average actual remaining-month spend ₹{normal.actual.mean():,.0f}).")
    emit()
    emit("| Method | Median abs. error | Mean abs. error | Mean error, % of avg. actual |")
    emit("|---|---|---|---|")
    for name in names:
        e = normal[name]
        emit(f"| {name} | ₹{e.median():,.0f} | ₹{e.mean():,.0f} | {100 * e.mean() / normal.actual.mean():.0f}% |")
    emit()
    emit(f"- P10–P90 range contains the actual value in {100 * normal.covered.mean():.0f}% of forecasts "
         f"(target 80%).")
    spikes = res[res.one_off]
    emit(f"- {len(spikes)} forecasts fall in months containing a planted one-off purchase (₹14,500 dinner / "
         f"₹79,900 phone). No method can predict those: shipped model's mean error there is "
         f"₹{spikes[SHIPPED].mean():,.0f}, and its range covers the actual {100 * spikes.covered.mean():.0f}% "
         f"of the time. The anomaly detector, not the forecaster, is what reports such purchases.")
    emit("- The v1.0 forecaster's mean error is dominated by runaway forecasts: its rolling feature is fed "
         "its own predictions, and after a large purchase the coefficient above 1 makes it grow every day.")
    emit()


# =====================================================================  4. algorithm comparison
def eval_algorithms():
    emit("## 4. Classifier algorithm comparison")
    emit("Same features for every model (word 1–2 gram + char 2–5 gram TF-IDF), same training and test "
         "sets, no merchant rules, so only the algorithm differs.")
    emit()
    train, test = load_corpus("category_train.csv"), load_corpus("category_test.csv")
    Xtr, ytr = [t for t, _ in train], [c for _, c in train]
    Xte, yte = [t for t, _ in test], np.array([c for _, c in test])
    candidates = {
        "Logistic Regression": LogisticRegression(C=10, max_iter=3000, class_weight="balanced"),
        "Linear SVM (LinearSVC)": LinearSVC(C=1.0, class_weight="balanced"),
        "Multinomial Naive Bayes (shipped)": MultinomialNB(alpha=0.1),
        "Complement Naive Bayes": ComplementNB(alpha=0.3),
        "Random Forest (300 trees)": RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1),
        "k-Nearest Neighbours (k=5, cosine)": KNeighborsClassifier(n_neighbors=5, metric="cosine"),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    classes = np.unique(ytr)
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(yte), len(yte)) for _ in range(2000)]
    emit("Model selection uses only the training set (5-fold CV): accuracy first, then log-loss, a measure of "
         "how trustworthy the confidence values are (lower is better). The test set is reported, not used to choose.")
    emit()
    emit("| Algorithm | CV accuracy | CV log-loss | Test accuracy (95% CI) | Test macro F1 | Train time |")
    emit("|---|---|---|---|---|---|")
    curves = {}
    for name, clf in candidates.items():
        pipe = build_pipeline(clf)
        if hasattr(clf, "predict_proba"):
            P = cross_val_predict(pipe, Xtr, ytr, cv=cv, method="predict_proba")
            cv_acc, ll = np.mean(classes[P.argmax(1)] == np.array(ytr)), f"{log_loss(ytr, P, labels=classes):.3f}"
            curves[name] = (P.max(1), classes[P.argmax(1)] == np.array(ytr))
        else:
            cv_acc, ll = cross_val_score(pipe, Xtr, ytr, cv=cv).mean(), "n/a (no probabilities)"
        start = time.perf_counter()
        pipe.fit(Xtr, ytr)
        fit_s = time.perf_counter() - start
        pred = pipe.predict(Xte)
        correct = pred == yte
        lo, hi = np.percentile([correct[i].mean() for i in idx], [2.5, 97.5])
        emit(f"| {name} | {100 * cv_acc:.1f}% | {ll} | {100 * correct.mean():.1f}% ({100 * lo:.0f}–{100 * hi:.0f}) | "
             f"{f1_score(yte, pred, average='macro'):.3f} | {fit_s:.2f}s |")
    emit()
    emit("- Logistic Regression, Linear SVM and both Naive Bayes variants tie on CV accuracy (within ~1 point); "
         "Random Forest and k-NN are clearly worse on sparse text features.")
    emit("- Among the tied models, Multinomial Naive Bayes has the lowest log-loss, so its confidence values are "
         "the most trustworthy. Logistic Regression is under-confident (average confidence well below its accuracy).")
    emit("- The original v1.0 also used Naive Bayes; its 62% came from having only 72 training sentences and "
         "word-only features, not from the algorithm.")
    emit()
    emit("Choosing the confidence threshold (CV, shipped model): share of inputs that get a suggestion, and how "
         "many of those are correct:")
    emit()
    emit("| Threshold | Shown | Correct when shown |")
    emit("|---|---|---|")
    conf, ok = curves["Multinomial Naive Bayes (shipped)"]
    for t in (0.3, 0.4, 0.5, 0.6, 0.7):
        m = conf >= t
        emit(f"| {t:.0%} | {100 * m.mean():.0f}% | {100 * ok[m].mean():.1f}% |")
    lr_conf, lr_ok = curves["Logistic Regression"]
    m = lr_conf >= 0.3
    emit()
    emit(f"- 60% is used: more suggestions and more correct ones than the previous Logistic Regression setup at "
         f"30% ({100 * m.mean():.0f}% shown, {100 * lr_ok[m].mean():.1f}% correct).")
    emit()


# =====================================================================  5. merchant clustering
def pairwise(pred, true):
    pred, true = np.asarray(pred), np.asarray(true)
    iu = np.triu_indices(len(true), 1)
    same_p, same_t = (pred[:, None] == pred[None, :])[iu], (true[:, None] == true[None, :])[iu]
    tp = (same_p & same_t).sum()
    p, r = tp / max(same_p.sum(), 1), tp / max(same_t.sum(), 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def eval_merchants():
    emit("## 5. Merchant clustering (DBSCAN)")
    emit("Labelled data: 56 merchants × 8 bank/UPI-style spellings per seed (UPI strings, POS codes, "
         "'SWIGGY*BLR', 'Ltd' suffixes, typos, user-typed descriptions), including look-alikes that must stay "
         "apart: Swiggy / Swiggy Instamart, Jio / JioMart / JioCinema / Ajio, Tata Power / Tata Play / Tata Cliq.")
    emit()
    emit(f"eps sweep on validation seeds {VAL_SEEDS} (pairwise F1):")
    emit()
    emit("| eps | " + " | ".join(f"seed {s}" for s in VAL_SEEDS) + " |")
    emit("|---|" + "---|" * len(VAL_SEEDS))
    for eps in (0.2, 0.3, 0.4, 0.5):
        row = []
        for seed in VAL_SEEDS:
            data = labelled_variants(8, seed)
            X, y = [t for t, _ in data], [b for _, b in data]
            c = MerchantClusterer(eps).fit(X)
            row.append(f"{pairwise([c.canonical(t) for t in X], y)[2]:.3f}")
        emit(f"| {eps} | " + " | ".join(row) + " |")
    emit()
    rows = {"Exact name (v1.0 behaviour)": [], "Text cleaning + learned descriptive words": [],
            f"+ DBSCAN + typo & bank-name passes, eps={config.ML_CONFIG['merchant_cluster_eps']} (shipped)": []}
    for seed in TEST_SEEDS:
        data = labelled_variants(8, seed)
        X, y = [t for t, _ in data], [b for _, b in data]
        desc = learn_descriptive_words(X)
        c = MerchantClusterer().fit(X)
        preds = [[merchant_key(t) for t in X], [merchant_core(t, desc) for t in X], [c.canonical(t) for t in X]]
        for (name, store), pred in zip(rows.items(), preds):
            store.append((*pairwise(pred, y), adjusted_rand_score(y, pred)))
    emit(f"Test seeds {TEST_SEEDS}:")
    emit()
    emit("| Method | Precision | Recall | F1 | Adjusted Rand Index |")
    emit("|---|---|---|---|---|")
    for name, vals in rows.items():
        p, r, f, ari = np.mean(vals, axis=0)
        emit(f"| {name} | {100 * p:.1f}% | {100 * r:.1f}% | {f:.3f} | {ari:.3f} |")
    emit()
    emit("- Precision = merged titles that really are one merchant; recall = spellings of one merchant that "
         "end up together. Wrong merges are worse than missed ones (they mix two merchants' histories), so "
         "eps favours precision.")
    emit()


# =====================================================================  6. weekly patterns
def _weeks_and_truth(seed):
    db = DatabaseManager(TMP / f"weeks_{seed}.db")
    mgr = SeedDataManager(db)
    mgr.load_demo_data(seed=seed)
    rows = db.fetch_all("SELECT title, amount, category, date FROM expenses")
    df = pd.DataFrame(rows, columns=["title", "amount", "category", "date"])
    df["date"] = pd.to_datetime(df["date"])
    return df, {pd.Timestamp(k): v for k, v in mgr.last_week_types.items()}


def _category_share_features(df):
    """The first design: share of spend in each of the 13 categories (kept for comparison)."""
    d = df[df["category"] != "Salary / Income"].copy()
    d["week"] = (d["date"] - pd.to_timedelta(d["date"].dt.dayofweek, unit="D")).dt.normalize()
    piv = d.pivot_table(index="week", columns="category", values="amount", aggfunc="sum", fill_value=0.0)
    tot = piv.sum(axis=1)
    out = piv.div(tot, axis=0)
    out["total"] = np.log1p(tot)
    return out.iloc[1:-1]


def eval_patterns():
    emit("## 6. Weekly spending patterns (K-Means)")
    emit("The demo generator plants week types (60% normal, 20% party weekend, 20% grocery stock-up; individual "
         "amounts stay normal). This tests whether K-Means can recover known structure; it cannot show the "
         "groups are meaningful on real data.")
    emit()
    seeds = TEST_SEEDS + [6, 7, 8, 9, 10]
    results = {"13 category shares (first design)": [], "Broad groups + weekend share + counts (shipped)": []}
    null_sil, found, aris, sils = [], 0, [], []
    rng = np.random.default_rng(0)
    for seed in seeds:
        df, truth = _weeks_and_truth(seed)
        for name, feats in (("13 category shares (first design)", _category_share_features(df)),
                            ("Broad groups + weekend share + counts (shipped)", weekly_features(df))):
            X = feats.copy()
            if "total" in X and X["total"].max() > 50:
                X["total"] = np.log1p(X["total"])
            Z = StandardScaler().fit_transform(X.values)
            best = max(((silhouette_score(Z, (km := KMeans(k, n_init=20, random_state=0).fit(Z)).labels_), k,
                         km.labels_) for k in range(2, 6)), key=lambda b: b[0])
            t = [truth.get(w, "normal") for w in feats.index]
            results[name].append((best[0], adjusted_rand_score(t, best[2])))
            if name.endswith("(shipped)"):
                shuffled = np.column_stack([rng.permutation(col) for col in Z.T])
                null_sil.append(max(silhouette_score(shuffled, KMeans(k, n_init=20, random_state=0)
                                                     .fit(shuffled).labels_) for k in range(2, 6)))
        sp = SpendingPatterns()
        if sp.fit(df)["status"] == "fitted":
            found += 1
            sils.append(sp.silhouette)
            aris.append(adjusted_rand_score([truth.get(w, "normal") for w in sp.weeks.index], sp.weeks["cluster"]))
    emit(f"{len(seeds)} demo datasets (~25 weeks each):")
    emit()
    emit("| Features | Mean best silhouette | Mean ARI vs planted week types |")
    emit("|---|---|---|")
    for name, vals in results.items():
        sil, ari = np.mean(vals, axis=0)
        emit(f"| {name} | {sil:.3f} | {ari:.2f} |")
    emit(f"| Shuffled features (no structure, for reference) | {np.mean(null_sil):.3f} | – |")
    emit()
    emit(f"- With the shipped features, weeks show structure (silhouette ≥ "
         f"{config.ML_CONFIG['pattern_min_silhouette']}) in {found} of {len(seeds)} datasets"
         + (f"; there, agreement with the planted types averages ARI {np.mean(aris):.2f}." if aris else "."))
    emit("- In the others the app shows no week types rather than inventing them. ARI 0 = chance, 1 = perfect, "
         "so K-Means recovers the planted habits only partially: party weeks are found more reliably than "
         "stock-up weeks, which a single large grocery haul can mimic.")
    emit()


# =====================================================================  7. active learning
def _statement(seed):
    raw = sample_statement(seed)
    st = pd.DataFrame({
        "date": pd.to_datetime(raw["Date"], dayfirst=True), "description": raw["Narration"],
        "amount": [to_amount(w) or to_amount(d) for w, d in zip(raw["Withdrawal Amt."], raw["Deposit Amt."])],
        "type": ["debit" if w else "credit" for w in raw["Withdrawal Amt."]],
    })
    return st, list(raw["_truth"])


def eval_active_learning():
    emit("## 7. Statement import with active learning")
    emit("Synthetic 3-month bank statements (~200 rows, ~35 merchants: known ones like Swiggy and Uber, unseen ones "
         "like Chaayos, BluSmart, Croma, person-to-person UPI, ATM, salary, rent, SIP, and traps such as "
         "'District by Zomato', an events app). A simulated user answers every question correctly. Accuracy = share "
         "of all statement rows whose final category is right.")
    emit()
    budgets = [0, 1, 3, 5, 10, 20]
    labels = {"shipped": "Merchant groups, most total uncertainty first, answers propagated (shipped)",
              "row": "Single rows, lowest confidence first (classic uncertainty sampling)",
              "random": "Merchant groups in random order, answers propagated"}
    curves = {k: [] for k in labels}
    for seed in TEST_SEEDS:
        st, truth = _statement(seed)
        for k in labels:
            curves[k].append(simulate(st, truth, k, budget=max(budgets), seed=seed))
    emit(f"Test statements (seeds {TEST_SEEDS}):")
    emit()
    emit("| Questions asked | " + " | ".join(str(b) for b in budgets) + " |")
    emit("|---|" + "---|" * len(budgets))
    for k, name in labels.items():
        c = np.mean(curves[k], axis=0)
        emit(f"| {name} | " + " | ".join(f"{100 * c[b]:.1f}%" for b in budgets) + " |")
    emit()
    first = np.mean(curves["shipped"], axis=0)
    emit(f"- With no questions the app already gets {100 * first[0]:.0f}% right (merchant rules + classifier). Five "
         f"well-chosen questions reach {100 * first[5]:.0f}%; random questions barely help, because most merchants "
         "are already right.")
    emit("- Asking per merchant matters most early on: one answer labels every row of that merchant.")
    emit("- Design choices validated on seeds 101–102: at most 3 spellings per answer go into retraining (more skewed "
         "the class priors and made other predictions worse), answers count once (weight 1 beat 3), and a review mode "
         "continues past the uncertain merchants to catch confident mistakes.")
    emit("- Retraining on a few new rows can flip 1–2 borderline predictions elsewhere, which is why the random "
         "strategy can dip after its first answer.")
    emit()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="write EVALUATION.md in the project root")
    args = parser.parse_args()
    emit("# SmartSpend model evaluation")
    emit()
    emit("Generated by `python -m ml.evaluate`. Data is the synthetic demo generator with different seeds; "
         "see the limitations at the end.")
    emit()
    eval_classifier()
    eval_anomaly()
    eval_forecast()
    eval_algorithms()
    eval_merchants()
    eval_patterns()
    eval_active_learning()
    emit("## Limitations")
    emit("- Transactions are synthetic, so absolute numbers will differ on real data. The comparisons are fair "
         "because every method sees identical data.")
    emit("- The classifier's test set was written by hand, separately from the training set. The app also "
         "reports accuracy on the user's own most recent entries when retraining (needs 100+ entries).")
    emit("- The forecast range is too narrow: P10–P90 covers roughly 65–72% of outcomes instead of 80%, and "
         "resampling whole weeks did not fix it.")
    emit("- Merchant clustering and week patterns are evaluated on generated data with planted ground truth; "
         "they show the methods can recover known structure, not that they will on every real statement.")
    emit("- Injected anomalies are large overspends, the type the detector targets. Subtler fraud patterns "
         "(many small charges, unusual times) are not covered.")
    if args.write:
        path = Path(__file__).resolve().parent.parent / "EVALUATION.md"
        path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
