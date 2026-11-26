"""
SmartSpend - Web demo (Streamlit).

    streamlit run streamlit_app.py

Same ML and business logic as the desktop app (ml/, services/, database/); only the screens
differ. Every visitor gets a private, temporary database with demo data that disappears
when the browser tab closes. For real finances, use the desktop app (main.py), which keeps
data on your own computer.
"""

import datetime as dt
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="SmartSpend · AI Expense Tracker", page_icon="💸", layout="wide")

import config  # noqa: E402
from database.db_manager import DatabaseManager  # noqa: E402
from database.seed_data import SeedDataManager  # noqa: E402
from ml.active_learning import ActiveLabeler  # noqa: E402
from ml.anomaly_detector import AnomalyDetector  # noqa: E402
from ml.category_classifier import CategoryClassifier  # noqa: E402
from ml.merchant_clustering import MerchantClusterer  # noqa: E402
from ml.spending_forecaster import SpendingForecaster  # noqa: E402
from ml.spending_patterns import SpendingPatterns  # noqa: E402
from ml.synthetic import write_sample_statement_csv  # noqa: E402
from services.budget_service import BudgetService  # noqa: E402
from services.expense_service import ExpenseService  # noqa: E402
from services.settings_service import SettingsService  # noqa: E402
from services.statement_import import (StatementError, guess_payment_method, parse_statement,  # noqa: E402
                                       remove_already_imported, summarise)

ROOT = Path(__file__).resolve().parent
REPO_URL = "https://github.com/maansi1004/SmartSpend"   # <- put your GitHub repo link here
LOW_CONFIDENCE = 40.0   # below this, the model's guess is not presented as the default answer


# ---------------------------------------------------------------------------------------- session
def init_session() -> None:
    """One private database + models per visitor, filled with demo data."""
    if "db" in st.session_state:
        return
    with st.spinner("Setting up your private demo (sample data, ML models)…"):
        work = Path(tempfile.mkdtemp(prefix="smartspend_"))
        db = DatabaseManager(work / "smartspend.db")
        SeedDataManager(db).load_demo_data()
        detector = AnomalyDetector(model_path=work / "anomaly.joblib")
        detector.scan_and_tag_database(db)
        classifier = CategoryClassifier(model_path=work / "category.joblib")
    st.session_state.update(work=work, db=db, detector=detector, classifier=classifier,
                            labeler=None, import_key=None, review=False, last_import=None)


def services():
    db = st.session_state.db
    return db, ExpenseService(db), BudgetService(db), SettingsService(db)


def history_df(db) -> pd.DataFrame:
    rows = db.fetch_all("SELECT title, amount, category, date FROM expenses "
                        "WHERE category != 'Salary / Income' AND amount > 0;")
    df = pd.DataFrame([dict(r) for r in rows], columns=["title", "amount", "category", "date"])
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df.dropna(subset=["date"])


# ---------------------------------------------------------------------------------------- pages
def page_dashboard():
    db, expenses, budgets, settings = services()
    fmt = settings.format_currency
    st.title("Your financial overview")

    df = history_df(db)
    today = dt.date.today()
    month = df[(df["date"].dt.year == today.year) & (df["date"].dt.month == today.month)]
    summary = budgets.get_overall_budget_summary()
    anomalies = expenses.get_all_anomalies()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Spent this month", fmt(month["amount"].sum()))
    c2.metric("Daily average", fmt(month["amount"].sum() / max(today.day, 1)))
    if summary["total_budget"] > 0:
        c3.metric("Budget used (budgeted categories)", f"{summary['overall_pct']:.0f}%",
                  f"{fmt(summary['total_spent'])} of {fmt(summary['total_budget'])}", delta_color="off")
    else:
        c3.metric("Budget used", "No budget set")
    c4.metric("Unusual transactions", len(anomalies))

    left, right = st.columns(2)
    with left:
        st.subheader("Monthly spending")
        monthly = pd.DataFrame(expenses.get_monthly_spending(6))
        if not monthly.empty:
            st.bar_chart(monthly.set_index("month_year")["total_amount"], y_label="₹")
    with right:
        st.subheader("This month by category")
        if not month.empty:
            st.bar_chart(month.groupby("category")["amount"].sum().sort_values(ascending=False), y_label="₹")

    st.subheader("Budgets this month")
    status = budgets.get_budget_status()
    if status:
        table = pd.DataFrame(status)[["category_name", "spent_amount", "limit_amount", "percentage_used", "status"]]
        table.columns = ["Category", "Spent (₹)", "Limit (₹)", "Used", "Status"]
        st.dataframe(table, hide_index=True, use_container_width=True, column_config={
            "Used": st.column_config.ProgressColumn("Used", min_value=0, max_value=100, format="%.0f%%")})
    else:
        st.caption("No budgets set for this month.")

    st.subheader("Recent transactions")
    recent = pd.DataFrame(expenses.get_expenses(limit=10))
    if not recent.empty:
        st.dataframe(recent[["date", "title", "category", "amount", "payment_method"]],
                     hide_index=True, use_container_width=True)


def page_expenses():
    db, expenses, _, settings = services()
    classifier, detector = st.session_state.classifier, st.session_state.detector
    st.title("Expenses")

    with st.expander("➕ Add an expense (with live AI category suggestion and anomaly check)", expanded=True):
        title = st.text_input("What did you spend on?", placeholder="e.g. Swiggy biryani, Shell petrol, Apollo medicines")
        categories = [c["name"] for c in expenses.get_categories()]
        suggested = None
        if title.strip():
            pred = classifier.predict(title)
            if pred["confidence"] >= config.ML_CONFIG["suggestion_min_confidence"] and \
                    pred["predicted_category"] in categories:
                suggested = pred["predicted_category"]
                st.success(f"🤖 AI suggests **{suggested}** ({pred['confidence']:.0f}% sure)")
            else:
                st.info(f"🤖 Not sure about this one (best guess {pred['predicted_category']}, "
                        f"{pred['confidence']:.0f}%). Please pick a category.")
        c1, c2, c3, c4 = st.columns(4)
        category = c1.selectbox("Category", categories,
                                index=categories.index(suggested) if suggested else 0)
        amount = c2.number_input("Amount (₹)", min_value=0.0, step=50.0)
        date = c3.date_input("Date", value=dt.date.today())
        method = c4.selectbox("Payment method", config.PAYMENT_METHODS)
        check = None
        if title.strip() and amount > 0:
            check = detector.evaluate_transaction(amount, category, date.strftime("%Y-%m-%d"),
                                                  settings.get_currency_symbol(), title=title)
            if check["is_anomaly"]:
                st.warning(f"⚠️ Unusual ({check['severity']}): {check['reason']}")
        if st.button("Add expense", type="primary", disabled=not (title.strip() and amount > 0)):
            expenses.add_expense(title, amount, category, date.strftime("%Y-%m-%d"), method,
                                 is_anomaly=int(bool(check and check["is_anomaly"])),
                                 anomaly_reason=check["reason"] if check and check["is_anomaly"] else None)
            st.success(f"Added {title} ({settings.format_currency(amount)}).")

    c1, c2 = st.columns([2, 1])
    search = c1.text_input("Search", placeholder="title, notes or payment method")
    cat = c2.selectbox("Category filter", ["All"] + [c["name"] for c in expenses.get_categories(include_income=True)])
    rows = pd.DataFrame(expenses.get_expenses(search=search or None, category=None if cat == "All" else cat,
                                              limit=300))
    st.caption(f"Showing {len(rows)} most recent matching transactions.")
    if not rows.empty:
        rows["⚠️"] = rows["is_anomaly"].map({1: "⚠️", 0: ""})
        st.dataframe(rows[["date", "title", "category", "amount", "payment_method", "⚠️"]],
                     hide_index=True, use_container_width=True)


def _start_import(path: Path, name: str):
    db, expenses, *_ = services()
    try:
        df = parse_statement(path)
    except StatementError as e:
        st.error(str(e))
        return
    df, already = remove_already_imported(df, db)
    if df.empty:
        st.info(f"All {already} transactions in this file are already imported.")
        return
    known = db.fetch_all("SELECT title, notes, category FROM expenses "
                         "WHERE is_demo = 0 AND (label_source IS NULL OR label_source != 'model')")
    with st.spinner("Grouping merchants and categorising…"):
        st.session_state.labeler = ActiveLabeler(df, [f"{r['title']} {r['notes'] or ''}".strip() for r in known],
                                                 [r["category"] for r in known])
    info = summarise(df)
    st.session_state.import_info = (f"**{name}**: {info['count']} new transactions ({info['debits']} payments, "
                                    f"{info['credits']} credits) from {info['start']} to {info['end']}"
                                    + (f"; {already} already imported were skipped." if already else "."))
    st.session_state.import_name = name
    st.session_state.review = False


def page_import():
    db, expenses, _, settings = services()
    st.title("📄 Import a bank statement")
    st.caption("The app categorises what it's sure about and asks only about the most uncertain merchants. "
               "One answer applies to every transaction of that merchant, and the model retrains after each answer.")
    st.warning("This is a public demo. **Don't upload your real bank statement here**: use the sample, or the "
               "desktop app, which keeps your data on your computer.")

    if st.session_state.last_import:
        st.success(st.session_state.last_import)

    c1, c2 = st.columns([2, 1])
    uploaded = c1.file_uploader("CSV or Excel statement", type=["csv", "xlsx", "xls"])
    if c2.button("Use the sample statement", use_container_width=True):
        path = st.session_state.work / "sample_bank_statement.csv"
        write_sample_statement_csv(path, seed=7)
        st.session_state.import_key = ("sample", path.stat().st_size)
        st.session_state.last_import = None
        _start_import(path, "sample_bank_statement.csv")
    if uploaded is not None:
        key = (uploaded.name, uploaded.size)
        if key != st.session_state.import_key:
            path = st.session_state.work / f"upload{Path(uploaded.name).suffix.lower()}"
            path.write_bytes(uploaded.getvalue())
            st.session_state.import_key = key
            st.session_state.last_import = None
            _start_import(path, uploaded.name)

    lab = st.session_state.labeler
    if lab is None:
        return

    s = lab.stats()
    st.markdown(st.session_state.import_info)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Merchants", s["merchants"])
    m2.metric("Sure about", s["auto_confident"])
    m3.metric("You labelled", f"{s['answered']} (+{s['propagated']})")
    m4.metric("Still unsure", s["uncertain"])

    q = lab.next_question(review=st.session_state.review)
    with st.container(border=True):
        if q is None and not st.session_state.review:
            st.success("✓ All uncertain merchants are categorised. You can import now.")
            if st.button("Review the rest (least confident first)"):
                st.session_state.review = True
                st.rerun()
        elif q is None:
            st.success("✓ Every merchant has been reviewed.")
        else:
            st.caption("Is this right?" if st.session_state.review else "Which category is this?")
            st.subheader(q["merchant"])
            st.caption(q["example"])
            kind = "received" if q["type"] == "credit" else "spent"
            st.write(f"{q['rows']} transaction(s) · ₹{q['total']:,.2f} {kind} · "
                     f"{q['first_date']:%d %b} – {q['last_date']:%d %b}")
            unsure = (f"; unsure about {q['unsure_rows']} of {q['rows']}" if 0 < q["unsure_rows"] < q["rows"] else "")
            if q["confidence"] >= LOW_CONFIDENCE:
                st.markdown(f"**My guess: {q['guess']}** ({q['confidence']:.0f}% sure{unsure})")
            else:
                st.markdown(f"**I'm not sure ({q['confidence']:.0f}%). Pick one:**")
            cols = st.columns(len(q["suggestions"]))
            for i, (col, cat) in enumerate(zip(cols, q["suggestions"])):
                primary = i == 0 and q["confidence"] >= LOW_CONFIDENCE
                if col.button(cat, key=f"s_{q['merchant']}_{i}", type="primary" if primary else "secondary",
                              use_container_width=True):
                    lab.answer(q["merchant"], cat)
                    st.rerun()
            cats = [c["name"] for c in expenses.get_categories(include_income=True)]
            o1, o2 = st.columns([3, 1])
            other = o1.selectbox("Other category", cats, key=f"o_{q['merchant']}", label_visibility="collapsed")
            if o2.button("Use this", key=f"u_{q['merchant']}", use_container_width=True):
                lab.answer(q["merchant"], other)
                st.rerun()
            b1, b2 = st.columns(2)
            if b1.button("Not sure – ask later", key=f"d_{q['merchant']}", use_container_width=True):
                lab.defer(q["merchant"])
                st.rerun()
            if b2.button("Don't import these", key=f"k_{q['merchant']}", use_container_width=True):
                lab.skip(q["merchant"])
                st.rerun()
            st.caption("Use “Don't import” for transfers between your own accounts and credit-card bill payments.")

    if st.button(f"Import {s['total'] - s['skipped']} transactions", type="primary"):
        with st.spinner("Importing, retraining and re-scanning for anomalies…"):
            rows = lab.results()
            for r in rows.itertuples():
                expenses.add_expense(title=r.description[:200], amount=float(r.amount), category=r.category,
                                     date=r.date.strftime("%Y-%m-%d"), payment_method=guess_payment_method(r.description),
                                     notes=f"Imported from {st.session_state.import_name}", is_demo=0,
                                     label_source=r.label_source)
            stats = st.session_state.classifier.train_on_database(db)
            flagged = st.session_state.detector.scan_and_tag_database(db, settings.get_currency_symbol())
        msg = f"Imported {len(rows)} transactions after {s['questions']} question(s); {flagged} unusual overall."
        if stats.get("holdout_accuracy") is not None:
            msg += (f" Classifier accuracy on your {stats['holdout_size']} most recent labelled entries: "
                    f"{stats['holdout_accuracy']}%.")
        st.session_state.update(labeler=None, last_import=msg)
        st.rerun()


def page_insights():
    db, expenses, _, settings = services()
    fmt = settings.format_currency
    st.title("🧠 AI Insights")
    t1, t2, t3, t4, t5 = st.tabs(["Month-end forecast", "Unusual spending", "Category classifier",
                                  "Merchant groups (DBSCAN)", "Week patterns (K-Means)"])

    with t1:
        res = SpendingForecaster().generate_forecast(db, currency_sym=settings.get_currency_symbol())
        if not res["is_sufficient"]:
            st.info(res["message"])
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Spent so far", fmt(res["spent_so_far"]))
            c2.metric("Projected month-end", fmt(res["projected_month_end"]),
                      f"{fmt(res['projected_low'])} – {fmt(res['projected_high'])}", delta_color="off")
            c3.metric("Recurring still due", fmt(res["recurring_remaining"]))
            c4.metric("Budget risk", res["budget_risk"])
            box = st.error if "High" in res["budget_risk"] else (st.warning if "Moderate" in res["budget_risk"] else st.info)
            box(res["risk_desc"])
            daily = pd.DataFrame(res["forecast_daily"])
            if not daily.empty:
                chart = daily.set_index("day")[["predicted_amount", "lower_bound", "upper_bound"]]
                chart.columns = ["Expected", "Low (P10)", "High (P90)"]
                st.line_chart(chart, y_label="₹ per day", x_label="Day of month")
            st.caption("Recurring payments are scheduled on their due dates; everyday spending comes from your "
                       "weekday pattern; the range comes from 2,000 bootstrap simulations.")

    with t2:
        if st.button("↻ Re-scan all transactions"):
            n = st.session_state.detector.scan_and_tag_database(db, settings.get_currency_symbol())
            st.toast(f"{n} unusual transactions flagged")
        anomalies = expenses.get_all_anomalies()
        if not anomalies:
            st.success("No unusual spending detected.")
        for a in anomalies:
            st.error(f"**{a['title']}** · {a['date']} · {a['category']} · **{fmt(a['amount'])}**\n\n"
                     f"{a['anomaly_reason'] or 'Unusual for this merchant or category.'}")
        st.caption("Recurring payments (rent, SIP) are recognised and not flagged. Each payment is compared with "
                   "the same merchant's history (median & MAD), with an Isolation Forest as second opinion.")

    with t3:
        text = st.text_input("Type any transaction note", placeholder="e.g. UPI/DR/402918/ZOMATO LTD/ICIC")
        if text.strip():
            pred = st.session_state.classifier.predict(text)
            source = "merchant lookup" if pred.get("source") == "merchant_rule" else "Naive Bayes model"
            st.markdown(f"**{pred['predicted_category']}** ({pred['confidence']:.0f}% sure, via {source})")
            for p in pred["top_predictions"]:
                st.progress(min(1.0, p["confidence"] / 100), text=f"{p['category']}: {p['confidence']:.1f}%")

    with t4:
        df = history_df(db)
        if df.empty:
            st.info("No transactions yet.")
        else:
            clusterer = MerchantClusterer().fit(df["title"])
            df["merchant"] = df["title"].map(clusterer.canonical)
            stats = (df.groupby("merchant")
                     .agg(spent=("amount", "sum"), transactions=("amount", "size"), spellings=("title", "nunique"))
                     .sort_values("spent", ascending=False).reset_index())
            stats["examples"] = [" | ".join(df.loc[df["merchant"] == m, "title"].drop_duplicates().head(3))
                                 for m in stats["merchant"]]
            st.write(f"{df['title'].nunique()} different titles grouped into **{len(stats)} merchants**.")
            st.dataframe(stats, hide_index=True, use_container_width=True)

    with t5:
        df = history_df(db)
        patterns = SpendingPatterns()
        res = patterns.fit(df) if not df.empty else {"status": "insufficient_data", "weeks": 0,
                                                      "required": patterns.min_weeks}
        if res["status"] == "insufficient_data":
            st.info(f"Needs {res['required']} complete weeks of spending; you have {res['weeks']}.")
        elif res["status"] == "no_structure":
            st.info(f"Your {res['weeks']} weeks look alike: no distinct week types "
                    f"(best silhouette {res['silhouette']}, needs ≥ {patterns.min_silhouette}). "
                    "Showing nothing is better than inventing groups.")
        else:
            st.write(f"K-Means found **{res['k']} week types** across {res['weeks']} weeks "
                     f"(silhouette {res['silhouette']}).")
            current = patterns.classify_current_week(df)
            if current:
                st.success(f"This week so far looks like: **{current['name']}**")
            for t in patterns.summary():
                mix = ", ".join(f"{g} {pct:.0f}%" for g, pct in t["top_categories"])
                st.markdown(f"- **{t['name']}**: {t['weeks']} weeks, typical {fmt(t['median_total'])}/week · {mix}")


def page_about():
    st.title("How the ML works")
    st.markdown(
        "SmartSpend combines **supervised** learning (TF-IDF + Naive Bayes categoriser, with active learning for "
        "statement import), **unsupervised** learning (DBSCAN merchant clustering, K-Means week types, Isolation "
        "Forest anomaly detection) and a statistical **forecaster** with bootstrap uncertainty. Every model is "
        "compared with the original version and simple baselines; settings are chosen on validation data and "
        "reported on separate test data.")
    report = ROOT / "EVALUATION.md"
    if report.exists():
        with st.expander("Full evaluation report (EVALUATION.md)"):
            st.markdown(report.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------- app
init_session()
PAGES = {"🏠 Dashboard": page_dashboard, "🧾 Expenses": page_expenses, "📄 Import statement": page_import,
         "🧠 AI Insights": page_insights, "📊 How the ML works": page_about}
with st.sidebar:
    st.markdown("## 💸 SmartSpend")
    st.caption("AI-powered personal expense tracker")
    page = st.radio("Go to", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.info("**Live demo** with sample data. Your session is private and resets when you close the tab.")
    if st.button("↺ Reset demo data"):
        st.session_state.clear()
        st.rerun()
    if "<your-username>" not in REPO_URL:
        st.caption(f"[Source code & desktop app on GitHub]({REPO_URL})")
PAGES[page]()
