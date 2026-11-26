"""
SmartSpend - Spending Forecaster

Projects month-end spending as two parts:
  1. Recurring payments (rent, SIP, subscriptions): detected from history and from the
     recurring_expenses table, and scheduled on their due dates at their usual amount.
     These are known in advance, so they are added, not predicted.
  2. Discretionary spending: a day-of-week profile over the trailing window (56 days),
     with each weekday's mean shrunk toward the overall daily mean so weekdays with
     few observations don't produce extreme values. Days with no spending count as 0.

Uncertainty comes from a two-stage bootstrap (2000 runs): each run resamples the overall
spending level, then resamples each remaining day from past days with the same weekday. That gives a P10-P90 range for month-end spend and the
probability of exceeding the budget, instead of a fixed-width band.

One-off large purchases are excluded from the profile (they are not repeatable).

A regression model (Ridge on lagged features) was evaluated as an alternative and did
not beat this profile on backtests; see `python -m ml.evaluate`.
"""

from datetime import date, datetime, timedelta
import calendar
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import config
from database.db_manager import DatabaseManager
from ml.merchant_clustering import MerchantClusterer
from ml.recurring import (amount_matches, find_recurring_patterns, match_pattern,
                          matches_table_entry, scheduled_recurring)

def _advance(d: date, frequency: str) -> date:
    freq = (frequency or "Monthly").capitalize()
    if freq == "Daily":
        return d + timedelta(days=1)
    if freq == "Weekly":
        return d + timedelta(days=7)
    if freq == "Yearly":
        return d.replace(year=d.year + 1) if not (d.month == 2 and d.day == 29) else d + timedelta(days=365)
    y, m = (d.year + 1, 1) if d.month == 12 else (d.year, d.month + 1)
    return date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


class SpendingForecaster:
    """Recurring-aware weekday-profile forecaster with bootstrap uncertainty."""

    def __init__(self, window_days: Optional[int] = None, shrinkage: Optional[float] = None,
                 n_sims: Optional[int] = None, random_state: int = 42, bootstrap: Optional[str] = None):
        cfg = config.ML_CONFIG
        self.min_days = cfg["min_forecast_days_required"]
        self.min_weeks = cfg["min_forecast_span_weeks"]
        self.min_transactions = cfg["min_forecast_transactions"]
        self.window_days = window_days or cfg["forecast_window_days"]
        self.shrinkage = cfg["forecast_shrinkage_days"] if shrinkage is None else shrinkage
        self.n_sims = n_sims or cfg["forecast_simulations"]
        self.random_state = random_state
        self.bootstrap = bootstrap or cfg["forecast_bootstrap"]

    # ------------------------------------------------------------------ data
    def check_data_sufficiency(self, db: DatabaseManager, is_demo: Optional[int] = None) -> Dict[str, Any]:
        """Refuses to forecast until there is enough history for a meaningful estimate."""
        demo_cond, params = "", []
        if is_demo is not None:
            demo_cond, params = "AND is_demo = ?", [is_demo]
        rows = db.fetch_all(f"""
            SELECT title, amount, category, date FROM expenses
            WHERE category != 'Salary / Income' {demo_cond}
            ORDER BY date ASC;
        """, tuple(params))
        df = pd.DataFrame(rows, columns=["title", "amount", "category", "date"])
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])

        if df.empty:
            distinct_days, total_tx, span_days = 0, 0, 0
        else:
            distinct_days = int(df["date"].dt.date.nunique())
            total_tx = len(df)
            span_days = int((df["date"].max() - df["date"].min()).days) + 1
        span_weeks = round(span_days / 7.0, 1)
        ok = distinct_days >= self.min_days and span_weeks >= self.min_weeks and total_tx >= self.min_transactions

        if ok:
            message = f"Sufficient data available ({distinct_days} days, {total_tx} transactions over {span_weeks} weeks)."
        else:
            message = (
                "Insufficient Historical Data for a reliable forecast:\n"
                f"• Recorded Distinct Days: {distinct_days} / {self.min_days} required\n"
                f"• Time Span: {span_weeks} weeks / {self.min_weeks} weeks required\n"
                f"• Transactions: {total_tx} / {self.min_transactions} required\n\n"
                "Keep logging daily expenses, or load the demo data to preview forecasting."
            )
        return {"is_sufficient": ok, "transaction_count": total_tx, "distinct_days": distinct_days,
                "span_days": span_days, "span_weeks": span_weeks, "message": message, "df": df}

    @staticmethod
    def _drop_one_offs(disc: pd.DataFrame, z_threshold: float = 3.5, min_excess: float = 300.0):
        """
        Removes one-off large purchases (robust z >= 3.5 within their category, same rule
        as the anomaly detector). A ₹80,000 phone should not be resampled into every
        simulated future day.
        """
        if disc.empty:
            return disc, 0
        keep = np.ones(len(disc), dtype=bool)
        logs = np.log(disc["amount"].clip(lower=1e-6).astype(float).values)
        for _, idx in disc.groupby("category").indices.items():
            if len(idx) < 5:
                continue
            med = np.median(logs[idx])
            mad = max(np.median(np.abs(logs[idx] - med)), 0.2)
            z = 0.6745 * (logs[idx] - med) / mad
            excess = disc["amount"].values[idx] - np.exp(med)
            keep[idx] &= ~((z >= z_threshold) & (excess >= min_excess))
        return disc[keep], int((~keep).sum())

    # ------------------------------------------------------------------ core model
    def forecast_period(self, history: pd.DataFrame, as_of: date, end: date,
                        recurring_table: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Forecasts spending for the days (as_of, end] using only history up to as_of.
        history columns: title, amount, category, date (datetime64). Pure function of its
        inputs, which is what makes it backtestable.
        """
        recurring_table = recurring_table or []
        hist = history[history["date"].dt.date <= as_of].copy()
        if not hist.empty:  # one merchant history per shop, however the statement spells it
            hist["title"] = hist["title"].map(MerchantClusterer().fit(hist["title"]).canonical)
        future_days = [as_of + timedelta(days=i) for i in range(1, (end - as_of).days + 1)]

        # --- 1. split recurring vs discretionary
        patterns = find_recurring_patterns(hist)
        def is_recurring(r) -> bool:
            p = match_pattern(patterns, r["title"])
            if p is not None and amount_matches(p, r["amount"]):
                return True
            return any(matches_table_entry(e, r["title"], r["category"], r["amount"]) for e in recurring_table)
        hist["is_recurring"] = hist.apply(is_recurring, axis=1) if not hist.empty else []

        scheduled = scheduled_recurring(patterns, hist, as_of, end)
        for e in recurring_table:  # table entries not already covered by a detected pattern
            if any(e["category"] == p["category"] and abs(e["amount"] - p["amount"]) <= 0.1 * p["amount"]
                   and matches_table_entry(e, p["title"], p["category"], p["amount"]) for p in patterns):
                continue
            nxt = pd.to_datetime(e["next_due_date"], errors="coerce")
            if pd.isnull(nxt):
                continue
            nxt = max(nxt.date(), as_of + timedelta(days=1))
            while nxt <= end:
                scheduled.append({"date": nxt, "title": e["title"], "amount": float(e["amount"]),
                                  "category": e["category"]})
                nxt = _advance(nxt, e.get("frequency", "Monthly"))
        recurring_by_day: Dict[date, float] = {}
        for s in scheduled:
            recurring_by_day[s["date"]] = recurring_by_day.get(s["date"], 0.0) + s["amount"]

        # --- 2. discretionary weekday profile (zero-spend days included)
        disc = hist[~hist["is_recurring"]] if not hist.empty else hist
        disc, one_offs = self._drop_one_offs(disc)
        start = hist["date"].min().date() if not hist.empty else as_of
        daily = (disc.groupby(disc["date"].dt.date)["amount"].sum()
                 .reindex(pd.date_range(start, as_of).date, fill_value=0.0))
        window = daily.iloc[-self.window_days:]
        values = window.values.astype(float)
        dows = np.array([d.weekday() for d in window.index])
        overall = float(values.mean()) if len(values) else 0.0

        profile, pools = {}, {}
        for d in range(7):
            v = values[dows == d]
            profile[d] = (v.sum() + self.shrinkage * overall) / (len(v) + self.shrinkage)
            pools[d] = v if len(v) else values

        # --- 3. bootstrap for ranges
        rng = np.random.default_rng(self.random_state)
        sims = np.zeros(self.n_sims)
        # Two-stage bootstrap: the spending *level* is itself uncertain (estimated from ~8
        # weeks), so each simulation first rescales by a resampled window mean, then draws days.
        if len(values) and overall > 0 and self.bootstrap in ("day+level", "week+level"):
            level = rng.choice(values, size=(self.n_sims, len(values)), replace=True).mean(axis=1) / overall
        else:
            level = np.ones(self.n_sims)
        # Block bootstrap: spending is correlated within a week (a party week is expensive on
        # several days), so draw whole past weeks and read each future day's weekday from them.
        past_weeks = []
        if self.bootstrap.startswith("week"):
            dates = list(window.index)
            for i, d in enumerate(dates):
                if d.weekday() == 0 and i + 7 <= len(dates):
                    past_weeks.append(values[i:i + 7])
        week_draw = {}
        daily_out = []
        for day in future_days:
            pool = pools[day.weekday()]
            if len(past_weeks) >= 3:
                monday = day - timedelta(days=day.weekday())
                if monday not in week_draw:      # same past week for every day of this future week
                    week_draw[monday] = rng.integers(0, len(past_weeks), self.n_sims)
                draws = np.array(past_weeks)[week_draw[monday], day.weekday()] * level
            elif len(pool):
                draws = rng.choice(pool, size=self.n_sims, replace=True) * level
            else:
                draws = np.zeros(self.n_sims)
            rec = recurring_by_day.get(day, 0.0)
            sims += draws + rec
            daily_out.append({
                "date": day.strftime("%Y-%m-%d"), "day": day.day,
                "predicted_amount": round(float(profile[day.weekday()]) + rec, 2),
                "lower_bound": round(float(np.percentile(pool, 10)) + rec if len(pool) else rec, 2),
                "upper_bound": round(float(np.percentile(pool, 90)) + rec if len(pool) else rec, 2),
                "recurring_amount": round(rec, 2),
            })

        recurring_total = float(sum(recurring_by_day.get(d, 0.0) for d in future_days))
        discretionary_total = float(sum(profile[d.weekday()] for d in future_days))
        return {
            "daily": daily_out,
            "expected_total": discretionary_total + recurring_total,
            "discretionary_total": discretionary_total,
            "recurring_total": recurring_total,
            "p10": float(np.percentile(sims, 10)) if future_days else 0.0,
            "p90": float(np.percentile(sims, 90)) if future_days else 0.0,
            "simulated_totals": sims if future_days else np.zeros(1),
            "scheduled_recurring": scheduled,
            "one_off_count": int(one_offs),
            "recent_history": daily,
        }

    # ------------------------------------------------------------------ app entry point
    def generate_forecast(self, db: DatabaseManager, currency_sym: str = "₹",
                          is_demo: Optional[int] = None, today: Optional[date] = None) -> Dict[str, Any]:
        suff = self.check_data_sufficiency(db, is_demo=is_demo)
        if not suff["is_sufficient"]:
            return {"status": "insufficient_data", "is_sufficient": False,
                    "message": suff["message"], "metrics": suff}

        df = suff["df"]
        today = today or datetime.now().date()
        days_in_month = calendar.monthrange(today.year, today.month)[1]
        month_end = date(today.year, today.month, days_in_month)
        remaining_days = (month_end - today).days

        table = [dict(r) for r in db.fetch_all(
            "SELECT title, amount, category, frequency, next_due_date FROM recurring_expenses WHERE is_active = 1;")]
        fc = self.forecast_period(df, today, month_end, table)

        month_str = today.strftime("%Y-%m")
        spent_so_far = float(df[df["date"].dt.strftime("%Y-%m") == month_str]["amount"].sum())
        projected = round(spent_so_far + fc["expected_total"], 2)
        low, high = round(spent_so_far + fc["p10"], 2), round(spent_so_far + fc["p90"], 2)

        budget_rows = db.fetch_all(
            "SELECT category_name, SUM(limit_amount) AS lim FROM budgets WHERE month_year = ? GROUP BY category_name;",
            (month_str,))
        total_budget = float(sum(r["lim"] for r in budget_rows))
        rng_txt = f"{currency_sym}{low:,.0f}–{currency_sym}{high:,.0f}"

        breach_prob, recommended_cap, budgeted_projected = None, None, None
        if total_budget <= 0:
            budget_risk, risk_color = "No Budget Set", "#64748B"
            risk_desc = f"No monthly budget set. Likely month-end spend: {rng_txt} (80% range)."
        else:
            # Budgets are per category, so compare like with like: forecast only the budgeted
            # categories (unbudgeted ones, e.g. SIP investments, don't count against the budget).
            cats = {r["category_name"] for r in budget_rows}
            df_b = df[df["category"].isin(cats)]
            fc_b = self.forecast_period(df_b, today, month_end, [e for e in table if e["category"] in cats])
            spent_b = float(df_b[df_b["date"].dt.strftime("%Y-%m") == month_str]["amount"].sum())
            budgeted_projected = round(spent_b + fc_b["expected_total"], 2)
            breach_prob = float(np.mean(spent_b + fc_b["simulated_totals"] > total_budget))
            pct = breach_prob * 100
            if breach_prob >= 0.5:
                budget_risk, risk_color = "High Risk of Breach", "#EF4444"
            elif breach_prob >= 0.2:
                budget_risk, risk_color = "Moderate Risk", "#F59E0B"
            else:
                budget_risk, risk_color = "Safe / Within Budget", "#10B981"
            b_low, b_high = spent_b + fc_b["p10"], spent_b + fc_b["p90"]
            risk_desc = (f"{pct:.0f}% chance your {len(cats)} budgeted categories exceed their "
                         f"{currency_sym}{total_budget:,.0f} limit (likely {currency_sym}{b_low:,.0f}–"
                         f"{currency_sym}{b_high:,.0f}). Total month-end spend incl. unbudgeted categories: "
                         f"{rng_txt}, including {currency_sym}{fc['recurring_total']:,.0f} of upcoming recurring payments.")
            remaining_budget = max(0.0, total_budget - spent_b - fc_b["recurring_total"])
            recommended_cap = remaining_budget / remaining_days if remaining_days > 0 else 0.0

        recent = fc["recent_history"].tail(15)
        return {
            "status": "success", "is_sufficient": True, "method": "Recurring schedule + weekday profile (bootstrap)",
            "current_month": month_str, "days_elapsed": today.day, "days_remaining": remaining_days,
            "spent_so_far": spent_so_far,
            "daily_burn_rate": round(spent_so_far / today.day, 2) if today.day else 0.0,
            "predicted_remaining_spend": round(fc["expected_total"], 2),
            "recurring_remaining": round(fc["recurring_total"], 2),
            "discretionary_remaining": round(fc["discretionary_total"], 2),
            "projected_month_end": projected, "projected_low": low, "projected_high": high,
            "total_budget": total_budget, "breach_probability": breach_prob,
            "budgeted_projected": budgeted_projected,
            "budget_risk": budget_risk, "risk_color": risk_color, "risk_desc": risk_desc,
            # daily cap for discretionary spending, after reserving upcoming recurring payments
            "recommended_daily_cap": round(recommended_cap, 2) if recommended_cap is not None else None,
            "forecast_daily": fc["daily"],
            "recent_history": [{"date": pd.Timestamp(d), "amount": float(a)} for d, a in recent.items()],
        }
