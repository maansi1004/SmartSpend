"""
SmartSpend - Bank / UPI statement import (parsing side).

Reads CSV / XLS / XLSX statements as exported by Indian net banking:
  * finds the header row automatically (statements often start with 10-20 lines of
    account details),
  * maps the date, description and amount columns (Debit/Credit, Withdrawal/Deposit, or a
    single Amount column with Dr/Cr),
  * skips transactions that were already imported (same date, amount and description).

Categorisation and the question loop live in ml/active_learning.py. Everything stays on
the user's computer.
"""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from database.db_manager import DatabaseManager

DATE_NAMES = ["txn date", "transaction date", "tran date", "date", "value date", "posting date", "value dt"]
DESC_NAMES = ["narration", "description", "particulars", "remarks", "transaction details",
              "transaction remarks", "details"]
DEBIT_NAMES = ["withdrawal amt", "withdrawal amount", "withdrawal", "debit amount", "debit", "amount debited", "dr"]
CREDIT_NAMES = ["deposit amt", "deposit amount", "deposit", "credit amount", "credit", "amount credited", "cr"]
AMOUNT_NAMES = ["amount", "transaction amount", "amt", "amount (inr)", "amount(inr)"]
TYPE_NAMES = ["dr/cr", "cr/dr", "type", "transaction type", "debit/credit"]


class StatementError(ValueError):
    """Raised with a user-readable message when a statement can't be understood."""


def _read_raw(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".xls", ".xlsx"):
        try:
            return pd.read_excel(path, header=None, dtype=str)
        except ImportError as e:
            raise StatementError(f"Reading {suffix} files needs an extra package: {e}. "
                                 "Export the statement as CSV instead, or run: pip install openpyxl xlrd")
    if suffix != ".csv":
        raise StatementError("Please choose a CSV or Excel (.xls/.xlsx) statement. "
                             "For PDF statements, export CSV/Excel from net banking instead.")
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(path, header=None, dtype=str, encoding=enc, sep=None, engine="python",
                               on_bad_lines="skip")
        except UnicodeDecodeError:
            continue
    raise StatementError(f"Could not read {path.name}.")


def _norm(s) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower().replace(".", "").replace("_", " "))


def _find_header_row(raw: pd.DataFrame) -> int:
    for i in range(min(40, len(raw))):
        cells = [_norm(c) for c in raw.iloc[i].tolist()]
        if any(c in DATE_NAMES or "date" in c for c in cells) and any(c in DESC_NAMES for c in cells):
            return i
    raise StatementError("Couldn't find the column headings (date and description) in the first 40 rows.")


def _pick(columns, candidates) -> Optional[str]:
    normed = {_norm(c): c for c in columns}
    for name in candidates:            # exact match first, in priority order
        if name in normed:
            return normed[name]
    for name in candidates:            # then partial match (skip 2-letter names: too ambiguous)
        if len(name) <= 2:
            continue
        for n, c in normed.items():
            if name in n:
                return c
    return None


def to_amount(x) -> float:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return 0.0
    s = re.sub(r"(?i)(inr|rs\.?|₹|,|\s)", "", str(x))
    s = re.sub(r"(?i)(dr|cr)$", "", s)
    try:
        return abs(float(s)) if s not in ("", "-", "nan") else 0.0
    except ValueError:
        return 0.0


def parse_statement(path) -> pd.DataFrame:
    """Returns columns: date (Timestamp), description, amount (>0), type ('debit'/'credit')."""
    path = Path(path)
    raw = _read_raw(path)
    header = _find_header_row(raw)
    df = raw.iloc[header + 1:].copy()
    df.columns = [str(c).strip() for c in raw.iloc[header].tolist()]
    df = df.loc[:, [c for c in df.columns if c and c.lower() != "nan"]]

    date_col, desc_col = _pick(df.columns, DATE_NAMES), _pick(df.columns, DESC_NAMES)
    debit_col, credit_col = _pick(df.columns, DEBIT_NAMES), _pick(df.columns, CREDIT_NAMES)
    amount_col = None if (debit_col and credit_col) else _pick(df.columns, AMOUNT_NAMES)
    if not date_col or not desc_col or not (debit_col or amount_col):
        raise StatementError(f"Couldn't identify the date, description and amount columns. "
                             f"Columns found: {', '.join(df.columns)}")

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)
    out["description"] = df[desc_col].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    if debit_col and credit_col:
        debit, credit = df[debit_col].map(to_amount), df[credit_col].map(to_amount)
        out["amount"] = debit.where(debit > 0, credit)
        out["type"] = ["debit" if d > 0 else "credit" for d in debit]
    else:
        raw_amount = df[amount_col].astype(str)
        out["amount"] = raw_amount.map(to_amount)
        type_col = _pick(df.columns, TYPE_NAMES)
        if type_col:
            out["type"] = ["credit" if "cr" in str(t).lower() else "debit" for t in df[type_col]]
        else:
            out["type"] = ["credit" if re.search(r"(?i)cr\s*$", a) else "debit" for a in raw_amount]
    out = out.dropna(subset=["date"])
    out = out[(out["amount"] > 0) & (out["description"] != "")]
    if out.empty:
        raise StatementError("No transactions found in this file.")
    return out.sort_values("date", kind="stable").reset_index(drop=True)


def remove_already_imported(df: pd.DataFrame, db: DatabaseManager) -> (pd.DataFrame, int):
    """Drops rows identical (date, amount, description) to an existing non-demo expense."""
    existing = {(r["date"], round(float(r["amount"]), 2), r["title"].strip().lower())
                for r in db.fetch_all("SELECT date, amount, title FROM expenses WHERE is_demo = 0;")}
    keep = [(d.strftime("%Y-%m-%d"), round(float(a), 2), t.strip().lower()) not in existing
            for d, a, t in zip(df["date"], df["amount"], df["description"])]
    return df[keep].reset_index(drop=True), int(len(df) - sum(keep))


def guess_payment_method(description: str) -> str:
    d = description.upper()
    if "UPI" in d:
        return "UPI"
    if d.startswith("POS") or "*" in d:
        return "Debit Card"
    if "ATM" in d or "CASH" in d:
        return "Cash"
    if any(k in d for k in ("NEFT", "IMPS", "RTGS", "ACH", "NACH")):
        return "Net Banking"
    return "Other"


def summarise(df: pd.DataFrame) -> Dict[str, Any]:
    return {
        "count": int(len(df)),
        "debits": int((df["type"] == "debit").sum()),
        "credits": int((df["type"] == "credit").sum()),
        "start": df["date"].min().strftime("%Y-%m-%d") if len(df) else None,
        "end": df["date"].max().strftime("%Y-%m-%d") if len(df) else None,
        "spent": float(df.loc[df["type"] == "debit", "amount"].sum()),
    }
