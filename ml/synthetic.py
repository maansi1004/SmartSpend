"""
SmartSpend - Synthetic bank-style merchant names.

The same shop appears in statements under many spellings:
    "Swiggy food delivery", "UPI/DR/402918/SWIGGY/ICIC", "SWIGGY*BLR", "POS SWIGGY BANGALORE".
Used by the demo-data generator (so the merchant clustering has something real to do)
and by ml/evaluate.py (with known ground truth, to measure clustering quality).
"""

import random
from typing import List, Tuple

BANKS = ["HDFC", "ICIC", "SBIN", "YESB", "AXIS", "KKBK"]
HANDLES = ["icici", "ybl", "okaxis", "paytm", "hdfcbank", "axl"]
CITIES = [("BANGALORE", "BLR"), ("MUMBAI", "BOM"), ("DELHI", "DEL"), ("PUNE", "PNQ"),
          ("CHANDIGARH", "IXC"), ("PATIALA", "PAT"), ("HYDERABAD", "HYD")]

# Merchants for evaluation, deliberately including look-alike pairs that must NOT merge
EVAL_BRANDS = [
    "Swiggy", "Swiggy Instamart", "Zomato", "Zepto", "Blinkit", "BigBasket", "DMart", "JioMart",
    "Jio", "JioCinema", "Airtel", "Uber", "Ola", "Rapido", "IRCTC", "Indigo", "Indian Oil", "HPCL",
    "Tata Power", "Tata Play", "Tata Cliq", "Reliance Fresh", "Reliance Digital", "Amazon",
    "Flipkart", "Myntra", "Ajio", "Nykaa", "Netflix", "Spotify", "Hotstar", "BookMyShow", "PVR",
    "Apollo Pharmacy", "PharmEasy", "Netmeds", "Practo", "Udemy", "Coursera", "Zerodha", "Groww",
    "Starbucks", "Dominos", "McDonalds", "KFC", "Chai Point", "Haldirams", "Decathlon", "IKEA",
    "Urban Company", "Cult Fit", "Lenskart", "Croma", "Bata", "Shell", "BPCL",
]

_ITEMS = ["order", "payment", "purchase", "bill", "online", "store", "india"]
# words people add when they type a title themselves ("Zomato dinner", "Jio prepaid recharge")
_DESCRIPTORS = ["dinner", "lunch", "weekly", "monthly", "recharge", "tickets", "subscription",
                "medicines", "refill", "ride", "essentials", "coffee", "groceries", "shopping"]


def bank_style_variant(brand: str, plain_title: str, rng: random.Random) -> str:
    """One realistic way a statement / user could write a transaction at `brand`."""
    upper = brand.upper()
    city, code = rng.choice(CITIES)
    style = rng.random()
    if style < 0.40:
        return plain_title                                                   # what the user typed
    if style < 0.55:
        return f"UPI/DR/{rng.randint(100000, 999999)}/{upper}/{rng.choice(BANKS)}"
    if style < 0.65:
        squashed = upper.replace(" ", "")
        return f"UPI-{squashed}-{squashed.lower()}@{rng.choice(HANDLES)}"
    if style < 0.75:
        return f"POS {upper} {city}"
    if style < 0.85:
        return f"{upper}*{code}"
    if style < 0.93:
        return f"{brand} {rng.choice(['Ltd', 'Pvt Ltd', 'India'])}"
    # a typo: drop one inner letter of the first word
    first, *rest = brand.split()
    if len(first) > 4:
        i = rng.randint(1, len(first) - 2)
        first = first[:i] + first[i + 1:]
    return " ".join([first] + rest + [rng.choice(_ITEMS)])


def labelled_variants(n_per_brand: int = 8, seed: int = 0, brands: List[str] = EVAL_BRANDS
                      ) -> List[Tuple[str, str]]:
    """(transaction title, true merchant) pairs for evaluating merchant clustering."""
    rng = random.Random(seed)
    out = []
    for brand in brands:
        for _ in range(n_per_brand):
            words = rng.choice([[rng.choice(_ITEMS)], [rng.choice(_DESCRIPTORS)],
                                [rng.choice(_DESCRIPTORS), rng.choice(_ITEMS)]])
            plain = " ".join([brand] + words)
            out.append((bank_style_variant(brand, plain, rng), brand))
    return out


# --------------------------------------------------------------------------- bank statements
# (merchant as it appears in narrations, true category, min amount, max amount, visits/month)
# Mix of merchants the classifier knows (Swiggy, Uber...) and ones it has never seen (Chaayos,
# BluSmart, Croma...), plus traps: "District by Zomato" is an events app (Entertainment), not food.
STATEMENT_MERCHANTS = [
    ("SWIGGY", "Food & Dining", 180, 650, 6), ("ZOMATO", "Food & Dining", 200, 800, 4),
    ("CHAAYOS", "Food & Dining", 120, 380, 5), ("BLUE TOKAI COFFEE", "Food & Dining", 220, 520, 3),
    ("BEHROUZ BIRYANI", "Food & Dining", 350, 750, 1), ("WOW MOMO", "Food & Dining", 150, 400, 2),
    ("ZEPTO", "Groceries", 150, 900, 5), ("MODERN BAZAAR", "Groceries", 800, 2600, 2),
    ("SHARMA KIRANA STORE", "Groceries", 120, 900, 4), ("NATURES BASKET", "Groceries", 600, 1800, 1),
    ("UBER", "Transportation", 120, 450, 5), ("RAPIDO", "Transportation", 40, 160, 4),
    ("BLUSMART", "Transportation", 180, 520, 2), ("HPCL", "Transportation", 500, 1800, 2),
    ("PSPCL", "Utilities & Bills", 900, 2200, 1), ("AIRTEL", "Utilities & Bills", 299, 999, 1),
    ("NETFLIX", "Entertainment", 649, 649, 1), ("DISTRICT BY ZOMATO", "Entertainment", 400, 1600, 1),
    ("PVR INOX", "Entertainment", 300, 1100, 1),
    ("CROMA", "Shopping", 900, 6000, 1), ("UNIQLO", "Shopping", 1200, 3500, 1),
    ("AMAZON PAY", "Shopping", 300, 2500, 2), ("FLIPKART", "Shopping", 400, 3000, 1),
    ("MEDPLUS", "Healthcare", 120, 900, 1), ("DR MEHTA CLINIC", "Healthcare", 500, 900, 1),
    ("LAKME SALON", "Personal Care", 400, 1500, 1), ("CULT FIT", "Personal Care", 1500, 1500, 1),
    ("COURSERA", "Education", 3000, 3000, 0.3),
]
_PEOPLE = ["RAHUL VERMA", "PRIYA SINGH", "AMAN GUPTA", "NEHA KAUR"]


def _narration(merchant: str, rng: random.Random) -> str:
    vpa = merchant.lower().replace(" ", "")[:12] + "@" + rng.choice(HANDLES)
    ifsc = rng.choice(["YESB0YBLUPI", "HDFC0MERUPI", "ICIC0DC0099", "UTIB0000553"])
    style = rng.random()
    if style < 0.65:
        return f"UPI-{merchant}-{vpa}-{ifsc}-{rng.randint(10**11, 10**12 - 1)}-PAYMENT"
    if style < 0.85:
        return f"POS {rng.randint(4000, 4999)}XXXXXXXX{rng.randint(1000, 9999)} {merchant} {rng.choice(CITIES)[0]}"
    return f"{merchant}*{rng.choice(CITIES)[1]}"


def sample_statement(seed: int = 0, months: int = 3, end=None):
    """
    A realistic net-banking statement (HDFC-like columns) as a DataFrame, plus the true
    category of every row in a hidden `_truth` column (for evaluation only).
    """
    import datetime as _dt
    import pandas as pd

    rng = random.Random(seed)
    end = end or _dt.date.today()
    start = end - _dt.timedelta(days=30 * months)
    rows = []
    for merchant, cat, lo, hi, per_month in STATEMENT_MERCHANTS:
        n = max(0, int(round(per_month * months + rng.uniform(-1, 1))))
        for _ in range(n):
            day = start + _dt.timedelta(days=rng.randint(0, (end - start).days))
            amount = lo if lo == hi else round(rng.uniform(lo, hi), 2)
            rows.append((day, _narration(merchant, rng), amount, 0.0, cat))
    m = start.replace(day=1)
    while m <= end:                                                     # monthly salary, rent, SIP
        for day, text, w, d, cat in [
            (m.replace(day=1), "NEFT CR-HDFC0001234-ACME TECH PVT LTD-SALARY", 0.0, 65000.0, "Salary / Income"),
            (m.replace(day=3), f"NEFT DR-SBIN0001234-{rng.choice(['RAJESH', 'RAJESH KUMAR'])} LANDLORD-RENT",
             15000.0, 0.0, "Housing & Rent"),
            (m.replace(day=5), "ACH D- ZERODHA BROKING LTD-SIP", 5000.0, 0.0, "Investments"),
        ]:
            if start <= day <= end:
                rows.append((day, text, w, d, cat))
        m = (m.replace(day=28) + _dt.timedelta(days=4)).replace(day=1)
    for _ in range(months * 2):                                         # ATM, person-to-person
        day = start + _dt.timedelta(days=rng.randint(0, (end - start).days))
        rows.append((day, f"ATW-{rng.randint(400000, 499999)}XXXXXX{rng.randint(1000, 9999)}-S1AN{rng.randint(10, 99)}-PATIALA",
                     float(rng.choice([500, 1000, 2000])), 0.0, "Other Expense"))
        person = rng.choice(_PEOPLE)
        rows.append((day, f"UPI-{person}-{person.split()[0].lower()}@okaxis-SBIN0001234-{rng.randint(10**11, 10**12 - 1)}-UPI",
                     float(rng.choice([200, 350, 500, 1200])), 0.0, "Other Expense"))

    rows.sort(key=lambda r: r[0])
    balance, out = 50000.0, []
    for day, text, w, d, cat in rows:
        balance += d - w
        out.append({"Date": day.strftime("%d/%m/%y"), "Narration": text,
                    "Chq./Ref.No.": f"{rng.randint(10**15, 10**16 - 1)}", "Value Dt": day.strftime("%d/%m/%y"),
                    "Withdrawal Amt.": f"{w:.2f}" if w else "", "Deposit Amt.": f"{d:.2f}" if d else "",
                    "Closing Balance": f"{balance:.2f}", "_truth": cat})
    return pd.DataFrame(out)


def write_sample_statement_csv(path, seed: int = 0, months: int = 3, end=None) -> None:
    """Writes the statement with a bank-style preamble (no truth column)."""
    df = sample_statement(seed, months, end).drop(columns="_truth")
    preamble = ["SAMPLE BANK LTD,,,,,,", "Account Statement (synthetic sample data),,,,,,",
                "Customer: DEMO USER,,,,,,", "Account No: XXXXXXXX1234,,,,,,", ",,,,,,"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(preamble) + "\n")
        df.to_csv(f, index=False)
