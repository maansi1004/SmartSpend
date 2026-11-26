"""
SmartSpend - Machine Learning Models Unit Tests
Covers category prediction quality, recurring-payment handling, anomaly explanations,
and forecaster guardrails / output consistency.
"""

import tempfile
import unittest
import warnings
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from database.db_manager import DatabaseManager
from database.seed_data import SeedDataManager
from ml.anomaly_detector import AnomalyDetector
from ml.category_classifier import CategoryClassifier, load_corpus, match_merchant_rule
from ml.recurring import find_recurring_patterns
from ml.spending_forecaster import SpendingForecaster
from ml.text_utils import normalize_text

warnings.filterwarnings("ignore")


class TestTextUtils(unittest.TestCase):
    def test_normalize_strips_upi_noise(self):
        self.assertEqual(normalize_text("UPI/DR/402918/ZOMATO LTD/ICIC"), "zomato")
        self.assertEqual(set(normalize_text("UPI-SWIGGY-swiggy@icici").split()), {"swiggy"})
        self.assertIn("1mg", normalize_text("Tata 1mg order"))  # short alphanumerics survive


class TestCategoryClassifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.clf = CategoryClassifier(model_path=Path(cls.tmp.name) / "cat.joblib")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_common_transactions(self):
        cases = {
            "Zomato dinner order with biryani": "Food & Dining",
            "Uber cab ride to office": "Transportation",
            "Netflix subscription monthly payment": "Entertainment",
            "BigBasket weekly grocery shopping": "Groceries",
            "medicine": "Healthcare",
            "haircut": "Personal Care",
        }
        for text, expected in cases.items():
            res = self.clf.predict(text)
            self.assertEqual(res["predicted_category"], expected, text)
            self.assertEqual(len(res["top_predictions"]), 3)

    def test_more_specific_merchant_rule_wins(self):
        self.assertEqual(match_merchant_rule("Swiggy Instamart groceries"), "Groceries")
        self.assertEqual(match_merchant_rule("Swiggy dinner"), "Food & Dining")

    def test_held_out_accuracy(self):
        test = load_corpus("category_test.csv")
        correct = sum(self.clf.predict(t)["predicted_category"] == c for t, c in test)
        self.assertGreaterEqual(correct / len(test), 0.85)

    def test_retraining_ignores_demo_rows(self):
        with tempfile.TemporaryDirectory() as d:
            db = DatabaseManager(Path(d) / "t.db")
            SeedDataManager(db).load_demo_data()
            clf = CategoryClassifier(model_path=Path(d) / "c.joblib")
            stats = clf.train_on_database(db)
            self.assertEqual(stats["user_samples"], 0)
            self.assertIsNone(stats["holdout_accuracy"])


class TestAnomalyDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = DatabaseManager(Path(cls.tmp.name) / "a.db")
        SeedDataManager(cls.db).load_demo_data()
        cls.det = AnomalyDetector(model_path=Path(cls.tmp.name) / "a.joblib")
        cls.det.fit_from_database(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_normal_and_extreme(self):
        normal = self.det.evaluate_transaction(400.0, "Food & Dining", "2026-09-25", "₹")
        self.assertFalse(normal["is_anomaly"])
        self.assertEqual(normal["severity"], "Normal")

        extreme = self.det.evaluate_transaction(18000.0, "Food & Dining", "2026-09-25", "₹")
        self.assertTrue(extreme["is_anomaly"])
        self.assertIn("Food & Dining", extreme["reason"])
        self.assertIn("higher than your typical", extreme["reason"])
        self.assertEqual(extreme["severity"], "High")

    def test_recurring_payments_not_flagged(self):
        rent = self.det.evaluate_transaction(16500.0, "Housing & Rent", "2026-10-01", title="Monthly House Rent")
        self.assertFalse(rent["is_anomaly"])
        sip = self.det.evaluate_transaction(5000.0, "Investments", "2026-10-05", title="Mutual Fund SIP - Index Fund")
        self.assertFalse(sip["is_anomaly"])

    def test_recurring_payment_jump_is_flagged(self):
        res = self.det.evaluate_transaction(25000.0, "Housing & Rent", "2026-10-01", title="Monthly House Rent")
        self.assertTrue(res["is_anomaly"])
        self.assertIn("usual amount", res["reason"])

    def test_merchant_baseline_avoids_false_alarm(self):
        # A full petrol tank is large for "Transportation" but normal for this merchant
        res = self.det.evaluate_transaction(1700.0, "Transportation", "2026-10-03", title="Indian Oil petrol refill")
        self.assertFalse(res["is_anomaly"])

    def test_full_scan_flags_only_planted_anomalies(self):
        self.det.scan_and_tag_database(self.db)
        flagged = {r["title"] for r in self.db.fetch_all("SELECT title FROM expenses WHERE is_anomaly = 1")}
        self.assertEqual(flagged, {"Five Star Luxury Dinner & Drinks", "Apple Store - iPhone Purchase"})

    def test_unfitted_detector_is_safe(self):
        with tempfile.TemporaryDirectory() as d:
            det = AnomalyDetector(model_path=Path(d) / "none.joblib")
            self.assertFalse(det.evaluate_transaction(99999.0, "Shopping", "2026-10-01")["is_anomaly"])


class TestRecurring(unittest.TestCase):
    def test_detects_monthly_rent_only(self):
        rows = [{"title": "Flat rent", "amount": 12000.0, "category": "Housing & Rent",
                 "date": pd.Timestamp(2026, m, 1)} for m in range(5, 10)]
        rows += [{"title": "Swiggy", "amount": 300.0 + 37 * i, "category": "Food & Dining",
                  "date": pd.Timestamp(2026, 5, 1) + pd.Timedelta(days=int(3 + 5 * i * i % 40))} for i in range(8)]
        patterns = find_recurring_patterns(pd.DataFrame(rows))
        self.assertEqual([p["title"] for p in patterns], ["Flat rent"])
        self.assertEqual(patterns[0]["cadence"], "monthly")


class TestSpendingForecaster(unittest.TestCase):
    def test_guardrail(self):
        with tempfile.TemporaryDirectory() as d:
            db = DatabaseManager(Path(d) / "f.db")
            fc = SpendingForecaster()
            res = fc.generate_forecast(db)
            self.assertEqual(res["status"], "insufficient_data")
            self.assertIn("Insufficient Historical Data", res["message"])

            db.execute_query("INSERT INTO expenses (title, amount, category, date, payment_method, is_demo) "
                             "VALUES ('Coffee', 150.0, 'Food & Dining', '2026-09-01', 'UPI', 0);")
            self.assertFalse(fc.generate_forecast(db)["is_sufficient"])

    def test_forecast_with_demo_data(self):
        with tempfile.TemporaryDirectory() as d:
            db = DatabaseManager(Path(d) / "f.db")
            SeedDataManager(db).load_demo_data()
            today = date.today()
            res = SpendingForecaster().generate_forecast(db, today=today)
            self.assertEqual(res["status"], "success")
            self.assertLessEqual(res["projected_low"], res["projected_month_end"] + 1e-6)
            self.assertLessEqual(res["projected_month_end"], res["projected_high"] + 1e-6)
            self.assertGreaterEqual(res["projected_month_end"], res["spent_so_far"])
            self.assertEqual(len(res["forecast_daily"]), res["days_remaining"])
            if res["breach_probability"] is not None:
                self.assertTrue(0.0 <= res["breach_probability"] <= 1.0)

    def test_rent_is_scheduled_not_smeared(self):
        with tempfile.TemporaryDirectory() as d:
            db = DatabaseManager(Path(d) / "f.db")
            SeedDataManager(db).load_demo_data()
            fc = SpendingForecaster()
            df = fc.check_data_sufficiency(db)["df"]
            last = df["date"].max().date()
            as_of = date(last.year, last.month, 1) - timedelta(days=2)     # two days before a rent day
            res = fc.forecast_period(df[df["date"].dt.date <= as_of], as_of, as_of + timedelta(days=5))
            rent_days = [x for x in res["daily"] if x["recurring_amount"] >= 16500]
            self.assertEqual(len(rent_days), 1)
            self.assertEqual(rent_days[0]["day"], 1)


if __name__ == "__main__":
    unittest.main()


class TestMerchantClustering(unittest.TestCase):
    def setUp(self):
        from ml.merchant_clustering import MerchantClusterer
        titles = [
            "Swiggy food delivery", "UPI/DR/402918/SWIGGY/ICIC", "SWIGGY*BLR", "POS SWIGGY BANGALORE",
            "UPI/DR/118822/SWIGGY INSTAMART/HDFC", "SWIGGY INSTAMART*DEL", "Swiggy Instamart groceries",
            "UPI/DR/220011/JIO/SBIN", "POS JIO DELHI", "UPI/DR/330022/AJIO/AXIS", "AJIO*BOM",
            "UPI/DR/440033/TATA POWER/HDFC", "TATA POWER*PNQ", "UPI/DR/550044/TATA PLAY/ICIC", "TATA PLAY*DEL",
            "UPI/DR/660055/INDIAN OIL/HDFC", "INDIAN OIL*BLR", "Idian Oil bill",
            "D-Mart monthly supermarket haul", "UPI/DR/770066/DMART/ICIC", "DMART*BOM",
        ]
        self.c = MerchantClusterer().fit(titles)

    def same(self, a, b):
        return self.c.canonical(a) == self.c.canonical(b)

    def test_spellings_of_one_merchant_are_grouped(self):
        self.assertTrue(self.same("Swiggy food delivery", "SWIGGY*BLR"))
        self.assertTrue(self.same("POS SWIGGY BANGALORE", "UPI/DR/402918/SWIGGY/ICIC"))

    def test_look_alike_merchants_stay_apart(self):
        self.assertFalse(self.same("SWIGGY*BLR", "SWIGGY INSTAMART*DEL"))
        self.assertFalse(self.same("POS JIO DELHI", "AJIO*BOM"))
        self.assertFalse(self.same("TATA POWER*PNQ", "TATA PLAY*DEL"))

    def test_typo_and_typed_description_join_bank_name(self):
        self.assertTrue(self.same("Idian Oil bill", "INDIAN OIL*BLR"))
        self.assertTrue(self.same("D-Mart monthly supermarket haul", "DMART*BOM"))
        self.assertTrue(self.same("Swiggy Instamart groceries", "SWIGGY INSTAMART*DEL"))

    def test_new_title_maps_to_known_merchant(self):
        self.assertEqual(self.c.canonical("UPI-SWIGGY-swiggy@ybl"), self.c.canonical("SWIGGY*BLR"))


class TestSpendingPatterns(unittest.TestCase):
    @staticmethod
    def _weeks(kinds):
        """Synthetic history: 'party' weeks = many weekend restaurant bills, 'calm' = a few weekday groceries."""
        rows, start = [], pd.Timestamp("2026-01-05")   # a Monday
        for w, kind in enumerate(kinds):
            monday = start + pd.Timedelta(weeks=w)
            if kind == "party":
                for d in (4, 5, 6):
                    for i in range(3):
                        rows.append({"title": f"Restaurant {i}", "amount": 900.0 + 37 * i + 11 * w,
                                     "category": "Food & Dining", "date": monday + pd.Timedelta(days=d)})
            else:
                for d in (0, 2):
                    rows.append({"title": "Kirana store", "amount": 700.0 + 13 * w,
                                 "category": "Groceries", "date": monday + pd.Timedelta(days=d)})
        return pd.DataFrame(rows)

    def test_needs_enough_weeks(self):
        from ml.spending_patterns import SpendingPatterns
        self.assertEqual(SpendingPatterns().fit(self._weeks(["calm"] * 4))["status"], "insufficient_data")

    def test_finds_clear_week_types(self):
        from ml.spending_patterns import SpendingPatterns
        kinds = ["calm", "party"] * 6 + ["calm"]
        sp = SpendingPatterns()
        res = sp.fit(self._weeks(kinds), as_of=date(2026, 4, 6))
        self.assertEqual(res["status"], "fitted")
        self.assertEqual(res["k"], 2)
        names = [t["name"] for t in sp.summary()]
        self.assertTrue(any("Eating out & fun" in n for n in names), names)


class TestStatementImport(unittest.TestCase):
    def _write(self, text):
        f = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8")
        f.write(text)
        f.close()
        return f.name

    def test_bank_format_with_preamble(self):
        from services.statement_import import parse_statement
        path = self._write(
            "MY BANK LTD,,,,\nAccount No: XXXX1234,,,,\n,,,,\n"
            "Date,Narration,Chq./Ref.No.,Withdrawal Amt.,Deposit Amt.\n"
            "01/11/26,UPI-SWIGGY-swiggy@ybl-YESB0YBLUPI-123456789012-PAYMENT,1,350.00,\n"
            "02/11/26,NEFT CR-HDFC0001234-ACME TECH-SALARY,2,,\"65,000.00\"\n")
        df = parse_statement(path)
        self.assertEqual(list(df["type"]), ["debit", "credit"])
        self.assertEqual(list(df["amount"]), [350.0, 65000.0])
        self.assertEqual(df["date"].iloc[0].strftime("%Y-%m-%d"), "2026-11-01")

    def test_single_amount_column_with_dr_cr(self):
        from services.statement_import import parse_statement
        path = self._write("Transaction Date,Description,Amount\n05-11-2026,ZEPTO*BLR,412.50 Dr\n"
                           "06-11-2026,REFUND FLIPKART,999.00 Cr\n")
        df = parse_statement(path)
        self.assertEqual(list(df["type"]), ["debit", "credit"])

    def test_unreadable_file_gives_clear_error(self):
        from services.statement_import import StatementError, parse_statement
        with self.assertRaises(StatementError):
            parse_statement(self._write("hello,world\n1,2\n"))

    def test_already_imported_rows_are_skipped(self):
        from services.statement_import import parse_statement, remove_already_imported
        from services.expense_service import ExpenseService
        path = self._write("Date,Narration,Withdrawal Amt.,Deposit Amt.\n01/11/26,ZEPTO*BLR,412.50,\n"
                           "02/11/26,UBER*BLR,220.00,\n")
        with tempfile.TemporaryDirectory() as d:
            db = DatabaseManager(Path(d) / "i.db")
            ExpenseService(db).add_expense("ZEPTO*BLR", 412.5, "Groceries", "2026-11-01", label_source="user")
            new, skipped = remove_already_imported(parse_statement(path), db)
            self.assertEqual(skipped, 1)
            self.assertEqual(list(new["description"]), ["UBER*BLR"])


class TestActiveLearning(unittest.TestCase):
    def setUp(self):
        from ml.synthetic import sample_statement
        from services.statement_import import to_amount
        raw = sample_statement(seed=3)
        self.truth = list(raw["_truth"])
        self.df = pd.DataFrame({
            "date": pd.to_datetime(raw["Date"], dayfirst=True), "description": raw["Narration"],
            "amount": [to_amount(w) or to_amount(d) for w, d in zip(raw["Withdrawal Amt."], raw["Deposit Amt."])],
            "type": ["debit" if w else "credit" for w in raw["Withdrawal Amt."]]})

    def test_one_answer_labels_the_whole_merchant(self):
        from ml.active_learning import ActiveLabeler
        lab = ActiveLabeler(self.df)
        q = lab.next_question()
        self.assertIsNotNone(q)
        rows = lab._open_rows(q["merchant"])
        lab.answer(q["merchant"], "Food & Dining")
        sources = [lab.labels[i][1] for i in rows]
        self.assertEqual(sources.count("user"), 1)
        self.assertEqual(sources.count("propagated"), len(rows) - 1)
        self.assertNotIn(q["merchant"], [m for m in lab.groups if lab._open_rows(m) and m == q["merchant"]])

    def test_skip_leaves_rows_out_and_sources_are_recorded(self):
        from ml.active_learning import ActiveLabeler
        lab = ActiveLabeler(self.df)
        q = lab.next_question()
        lab.skip(q["merchant"])
        res = lab.results()
        self.assertNotIn(q["merchant"], set(res["merchant"]))
        self.assertTrue(set(res["label_source"]) <= {"user", "propagated", "model"})

    def test_questions_improve_accuracy(self):
        from ml.active_learning import simulate
        curve = simulate(self.df, self.truth, "shipped", budget=5)
        self.assertGreater(curve[5], curve[0])
        self.assertGreaterEqual(curve[0], 0.8)

    def test_model_guesses_are_not_used_for_training(self):
        from services.expense_service import ExpenseService
        with tempfile.TemporaryDirectory() as d:
            db = DatabaseManager(Path(d) / "m.db")
            svc = ExpenseService(db)
            svc.add_expense("MYSTERY SHOP", 100.0, "Healthcare", "2026-11-01", label_source="model")
            svc.add_expense("Chai", 20.0, "Food & Dining", "2026-11-01", label_source="user")
            stats = CategoryClassifier(model_path=Path(d) / "c.joblib").train_on_database(db)
            self.assertEqual(stats["user_samples"], 1)
