"""
SmartSpend - UI Component: Statement import with active learning.

1. Parses the chosen statement and skips rows already imported.
2. Categorises everything it is confident about.
3. Asks about one merchant at a time (the most uncertain, most frequent first); one answer
   applies to every transaction of that merchant and retrains the model.
4. Imports the rows, recording where each category came from (user / propagated / model).
"""

from pathlib import Path
from typing import Callable, Optional

import customtkinter as ctk

from ml.active_learning import ActiveLabeler
from ml.anomaly_detector import AnomalyDetector
from ml.category_classifier import CategoryClassifier
from services.expense_service import ExpenseService
from services.settings_service import SettingsService
from services.statement_import import (StatementError, guess_payment_method, parse_statement,
                                       remove_already_imported, summarise)

BG, CARD, MUTED, TEXT = "#0F172A", "#1E293B", "#94A3B8", "#F8FAFC"
LOW_CONFIDENCE = 40.0   # below this, the guess is not shown as the highlighted default


class StatementImportDialog(ctk.CTkToplevel):
    def __init__(self, master, path: str, expense_service: ExpenseService, settings_service: SettingsService,
                 classifier: CategoryClassifier, detector: AnomalyDetector,
                 on_done: Optional[Callable[[str], None]] = None, **kwargs):
        super().__init__(master, **kwargs)
        self.title("Import Bank Statement")
        self.geometry("760x680")
        self.configure(fg_color=BG)
        self.transient(master)
        self.grab_set()

        self.path = Path(path)
        self.expense_svc, self.settings_svc = expense_service, settings_service
        self.classifier, self.detector = classifier, detector
        self.on_done = on_done
        self.sym = settings_service.get_currency_symbol()
        self.review_mode = False
        self.labeler: Optional[ActiveLabeler] = None

        self._build_frame()
        self.after(50, self._load)        # let the window draw before the (short) work starts

    # ------------------------------------------------------------------ layout
    def _build_frame(self):
        ctk.CTkLabel(self, text=f"📄 Import: {self.path.name}", font=ctk.CTkFont(size=18, weight="bold"),
                     text_color=TEXT).pack(anchor="w", padx=20, pady=(16, 4))
        self.summary_label = ctk.CTkLabel(self, text="Reading statement…", font=ctk.CTkFont(size=12),
                                          text_color=MUTED, wraplength=700, justify="left")
        self.summary_label.pack(anchor="w", padx=20, pady=(0, 10))

        self.body = ctk.CTkFrame(self, fg_color=CARD, corner_radius=12, border_width=1, border_color="#334155")
        self.body.pack(fill="both", expand=True, padx=20, pady=(0, 10))

        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.pack(fill="x", padx=20, pady=(0, 16))
        self.progress_label = ctk.CTkLabel(footer, text="", font=ctk.CTkFont(size=12), text_color="#60A5FA")
        self.progress_label.pack(side="left")
        self.import_btn = ctk.CTkButton(footer, text="Import", fg_color="#16A34A", hover_color="#15803D",
                                        font=ctk.CTkFont(size=13, weight="bold"), height=38, state="disabled",
                                        command=self._import)
        self.import_btn.pack(side="right")
        ctk.CTkButton(footer, text="Cancel", fg_color="#334155", hover_color="#475569", height=38,
                      command=self.destroy).pack(side="right", padx=8)

    def _clear_body(self):
        for w in self.body.winfo_children():
            w.destroy()

    def _message(self, text: str, color: str = TEXT):
        self._clear_body()
        ctk.CTkLabel(self.body, text=text, font=ctk.CTkFont(size=14), text_color=color,
                     wraplength=660, justify="left").pack(padx=20, pady=30, anchor="w")

    # ------------------------------------------------------------------ loading
    def _load(self):
        try:
            df = parse_statement(self.path)
        except StatementError as e:
            self.summary_label.configure(text="This file couldn't be imported.")
            self._message(str(e), "#FCA5A5")
            return
        except Exception as e:  # unexpected format problems: show, don't crash the app
            self.summary_label.configure(text="This file couldn't be imported.")
            self._message(f"Unexpected problem reading the file: {e}", "#FCA5A5")
            return

        df, already = remove_already_imported(df, self.expense_svc.db)
        if df.empty:
            self.summary_label.configure(text=f"All {already} transactions in this file were imported before.")
            self._message("Nothing new to import. ✓", "#34D399")
            return

        self._message("Grouping merchants and categorising transactions…", MUTED)
        self.update_idletasks()
        known = self.expense_svc.db.fetch_all("""
            SELECT title, notes, category FROM expenses
            WHERE is_demo = 0 AND (label_source IS NULL OR label_source != 'model')""")
        self.labeler = ActiveLabeler(df, [f"{r['title']} {r['notes'] or ''}".strip() for r in known],
                                     [r["category"] for r in known])
        info = summarise(df)
        self.header_text = (f"{info['count']} new transactions ({info['debits']} payments, {info['credits']} "
                            f"credits) from {info['start']} to {info['end']}"
                            + (f"; {already} already imported were skipped." if already else "."))
        self.import_btn.configure(state="normal")
        self._next()

    # ------------------------------------------------------------------ question loop
    def _refresh_status(self):
        s = self.labeler.stats()
        self.summary_label.configure(
            text=f"{self.header_text}\n{s['merchants']} merchants found. Sure about {s['auto_confident']} "
                 f"transactions; you answered {s['answered']} question(s), applied to {s['propagated']} more; "
                 f"{s['uncertain']} still unsure" + (f"; {s['skipped']} left out." if s["skipped"] else "."))
        self.progress_label.configure(text=f"Questions answered: {s['questions']}")
        self.import_btn.configure(text=f"Import {s['total'] - s['skipped']} transactions")

    def _next(self):
        self._refresh_status()
        q = self.labeler.next_question(review=self.review_mode)
        if q is None and not self.review_mode:
            self._clear_body()
            ctk.CTkLabel(self.body, text="✓ All uncertain merchants are categorised.",
                         font=ctk.CTkFont(size=16, weight="bold"), text_color="#34D399").pack(padx=20, pady=(30, 6),
                                                                                             anchor="w")
            ctk.CTkLabel(self.body, text="You can import now. Optionally, review the remaining merchants "
                                         "(least confident first) to catch confident mistakes.",
                         font=ctk.CTkFont(size=12), text_color=MUTED, wraplength=660,
                         justify="left").pack(padx=20, anchor="w")
            ctk.CTkButton(self.body, text="Review the rest", fg_color="#334155", hover_color="#475569",
                          command=self._start_review).pack(padx=20, pady=16, anchor="w")
            return
        if q is None:
            self._message("✓ Every merchant has been reviewed. Click Import.", "#34D399")
            return
        self._show_question(q)

    def _start_review(self):
        self.review_mode = True
        self._next()

    def _show_question(self, q):
        self._clear_body()
        head = "Is this right?" if self.review_mode else "Which category is this?"
        ctk.CTkLabel(self.body, text=head, font=ctk.CTkFont(size=12), text_color=MUTED).pack(anchor="w", padx=20,
                                                                                         pady=(16, 0))
        ctk.CTkLabel(self.body, text=q["merchant"], font=ctk.CTkFont(size=22, weight="bold"),
                     text_color=TEXT).pack(anchor="w", padx=20)
        ctk.CTkLabel(self.body, text=q["example"], font=ctk.CTkFont(size=11), text_color=MUTED,
                     wraplength=680, justify="left").pack(anchor="w", padx=20, pady=(0, 6))
        kind = "received" if q["type"] == "credit" else "spent"
        ctk.CTkLabel(self.body,
                     text=f"{q['rows']} transaction(s) · {self.sym}{q['total']:,.2f} {kind} · "
                          f"{q['first_date']:%d %b} – {q['last_date']:%d %b}",
                     font=ctk.CTkFont(size=12), text_color="#CBD5E1").pack(anchor="w", padx=20)
        unsure = (f"; unsure about {q['unsure_rows']} of {q['rows']}"
                  if 0 < q["unsure_rows"] < q["rows"] else "")
        confident = q["confidence"] >= LOW_CONFIDENCE
        guess_text = (f"My guess: {q['guess']} ({q['confidence']:.0f}% sure{unsure})" if confident
                      else f"I'm not sure ({q['confidence']:.0f}%). Pick one:")
        ctk.CTkLabel(self.body, text=guess_text,
                     font=ctk.CTkFont(size=13, weight="bold"), text_color="#FBBF24").pack(anchor="w", padx=20,
                                                                                         pady=(8, 10))

        sugg = ctk.CTkFrame(self.body, fg_color="transparent")
        sugg.pack(anchor="w", padx=20)
        for i, cat in enumerate(q["suggestions"]):
            primary = i == 0 and confident   # never push a low-confidence guess as the default answer
            ctk.CTkButton(sugg, text=cat, height=34, fg_color="#2563EB" if primary else "#334155",
                          hover_color="#1D4ED8" if primary else "#475569",
                          command=lambda c=cat: self._answer(q["merchant"], c)).pack(side="left", padx=(0, 8))

        other = ctk.CTkFrame(self.body, fg_color="transparent")
        other.pack(anchor="w", padx=20, pady=10)
        cats = [c["name"] for c in self.expense_svc.get_categories(include_income=True)]
        choice = ctk.StringVar(value="Other category…")
        ctk.CTkOptionMenu(other, values=cats, variable=choice, width=220).pack(side="left")
        ctk.CTkButton(other, text="Use this", width=90, fg_color="#334155", hover_color="#475569",
                      command=lambda: choice.get() in cats and self._answer(q["merchant"], choice.get())
                      ).pack(side="left", padx=8)

        extra = ctk.CTkFrame(self.body, fg_color="transparent")
        extra.pack(anchor="w", padx=20, pady=(4, 16))
        ctk.CTkButton(extra, text="Not sure – ask later", fg_color="transparent", border_width=1,
                      border_color="#475569", command=lambda: self._defer(q["merchant"])).pack(side="left")
        ctk.CTkButton(extra, text="Don't import these", fg_color="transparent", border_width=1,
                      border_color="#7F1D1D", text_color="#FCA5A5",
                      command=lambda: self._skip(q["merchant"])).pack(side="left", padx=8)
        ctk.CTkLabel(self.body, text="Tip: use “Don't import” for transfers between your own accounts and "
                                     "credit-card bill payments, so spending isn't counted twice.",
                     font=ctk.CTkFont(size=11), text_color="#64748B", wraplength=680,
                     justify="left").pack(anchor="w", padx=20, pady=(0, 12))

    def _answer(self, merchant: str, category: str):
        self.progress_label.configure(text="Learning from your answer…")
        self.update_idletasks()
        self.labeler.answer(merchant, category)
        self._next()

    def _defer(self, merchant: str):
        self.labeler.defer(merchant)
        self._next()

    def _skip(self, merchant: str):
        self.labeler.skip(merchant)
        self._next()

    # ------------------------------------------------------------------ import
    def _import(self):
        if self.labeler is None:
            return
        self.import_btn.configure(state="disabled", text="Importing…")
        self.update_idletasks()
        rows = self.labeler.results()
        for r in rows.itertuples():
            self.expense_svc.add_expense(
                title=r.description[:200], amount=float(r.amount), category=r.category,
                date=r.date.strftime("%Y-%m-%d"), payment_method=guess_payment_method(r.description),
                notes=f"Imported from {self.path.name}", is_demo=0, label_source=r.label_source)
        db = self.expense_svc.db
        self.classifier.train_on_database(db)
        flagged = self.detector.scan_and_tag_database(db, self.sym)
        s = self.labeler.stats()
        message = (f"Imported {len(rows)} transactions after {s['questions']} question(s). "
                   f"{flagged} unusual transaction(s) flagged overall.")
        if self.on_done:
            self.on_done(message)
        self.destroy()
