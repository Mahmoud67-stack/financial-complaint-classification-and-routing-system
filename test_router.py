import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import joblib
import torch
from app import Complaint, app, lifespan, route
from complaints import Record
from router import Classifier, encode, fit, predict, summary, threshold
from sklearn.dummy import DummyClassifier


class RouterTests(unittest.TestCase):
    def test_threshold_fails_closed(self):
        cutoff = threshold([(0.99, False)] * 30)
        self.assertEqual(cutoff, 1.01)
        self.assertEqual(summary([(0.9, True)], cutoff)["coverage"], 0)

    def test_priority_always_goes_to_review(self):
        model = Classifier(2, 2)
        result = predict(
            model,
            {
                "vocabulary": {},
                "labels": [("Credit card", "fee"), ("Mortgage", "cost")],
                "cutoff": 0.0,
            },
            "Potential identity theft on my account",
        )
        self.assertEqual(result["urgency"], "priority review")
        self.assertEqual(result["suggested_team"], "human review")
        self.assertIsNone(result["product"])

    def test_transformer_forward_handles_empty_tokens(self):
        model = Classifier(2, 2)
        self.assertTrue(torch.isfinite(model(encode(["123"], {}))).all())

    def test_bad_temporal_split_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "distinct received dates"):
            fit([Record("Example narrative", "Credit card", "fee", date(2026, 8, 1))] * 300)


class ServingTests(unittest.IsolatedAsyncioTestCase):
    async def test_lexical_candidate_requires_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lexical.joblib"
            model = DummyClassifier(strategy="most_frequent").fit(["text"], ["credit card"])
            joblib.dump({"product": model, "issue": model}, path)
            with patch.dict("os.environ", {"COMPLAINT_LEXICAL_MODEL": str(path)}):
                async with lifespan(app):
                    response = route(Complaint(narrative="There was suspected identity theft."))
            self.assertEqual(response["suggested_team"], "human review")
            self.assertEqual(response["urgency"], "priority review")
            self.assertEqual(response["candidate_for_reviewer"]["product"], "credit card")

    async def test_load_and_route_saved_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "router.pt"
            model = Classifier(2, 2)
            torch.save(
                {
                    "weights": model.state_dict(),
                    "vocabulary": {},
                    "labels": [("Credit card", "fee"), ("Mortgage", "cost")],
                    "cutoff": 1.01,
                },
                path,
            )
            with patch.dict("os.environ", {"COMPLAINT_MODEL": str(path)}):
                async with lifespan(app):
                    response = route(Complaint(narrative="An unexpected fee was applied."))
            self.assertEqual(response["suggested_team"], "human review")
