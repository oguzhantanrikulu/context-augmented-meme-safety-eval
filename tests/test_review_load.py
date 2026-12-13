from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_review_load import audit, recover


class ReviewLoadTests(unittest.TestCase):
    def setUp(self):
        self.row = {"n_samples": "10", "pos_rate": "0.4", "recall@0.5": "0.75",
                    "acc@0.5": "0.8", "prec@0.5": "0.75", "f1@0.5": "0.75"}

    def test_confusion_counts(self):
        self.assertEqual(recover(self.row), (3, 1, 1, 5))

    def test_unidentifiable_counts(self):
        for key, value in (("pos_rate", "0.41"), ("recall@0.5", "nan"),
                           ("acc@0.5", "0.1"), ("prec@0.5", "0.2"), ("f1@0.5", "0.5")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                recover({**self.row, key: value})

    def test_separate_groups_and_top_rows(self):
        rows = audit()
        counts = {(d, n): (sum(f > n // 5 for f, _, _ in entries), len(entries))
                  for (d, n), entries in rows.items()}
        self.assertEqual(counts, {("harmeme", 354): (43, 44), ("harmeme", 3544): (2, 2),
                                  ("pridemm", 507): (30, 30), ("pridemm", 5063): (1, 2)})
        for dataset, n, flags in [("harmeme", 354, 188), ("pridemm", 507, 264)]:
            self.assertEqual(max(rows[(dataset, n)], key=lambda r: r[1])[0], flags)
