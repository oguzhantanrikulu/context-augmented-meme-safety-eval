from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.review_queue_demo import example
from src.evaluation.review_queue import Alert, audit_queue, order_alerts


class ReviewQueueTests(unittest.TestCase):
    def test_coverage_and_failure_control(self):
        for groups, policy, events, hits, ranks in [
            ("xxxyzw", False, 2, 4, [1, 4, 6]),
            ("xxxyzw", True, 3, 3, [1, 2, 4]),
            ("xxxxzx", True, 1, 3, [1, 5, 6]),
        ]:
            with self.subTest(groups=groups, diversify=policy):
                order, a = example(groups, policy)
                self.assertEqual(sorted(order), list("abcdef"))
                self.assertEqual(a["unique_incidents"], events)
                self.assertAlmostEqual(a["incident_recall"], events / 3)
                self.assertEqual(a["relevant_alerts"], hits)
                self.assertEqual(a["repeats"] + events + a["irrelevant"], 4)
                self.assertEqual([a["first_rank"][k] for k in ("E1", "E2", "E3")], ranks)

    def test_first_four_in_documented_order(self):
        for groups, diversify, first in [
            ("xxxyzw", False, "abcd"),
            ("xxxyzw", True, "adef"),
            ("xxxxzx", True, "aebc"),
        ]:
            order, _ = example(groups, diversify)
            self.assertEqual(order[:4], list(first))

    def test_deferral_leaves_unassigned_reports_separate(self):
        data = [Alert("a", .9, "cluster"), Alert("b", .8, "cluster"),
                Alert("c", .7), Alert("d", .6)]
        self.assertEqual(order_alerts(data, diversify=True), list("acdb"))

    def test_equal_scores_and_unassigned_clusters(self):
        items = [Alert("b", .7), Alert("a", .7), Alert("c", .6, "z")]
        for data in (items, reversed(items)):
            self.assertEqual(order_alerts(data, diversify=True), list("abc"))

    def test_zero_budget_and_unknown_denominator(self):
        self.assertEqual(audit_queue(["a"], {"a":"yes"}, 0)["incident_recall"], 0)
        self.assertIsNone(audit_queue(["a"], {"a":None}, 1)["incident_recall"])

    def test_do_not_silently_drop_labels(self):
        for order, truth in [(["u"], {}), ([], {"u":None}), (["a","a"], {"a":"E"})]:
            with self.assertRaises(ValueError):
                audit_queue(order, truth, 0)

    def test_invalid_alerts(self):
        for data in ([Alert("a", float("nan"))], [Alert("a", float("inf"))],
                     [Alert("a", .9), Alert("a", .1)], [Alert("b", .1, "")]):
            with self.assertRaises(ValueError):
                order_alerts(data)

    def test_impossible_budgets(self):
        for value in (-1, 1.1, True, 2):
            with self.assertRaises(ValueError):
                audit_queue(["a"], {"a": None}, value)
