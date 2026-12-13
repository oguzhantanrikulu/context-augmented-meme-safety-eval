"""A synthetic counterexample. No external dataset, models or network needed."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.review_queue import Alert, audit_queue, order_alerts

TRUTH = dict(a="E1", b="E1", c="E1", d="E2", e=None, f="E3")


def example(groups, diversify):
    rows = [Alert(uid, score, group) for uid, score, group in
            zip("abcdef", [0.99, 0.96, 0.94, 0.93, 0.85, 0.81], groups, strict=True)]
    order = order_alerts(rows, diversify=diversify)
    return order, audit_queue(order, TRUTH, budget=4)


if __name__ == "__main__":
    for name, groups, diversify in [("Rank only", "xxxyzw", False),
                                    ("Defer repeats", "xxxyzw", True),
                                    ("Incorrect merge", "xxxxzx", True)]:
        order, audit = example(groups, diversify)
        print(name, order[:4], audit)
