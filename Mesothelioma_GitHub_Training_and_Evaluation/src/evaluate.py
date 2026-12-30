"""Evaluate frozen predictions exported from a documented study run."""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_curve, roc_auc_score, roc_curve)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("Threshold must be between 0 and 1.")
    with args.predictions.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"case_id", "label", "probability"}
        if not required.issubset(reader.fieldnames or []):
            parser.error("Required columns: case_id,label,probability")
        survival = {"time", "event", "risk"}
        fields = set(reader.fieldnames or [])
        if fields & survival and not survival.issubset(fields):
            parser.error("Survival evaluation requires time,event,risk together.")
        rows = list(reader)
    ids = [row["case_id"].strip() for row in rows]
    if not ids or not all(ids) or len(ids) != len(set(ids)):
        parser.error("Provide one row per unique, nonempty held-out case ID.")
    y = [int(row["label"]) for row in rows]
    p = [float(row["probability"]) for row in rows]
    if set(y) != {0, 1} or any(not 0 <= score <= 1 for score in p):
        parser.error("Both binary classes and probabilities in [0,1] are required.")
    predicted = [score >= args.threshold for score in p]
    result = {"cases": len(y), "threshold": args.threshold,
              "auroc": roc_auc_score(y, p),
              "average_precision": average_precision_score(y, p),
              "f1": f1_score(y, predicted, zero_division=0),
              "accuracy": accuracy_score(y, predicted)}
    if survival.issubset(fields):
        records = []
        for row in rows:
            values = [row[key].strip() for key in ("time", "event", "risk")]
            if not any(values):
                continue
            if not all(values):
                parser.error("Complete all survival fields or leave all three blank.")
            time, event, risk = float(values[0]), int(values[1]), float(values[2])
            if not math.isfinite(time) or time <= 0 or event not in (0, 1) or not math.isfinite(risk):
                parser.error("Invalid follow-up time, event indicator, or risk.")
            records.append((time, event, risk))
        total = 0
        credit = 0.0
        for time, event, risk in records:
            if event:
                for later, _, other in records:
                    if time < later:
                        total += 1
                        credit += 1 if risk > other else 0.5 if risk == other else 0
        result.update(survival_cases=len(records), comparable_pairs=total,
                      concordance_index=credit / total if total else None)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    fpr, tpr, _ = roc_curve(y, p)
    precision, recall, _ = precision_recall_curve(y, p)
    for name, x, values, xlabel, ylabel in [
        ("roc", fpr, tpr, "False positive rate", "True positive rate"),
        ("precision_recall", recall, precision, "Recall", "Precision"),
    ]:
        fig, ax = plt.subplots()
        ax.plot(x, values)
        ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, 1.02))
        fig.savefig(args.out / (name + ".svg"), bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
