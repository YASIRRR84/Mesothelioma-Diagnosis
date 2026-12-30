from pathlib import Path
import ast
import csv

root = Path(__file__).resolve().parents[1]
for path in (root / "main.py", root / "src" / "evaluate.py"):
    ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
with (root / "data" / "predictions_header.csv").open(newline="", encoding="utf-8") as stream:
    rows = list(csv.reader(stream))
assert rows == [["case_id", "label", "probability", "time", "event", "risk"]]
print("Source syntax and input header verified.")
