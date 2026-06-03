import json

from evaluations.ragas_evaluator import (
    RagasEvaluator,
)

with open(
    "results/experiment_1780418984.json",
    "r",
    encoding="utf-8",
) as f:
    data = json.load(f)

results = data["experiments"][0]["results"]

evaluator = RagasEvaluator()

scores = evaluator.evaluate_results(
    results
)

print("\nRAGAS SCORES")
print("=================")

for metric, value in scores.items():
    print(f"{metric}: {value}")