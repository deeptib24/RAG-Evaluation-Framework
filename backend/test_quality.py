import json

from evaluations.evaluation_models import (
    EvaluationResult,
)

from evaluations.quality_evaluator import (
    QualityEvaluator,
)

with open(
    "results/experiment_1780418984.json",
    "r",
    encoding="utf-8",
) as f:

    data = json.load(f)

result_data = data["experiments"][0]["results"][0]

result = EvaluationResult(
    **result_data
)

evaluator = QualityEvaluator()

scores = evaluator.evaluate_result(
    result
)

print("\nQUALITY SCORES")
print("====================")

for metric, value in scores.items():
    print(
        f"{metric}: {value:.4f}"
    )