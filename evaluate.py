from pathlib import Path

from src.inference import PatchCoreInference
from src.evaluation import PatchCoreEvaluator

PROJECT_ROOT = Path(__file__).resolve().parent

memory_bank_path = (
    PROJECT_ROOT /
    "models" /
    "memory_bank.npy"
)

test_dataset_path = (
    r"D:/Defect Detection Dataset/screw/test"
)

detector = PatchCoreInference(
    str(memory_bank_path)
)

evaluator = PatchCoreEvaluator(
    detector
)

evaluator.evaluate_dataset(
    test_dataset_path
)

metrics = (
    evaluator.compute_metrics()
)

print("\n===== RESULTS =====")

print(
    f"Threshold: {metrics['Threshold']:.4f}"
)

print(
    f"AUROC: {metrics['AUROC']:.4f}"
)

print(
    f"Precision: {metrics['Precision']:.4f}"
)

print(
    f"Recall: {metrics['Recall']:.4f}"
)

print(
    f"F1 Score: {metrics['F1']:.4f}"
)

print(
    "\nConfusion Matrix:"
)

print(
    metrics["ConfusionMatrix"]
)