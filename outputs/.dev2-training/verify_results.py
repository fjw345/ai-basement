import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys


repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root))
from src import config


def verify_metrics(name, path, expected):
    metrics = json.loads(path.read_text(encoding="utf-8"))
    assert metrics["exp_name"] == name
    assert metrics["model_name"] == expected["model_name"]
    assert metrics["owner"] == expected["owner"]
    assert metrics["smoke_test"] is False

    actual = metrics["config"]
    for key in ("epochs", "batch_size", "augment", "optimizer", "scheduler"):
        assert actual[key] == expected[key], (name, key, actual[key], expected[key])
    assert actual["planned_epochs"] == expected["epochs"]
    assert actual["seed"] == config.SEED
    assert metrics["environment"]["device"] == "gpu:0"
    assert metrics["environment"]["paddle_version"] == "3.3.1"

    training = metrics["training"]
    history = training["history"]
    assert [row["epoch"] for row in history] == list(range(1, expected["epochs"] + 1))
    for row in history:
        assert all(math.isfinite(value) for value in row.values())
    best = max(history, key=lambda row: row["val_acc"])
    assert best["epoch"] == training["best_epoch"]
    assert best["val_acc"] == training["best_val_acc"]
    assert best["val_loss"] == training["best_val_loss"]

    test = metrics["test"]
    size = config.NUM_CLASSES
    assert test["num_samples"] == 10000
    matrix = test["confusion_matrix"]
    assert len(matrix) == size
    assert all(len(row) == size and sum(row) == 1000 for row in matrix)
    assert sum(matrix[index][index] for index in range(size)) / 10000 == test["test_acc"]
    assert list(test["per_class"]) == config.CLASS_NAMES
    errors = test["misclassified_samples"]
    assert len(errors) == min(24, 10000 - sum(matrix[index][index] for index in range(size)))
    assert all(0 <= sample["index"] < 10000 for sample in errors)
    assert all(sample["true_label"] != sample["pred_label"] for sample in errors)
    assert sorted((sample["confidence"] for sample in errors), reverse=True) == [
        sample["confidence"] for sample in errors
    ]
    if expected["owner"] == "Dev-2":
        assert (repo_root / training["best_checkpoint"]).parent == path.parent
        assert (repo_root / training["best_checkpoint"]).stat().st_size > 0
    else:
        original = subprocess.check_output(
            ["git", "show", "0b4b2f5:outputs/{}/metrics.json".format(name)], cwd=str(repo_root)
        )
        assert json.loads(original) == metrics
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()

    outputs = repo_root / "outputs"
    metrics_paths = {path.parent.name: path for path in outputs.glob("*/metrics.json")}
    with (outputs / "summary.csv").open(newline="", encoding="utf-8-sig") as file:
        summary = {row["exp_name"]: row for row in csv.DictReader(file)}
    assert set(metrics_paths) == set(summary)
    assert set(metrics_paths) <= set(config.EXPERIMENTS)
    if not args.allow_partial:
        assert set(metrics_paths) == set(config.EXPERIMENTS)

    for name, expected in config.EXPERIMENTS.items():
        if name not in metrics_paths:
            continue
        metrics = verify_metrics(name, metrics_paths[name], expected)
        row = summary[name]
        assert row["smoke_test"] == "False"
        assert int(row["epochs"]) == expected["epochs"]
        assert float(row["test_acc"]) == metrics["test"]["test_acc"]
        assert float(row["macro_f1"]) == metrics["test"]["macro_f1"]
        print(name, row["epochs"], row["best_val_acc"], row["test_acc"], row["macro_f1"], row["total_train_time_sec"])


if __name__ == "__main__":
    main()
