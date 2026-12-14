"""实验训练、评估与汇总引擎（Dev-3 主责）。

职责：
  - 固定全局随机种子与跨版本（PaddlePaddle 2.2.2 / 3.3.1）设备/标量兼容；
  - 执行单组实验训练/验证循环，仅按验证集最优准确率保存 best_model.pdparams；
  - 加载最佳权重执行 10,000 张隔离测试集全量评估并落盘 metrics.json；
  - 扫描 outputs/*/metrics.json 聚合生成全局对比表 outputs/summary.csv。

兼容约束：仅使用 Python 3.7 语法与 PaddlePaddle 2.2.2 / 3.x 通用接口。
"""

import csv
import datetime
import glob
import json
import os
import platform
import random
import time

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import paddle
import paddle.nn as nn

from src import config
from src.dataset import CIFAR10Dataset, load_cifar10
from src.models import build_model, count_parameters


SUMMARY_FIELDNAMES = [
    "exp_name",
    "model_name",
    "owner",
    "label",
    "augment",
    "epochs",
    "batch_size",
    "total_params",
    "trainable_params",
    "best_epoch",
    "best_val_acc",
    "test_acc",
    "test_loss",
    "macro_f1",
    "total_train_time_sec",
    "smoke_test",
    "device",
    "paddle_version",
    "seed",
]


def set_seed(seed):
    # type: (int) -> None
    """同步固定 Python、NumPy 与 PaddlePaddle 随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    paddle.seed(seed)


def to_scalar(val):
    # type: (Any) -> float
    """安全提取张量或数值标量为 Python float，兼容 Paddle 2.2.2 与 3.3.1。"""
    if hasattr(val, "numpy"):
        arr = np.asarray(val.numpy())
        return float(arr.item())
    return float(val)


def setup_device():
    # type: () -> Tuple[str, str]
    """初始化运行设备并返回 (device_str, device_name)。"""
    use_cuda = False
    try:
        use_cuda = bool(paddle.is_compiled_with_cuda())
    except Exception:
        use_cuda = False

    if use_cuda:
        device_str = "gpu:0"
        try:
            paddle.set_device(device_str)
        except Exception:
            device_str = "cpu"
            paddle.set_device(device_str)
            return device_str, "CPU"

        device_name = "CUDA GPU"
        try:
            device_name = str(paddle.device.cuda.get_device_name(0))
        except (AttributeError, RuntimeError, Exception):
            device_name = "CUDA GPU"
        return device_str, device_name

    paddle.set_device("cpu")
    return "cpu", "CPU"


def build_scheduler(opt_cfg, sched_cfg, total_epochs):
    # type: (Dict[str, Any], Optional[Dict[str, Any]], int) -> Any
    """根据配置构建学习率调度器；默认支持余弦退火。"""
    base_lr = float(opt_cfg["lr"])
    if not sched_cfg:
        return base_lr

    sched_type = str(sched_cfg.get("type", "")).lower()
    if sched_type == "cosine":
        t_max = max(int(total_epochs), 1)
        return paddle.optimizer.lr.CosineAnnealingDecay(
            learning_rate=base_lr,
            T_max=t_max,
        )
    return base_lr


def build_optimizer(opt_cfg, params, learning_rate):
    # type: (Dict[str, Any], List[Any], Any) -> Any
    """按配置构造优化器，兼容 PaddlePaddle 2.2.2 与 3.x。

    在 PaddlePaddle 2.2.2 与 3.x 中，paddle.optimizer.SGD 均不接受 momentum 参数，
    因此配置了动量的 SGD 统一使用 paddle.optimizer.Momentum。
    """
    opt_type = str(opt_cfg["type"]).lower()
    weight_decay = float(opt_cfg.get("weight_decay", 0.0))

    if opt_type == "adam":
        return paddle.optimizer.Adam(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            parameters=params,
        )

    if opt_type == "sgd":
        if "momentum" in opt_cfg and opt_cfg["momentum"] is not None:
            return paddle.optimizer.Momentum(
                learning_rate=learning_rate,
                momentum=float(opt_cfg["momentum"]),
                weight_decay=weight_decay,
                parameters=params,
            )
        return paddle.optimizer.SGD(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            parameters=params,
        )

    raise ValueError("不支持的优化器类型: {0}".format(opt_type))


def train_one_epoch(model, loader, loss_fn, optimizer):
    # type: (nn.Layer, Any, nn.Layer, Any) -> Tuple[float, float]
    """执行单个训练 epoch，返回 (平均 loss, 平均 accuracy)。"""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_x, batch_y in loader:
        labels = batch_y.reshape([-1])
        logits = model(batch_x)
        loss = loss_fn(logits, labels)

        loss.backward()
        optimizer.step()
        optimizer.clear_grad()

        batch_size = int(labels.shape[0])
        total_loss += to_scalar(loss) * batch_size
        preds = paddle.argmax(logits, axis=1)
        correct = paddle.sum(paddle.cast(preds == labels, "int64"))
        total_correct += int(round(to_scalar(correct)))
        total_samples += batch_size

    if total_samples == 0:
        return 0.0, 0.0
    return total_loss / float(total_samples), float(total_correct) / float(total_samples)


def evaluate_loader(model, loader, loss_fn, collect_details=False):
    # type: (nn.Layer, Any, nn.Layer, bool) -> Dict[str, Any]
    """在验证集或测试集上评估模型。

    当 collect_details=True 时，额外收集逐样本真实标签、预测标签、最大置信度与索引。
    """
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    all_true = []        # type: List[np.ndarray]
    all_pred = []        # type: List[np.ndarray]
    all_conf = []        # type: List[np.ndarray]

    with paddle.no_grad():
        for batch_x, batch_y in loader:
            labels = batch_y.reshape([-1])
            logits = model(batch_x)
            loss = loss_fn(logits, labels)

            batch_size = int(labels.shape[0])
            total_loss += to_scalar(loss) * batch_size
            preds = paddle.argmax(logits, axis=1)
            correct = paddle.sum(paddle.cast(preds == labels, "int64"))
            total_correct += int(round(to_scalar(correct)))
            total_samples += batch_size

            if collect_details:
                probs = nn.functional.softmax(logits, axis=1)
                probs_np = np.asarray(probs.numpy(), dtype=np.float64)
                preds_np = np.asarray(preds.numpy(), dtype=np.int64)
                labels_np = np.asarray(labels.numpy(), dtype=np.int64)
                conf_np = np.max(probs_np, axis=1)

                all_true.append(labels_np)
                all_pred.append(preds_np)
                all_conf.append(conf_np)

    avg_loss = (total_loss / float(total_samples)) if total_samples > 0 else 0.0
    avg_acc = (float(total_correct) / float(total_samples)) if total_samples > 0 else 0.0
    result = {
        "loss": float(avg_loss),
        "acc": float(avg_acc),
        "num_samples": int(total_samples),
    }  # type: Dict[str, Any]

    if collect_details:
        if all_true:
            y_true = np.concatenate(all_true, axis=0)
            y_pred = np.concatenate(all_pred, axis=0)
            confidences = np.concatenate(all_conf, axis=0)
        else:
            y_true = np.zeros((0,), dtype=np.int64)
            y_pred = np.zeros((0,), dtype=np.int64)
            confidences = np.zeros((0,), dtype=np.float64)
        result["y_true"] = y_true
        result["y_pred"] = y_pred
        result["confidences"] = confidences
        result["indices"] = np.arange(y_true.shape[0], dtype=np.int64)

    return result


def compute_classification_metrics(
    y_true,
    y_pred,
    confidences,
    class_names,
    top_k_errors=24,
):
    # type: (np.ndarray, np.ndarray, np.ndarray, List[str], int) -> Dict[str, Any]
    """基于纯 NumPy 计算测试集全量指标、10x10 混淆矩阵与高置信度错分样例。"""
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    confidences = np.asarray(confidences, dtype=np.float64).reshape(-1)

    num_classes = len(class_names)
    total = int(y_true.shape[0])
    test_acc = float(np.mean(y_true == y_pred)) if total > 0 else 0.0

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    if total > 0:
        np.add.at(cm, (y_true, y_pred), 1)

    per_class = {}  # type: Dict[str, Dict[str, Any]]
    precisions = []  # type: List[float]
    recalls = []     # type: List[float]
    f1s = []         # type: List[float]

    for cls_id, cls_name in enumerate(class_names):
        tp = int(cm[cls_id, cls_id])
        fp = int(np.sum(cm[:, cls_id]) - tp)
        fn = int(np.sum(cm[cls_id, :]) - tp)
        support = int(np.sum(cm[cls_id, :]))

        precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
        recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2.0 * precision * recall) / (precision + recall)
            if (precision + recall) > 0.0
            else 0.0
        )
        cls_acc = recall

        per_class[cls_name] = {
            "class_id": int(cls_id),
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "accuracy": round(cls_acc, 6),
            "support": support,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    macro_precision = float(np.mean(precisions)) if precisions else 0.0
    macro_recall = float(np.mean(recalls)) if recalls else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    # 收集高置信度错分样例，供后续可视化拼图与诊断报告使用
    wrong_indices = np.where(y_true != y_pred)[0]
    misclassified_samples = []  # type: List[Dict[str, Any]]
    if wrong_indices.shape[0] > 0 and top_k_errors > 0:
        wrong_confs = confidences[wrong_indices]
        order = np.argsort(-wrong_confs, kind="mergesort")
        selected = wrong_indices[order[:top_k_errors]]
        for idx in selected:
            idx_int = int(idx)
            true_id = int(y_true[idx_int])
            pred_id = int(y_pred[idx_int])
            misclassified_samples.append({
                "index": idx_int,
                "true_label": true_id,
                "true_class": class_names[true_id],
                "pred_label": pred_id,
                "pred_class": class_names[pred_id],
                "confidence": round(float(confidences[idx_int]), 6),
            })

    return {
        "test_acc": round(test_acc, 6),
        "macro_precision": round(macro_precision, 6),
        "macro_recall": round(macro_recall, 6),
        "macro_f1": round(macro_f1, 6),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "misclassified_samples": misclassified_samples,
    }


def _resolve_output_dir(output_dir):
    # type: (Optional[str]) -> str
    if output_dir:
        if not os.path.isdir(output_dir):
            os.makedirs(output_dir)
        return output_dir
    return config.ensure_output_dir()


def _get_current_lr(optimizer, scheduler):
    # type: (Any, Any) -> float
    if hasattr(optimizer, "get_lr"):
        try:
            return float(optimizer.get_lr())
        except Exception:
            pass
    if hasattr(scheduler, "get_lr"):
        try:
            return float(scheduler.get_lr())
        except Exception:
            pass
    return float(scheduler)


def run_experiment(
    exp_name,
    exp_cfg=None,
    datasets=None,
    epochs_override=None,
    smoke_test=False,
    num_workers=0,
    data_dir=None,
    output_dir=None,
):
    # type: (str, Optional[Dict[str, Any]], Optional[Tuple[Any, Any, Any]], Optional[int], bool, int, Optional[str], Optional[str]) -> Dict[str, Any]
    """执行单组实验完整流程：训练 -> 验证选优保存 -> 加载最佳权重测试评估 -> 落盘 metrics.json。"""
    if exp_cfg is None:
        if exp_name not in config.EXPERIMENTS:
            raise KeyError("未知实验标识: {0}".format(exp_name))
        exp_cfg = config.EXPERIMENTS[exp_name]

    seed = int(config.SEED)
    set_seed(seed)
    device_str, device_name = setup_device()

    if datasets is None:
        datasets = load_cifar10(data_dir=data_dir)
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = datasets

    model_name = str(exp_cfg["model_name"])
    model = build_model(model_name)
    total_params, trainable_params = count_parameters(model)

    batch_size = int(exp_cfg.get("batch_size", config.BATCH_SIZE))
    augment = bool(exp_cfg.get("augment", False))

    if smoke_test:
        total_epochs = 1
    elif epochs_override is not None:
        total_epochs = int(epochs_override)
    else:
        total_epochs = int(exp_cfg["epochs"])

    if total_epochs <= 0:
        raise ValueError("epochs 必须为正整数，当前: {0}".format(total_epochs))

    base_output_dir = _resolve_output_dir(output_dir)
    exp_output_dir = os.path.join(base_output_dir, exp_name)
    if not os.path.isdir(exp_output_dir):
        os.makedirs(exp_output_dir)

    train_ds = CIFAR10Dataset(x_train, y_train, augment=augment)
    val_ds = CIFAR10Dataset(x_val, y_val, augment=False)
    test_ds = CIFAR10Dataset(x_test, y_test, augment=False)

    train_loader = paddle.io.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=int(num_workers),
    )
    val_loader = paddle.io.DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=int(num_workers),
    )
    test_loader = paddle.io.DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=int(num_workers),
    )

    opt_cfg = exp_cfg["optimizer"]
    sched_cfg = exp_cfg.get("scheduler")
    scheduler = build_scheduler(opt_cfg, sched_cfg, total_epochs)
    optimizer = build_optimizer(opt_cfg, model.parameters(), scheduler)
    loss_fn = nn.CrossEntropyLoss()

    best_ckpt_path = os.path.join(exp_output_dir, "best_model.pdparams")
    metrics_path = os.path.join(exp_output_dir, "metrics.json")

    print("\n============================================================")
    print("[{0}] model={1} | owner={2} | epochs={3} | augment={4} | device={5} ({6})".format(
        exp_name,
        model_name,
        exp_cfg.get("owner", ""),
        total_epochs,
        augment,
        device_str,
        device_name,
    ))
    print("参数量: total={0:,} | trainable={1:,}".format(total_params, trainable_params))
    print("============================================================")

    history = []  # type: List[Dict[str, Any]]
    best_val_acc = -1.0
    best_val_loss = 0.0
    best_epoch = 0
    total_train_start = time.time()

    for epoch in range(1, total_epochs + 1):
        epoch_start = time.time()
        current_lr = _get_current_lr(optimizer, scheduler)
        train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer)
        val_res = evaluate_loader(model, val_loader, loss_fn, collect_details=False)
        val_loss = float(val_res["loss"])
        val_acc = float(val_res["acc"])

        if hasattr(scheduler, "step"):
            scheduler.step()

        epoch_time = time.time() - epoch_start
        history.append({
            "epoch": int(epoch),
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "lr": round(current_lr, 8),
            "epoch_time_sec": round(epoch_time, 3),
        })

        saved_mark = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            paddle.save(model.state_dict(), best_ckpt_path)
            saved_mark = " *"

        print(
            "  Epoch {0:3d}/{1:3d} | lr={2:.6f} | "
            "train_loss={3:.4f} train_acc={4:.4f} | "
            "val_loss={5:.4f} val_acc={6:.4f} | {7:.1f}s{8}".format(
                epoch,
                total_epochs,
                current_lr,
                train_loss,
                train_acc,
                val_loss,
                val_acc,
                epoch_time,
                saved_mark,
            )
        )

    total_train_time = time.time() - total_train_start

    # 加载验证集最佳权重并在隔离测试集上执行全量评估
    if os.path.isfile(best_ckpt_path):
        state_dict = paddle.load(best_ckpt_path)
        model.set_state_dict(state_dict)

    test_eval = evaluate_loader(model, test_loader, loss_fn, collect_details=True)
    test_metrics = compute_classification_metrics(
        y_true=test_eval["y_true"],
        y_pred=test_eval["y_pred"],
        confidences=test_eval["confidences"],
        class_names=list(config.CLASS_NAMES),
        top_k_errors=24,
    )
    test_metrics["test_loss"] = round(float(test_eval["loss"]), 6)
    test_metrics["num_samples"] = int(test_eval["num_samples"])

    print(
        "[{0}] 测试集结果 (best_epoch={1}, best_val_acc={2:.4f}): "
        "test_loss={3:.4f} | test_acc={4:.4f} | macro_f1={5:.4f}".format(
            exp_name,
            best_epoch,
            best_val_acc,
            test_metrics["test_loss"],
            test_metrics["test_acc"],
            test_metrics["macro_f1"],
        )
    )

    try:
        best_checkpoint_rel = os.path.relpath(
            best_ckpt_path, config.REPO_ROOT
        ).replace("\\", "/")
    except ValueError:
        best_checkpoint_rel = os.path.abspath(best_ckpt_path).replace("\\", "/")

    metrics_payload = {
        "exp_name": exp_name,
        "label": exp_cfg.get("label", ""),
        "owner": exp_cfg.get("owner", ""),
        "model_name": model_name,
        "smoke_test": bool(smoke_test),
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "epochs": int(total_epochs),
            "planned_epochs": int(exp_cfg["epochs"]),
            "batch_size": int(batch_size),
            "augment": bool(augment),
            "optimizer": dict(opt_cfg),
            "scheduler": dict(sched_cfg) if sched_cfg else None,
            "seed": seed,
        },
        "environment": {
            "device": device_str,
            "device_name": device_name,
            "paddle_version": str(paddle.__version__),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "model_stats": {
            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
        },
        "training": {
            "best_epoch": int(best_epoch),
            "best_val_acc": round(float(best_val_acc), 6),
            "best_val_loss": round(float(best_val_loss), 6),
            "total_train_time_sec": round(float(total_train_time), 3),
            "best_checkpoint": best_checkpoint_rel,
            "history": history,
        },
        "test": test_metrics,
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

    return metrics_payload


def summarize_experiments(output_dir=None):
    # type: (Optional[str]) -> Tuple[str, List[Dict[str, Any]]]
    """扫描 outputs/*/metrics.json，重新生成 outputs/summary.csv 并返回汇总行。"""
    base_output_dir = _resolve_output_dir(output_dir)
    pattern = os.path.join(base_output_dir, "*", "metrics.json")
    metric_files = glob.glob(pattern)

    exp_order = list(config.EXPERIMENTS.keys())

    def _sort_key(path):
        exp_dir = os.path.basename(os.path.dirname(path))
        if exp_dir in exp_order:
            return (0, exp_order.index(exp_dir), exp_dir)
        return (1, len(exp_order), exp_dir)

    metric_files = sorted(metric_files, key=_sort_key)

    rows = []  # type: List[Dict[str, Any]]
    for path in metric_files:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as exc:
            print("[WARN] 跳过无法解析的指标文件 {0}: {1}".format(path, exc))
            continue

        cfg = data.get("config", {})
        env = data.get("environment", {})
        stats = data.get("model_stats", {})
        training = data.get("training", {})
        test = data.get("test", {})

        rows.append({
            "exp_name": data.get("exp_name", os.path.basename(os.path.dirname(path))),
            "model_name": data.get("model_name", ""),
            "owner": data.get("owner", ""),
            "label": data.get("label", ""),
            "augment": cfg.get("augment", ""),
            "epochs": cfg.get("epochs", ""),
            "batch_size": cfg.get("batch_size", ""),
            "total_params": stats.get("total_params", ""),
            "trainable_params": stats.get("trainable_params", ""),
            "best_epoch": training.get("best_epoch", ""),
            "best_val_acc": training.get("best_val_acc", ""),
            "test_acc": test.get("test_acc", ""),
            "test_loss": test.get("test_loss", ""),
            "macro_f1": test.get("macro_f1", ""),
            "total_train_time_sec": training.get("total_train_time_sec", ""),
            "smoke_test": data.get("smoke_test", ""),
            "device": env.get("device", ""),
            "paddle_version": env.get("paddle_version", ""),
            "seed": cfg.get("seed", ""),
        })

    summary_path = os.path.join(base_output_dir, "summary.csv")
    with open(summary_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    return summary_path, rows
