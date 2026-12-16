"""真实日志驱动的多维度对比与诊断可视化模块（Dev-3 主责）。

职责：
  - 基于 outputs/<exp_name>/metrics.json 真实训练与测试日志生成全套报告图表；
  - 强制使用 Matplotlib 无头 Agg 后端，自动探测中文字体并在缺失时回退英文；
  - 部分实验缺失或尚处于 smoke_test 状态时安全跳过并提示，严禁填充估算/占位数据；
  - 不依赖 PaddlePaddle，仅使用标准库、NumPy、Matplotlib 与 src.config。

兼容约束：仅使用 Python 3.7 语法。
"""

import argparse
import json
import math
import os
import pickle
import sys
import tarfile
import warnings

from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import numpy as np

# 兼容 `python src/visualize.py` 与 `python -m src.visualize` 两种调用方式
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src import config  # noqa: E402


EVOLUTION_EXPS = [
    "exp0_mlp",
    "exp1_lenet5",
    "exp2_vgg11_bn",
    "exp3b_resnet18_cifar",
    "exp4_densenet_cifar",
]

ABLATION_EXPS = [
    "exp3a_resnet18_imagenet_stem",
    "exp3b_resnet18_cifar",
    "exp3c_resnet18_no_aug",
]

EXP_META = {
    "exp0_mlp": {
        "short_zh": "MLP 基线",
        "short_en": "MLP",
        "color": "#7f7f7f",
        "linestyle": "--",
        "marker": "o",
        "offset": (8, 8, "left", "bottom"),
    },
    "exp1_lenet5": {
        "short_zh": "LeNet-5",
        "short_en": "LeNet-5",
        "color": "#1f77b4",
        "linestyle": "-.",
        "marker": "s",
        "offset": (8, -6, "left", "top"),
    },
    "exp2_vgg11_bn": {
        "short_zh": "VGG-11 (BN)",
        "short_en": "VGG-11 (BN)",
        "color": "#ff7f0e",
        "linestyle": "-",
        "marker": "^",
        "offset": (-24, 16, "right", "bottom"),
    },
    "exp3a_resnet18_imagenet_stem": {
        "short_zh": "ResNet-18 (ImageNet首层)",
        "short_en": "ResNet-18 (ImageNet stem)",
        "color": "#d62728",
        "linestyle": "--",
        "marker": "D",
        "offset": (22, -22, "left", "top"),
    },
    "exp3b_resnet18_cifar": {
        "short_zh": "ResNet-18 (CIFAR主力)",
        "short_en": "ResNet-18 (CIFAR)",
        "color": "#2ca02c",
        "linestyle": "-",
        "marker": "*",
        "offset": (22, 6, "left", "center"),
    },
    "exp3c_resnet18_no_aug": {
        "short_zh": "ResNet-18 (无数据增强)",
        "short_en": "ResNet-18 (No Aug)",
        "color": "#9467bd",
        "linestyle": ":",
        "marker": "v",
        "offset": (-28, -2, "right", "center"),
    },
    "exp4_densenet_cifar": {
        "short_zh": "DenseNet-BC (L=40, k=12)",
        "short_en": "DenseNet-BC (L=40, k=12)",
        "color": "#17becf",
        "linestyle": "-",
        "marker": "P",
        "offset": (10, -4, "left", "center"),
    },
}

CHINESE_FONT_CANDIDATES = [
    "Microsoft YaHei",
    "SimHei",
    "WenQuanYi Micro Hei",
    "Noto Sans CJK SC",
    "PingFang SC",
    "STHeiti",
    "Source Han Sans SC",
]


def configure_matplotlib_font():
    # type: () -> bool
    """探测系统可用中文字体，命中则配置中文渲染，否则回退纯英文模式。"""
    available_fonts = set()
    for font_entry in font_manager.fontManager.ttflist:
        if getattr(font_entry, "name", None):
            available_fonts.add(font_entry.name)

    matched_font = None  # type: Optional[str]
    for candidate in CHINESE_FONT_CANDIDATES:
        if candidate in available_fonts:
            matched_font = candidate
            break

    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"

    if matched_font is not None:
        plt.rcParams["font.sans-serif"] = [matched_font, "DejaVu Sans"]
        print("[字体] 已启用中文字体: {0}".format(matched_font))
        return True

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    print("[字体] 未检测到中文字体，自动切换为纯英文图表标注模式。")
    return False


def _get_exp_label(exp_name, use_chinese):
    # type: (str, bool) -> str
    meta = EXP_META.get(exp_name)
    if meta:
        return str(meta["short_zh"] if use_chinese else meta["short_en"])
    return exp_name


def _get_exp_style(exp_name):
    # type: (str) -> Dict[str, Any]
    meta = EXP_META.get(exp_name)
    if meta:
        return meta
    return {
        "short_zh": exp_name,
        "short_en": exp_name,
        "color": "#333333",
        "linestyle": "-",
        "marker": "o",
        "offset": (8, 8, "left", "bottom"),
    }


def _style_axis(ax, grid_axis="both"):
    # type: (Any, str) -> None
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.35, linewidth=0.8)


def load_experiment_metrics(output_dir, include_smoke=False):
    # type: (str, bool) -> Dict[str, Dict[str, Any]]
    """按 config.EXPERIMENTS 顺序加载合法的真实实验日志，缺失或异常安全跳过。"""
    loaded = {}  # type: Dict[str, Dict[str, Any]]
    if not os.path.isdir(output_dir):
        print("[提示] 输出目录不存在，跳过加载: {0}".format(output_dir))
        return loaded

    for exp_name in config.EXPERIMENTS.keys():
        metrics_path = os.path.join(output_dir, exp_name, "metrics.json")
        if not os.path.isfile(metrics_path):
            print("[跳过] 未找到实验日志: {0}".format(metrics_path))
            continue

        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            print("[跳过] 日志读取或解析失败 ({0}): {1}".format(metrics_path, exc))
            continue

        if not isinstance(data, dict):
            print("[跳过] 日志格式非法 (非字典): {0}".format(metrics_path))
            continue

        if bool(data.get("smoke_test", False)) and not include_smoke:
            print("[跳过] 实验 {0} 为 smoke_test=True 冒烟日志，正式图表不予收录。".format(exp_name))
            continue

        if "training" not in data or "test" not in data or "model_stats" not in data:
            print("[跳过] 实验 {0} 缺少关键字段 (training/test/model_stats)。".format(exp_name))
            continue

        loaded[exp_name] = data

    print("[加载] 共读取 {0}/{1} 组有效实验日志。".format(len(loaded), len(config.EXPERIMENTS)))
    return loaded


def _plot_curve_panel(
    metrics_map,
    exp_order,
    save_path,
    title_zh,
    title_en,
    use_chinese,
    dpi,
):
    # type: (Dict[str, Dict[str, Any]], List[str], str, str, str, bool, int) -> Optional[str]
    """绘制 2x2 训练/验证 Loss 与 Accuracy 收敛对比曲线。"""
    active_exps = [name for name in exp_order if name in metrics_map]
    if not active_exps:
        print("[跳过] {0} 无可用实验日志，跳过生成。".format(os.path.basename(save_path)))
        return None

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    panels = [
        (axes[0, 0], "train_loss", "训练集损失 (Train Loss)", "Train Loss"),
        (axes[0, 1], "val_loss", "验证集损失 (Val Loss)", "Validation Loss"),
        (axes[1, 0], "train_acc", "训练集准确率 (Train Accuracy)", "Train Accuracy (%)"),
        (axes[1, 1], "val_acc", "验证集准确率 (Val Accuracy)", "Validation Accuracy (%)"),
    ]

    for exp_name in active_exps:
        payload = metrics_map[exp_name]
        history = payload.get("training", {}).get("history", [])
        if not history:
            print("[提示] 实验 {0} 的 training.history 为空，跳过曲线绘制。".format(exp_name))
            continue

        epochs = [int(item["epoch"]) for item in history]
        style = _get_exp_style(exp_name)
        label = _get_exp_label(exp_name, use_chinese)
        is_main = exp_name == "exp3b_resnet18_cifar"
        lw = 2.4 if is_main else 1.8

        for ax, field, _, _ in panels:
            values = [float(item[field]) for item in history]
            if field.endswith("_acc"):
                values = [v * 100.0 for v in values]
            ax.plot(
                epochs,
                values,
                label=label,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=lw,
                alpha=0.92,
            )

    for ax, field, p_title_zh, p_title_en in panels:
        _style_axis(ax, grid_axis="both")
        ax.set_title(p_title_zh if use_chinese else p_title_en, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("训练轮次 (Epoch)" if use_chinese else "Epoch", fontsize=10)
        if field.endswith("_acc"):
            ax.set_ylabel("准确率 (%)" if use_chinese else "Accuracy (%)", fontsize=10)
            ax.set_ylim(0, 102)
        else:
            ax.set_ylabel("交叉熵损失 (Loss)" if use_chinese else "Cross-Entropy Loss", fontsize=10)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.935),
            ncol=min(len(handles), 3),
            frameon=True,
            fontsize=9.5,
        )

    fig.suptitle(
        title_zh if use_chinese else title_en,
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.88])
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("[生成] {0}".format(save_path))
    return save_path


def plot_evolution_curves(metrics_map, figures_dir, use_chinese, dpi=300):
    # type: (Dict[str, Dict[str, Any]], str, bool, int) -> Optional[str]
    """生成架构演进组收敛曲线。"""
    save_path = os.path.join(figures_dir, "training_curves_evolution.png")
    return _plot_curve_panel(
        metrics_map=metrics_map,
        exp_order=EVOLUTION_EXPS,
        save_path=save_path,
        title_zh="CIFAR-10 经典网络演进训练与验证收敛曲线",
        title_en="CIFAR-10 Classic CNN Evolution: Training & Validation Curves",
        use_chinese=use_chinese,
        dpi=dpi,
    )


def plot_ablation_curves(metrics_map, figures_dir, use_chinese, dpi=300):
    # type: (Dict[str, Dict[str, Any]], str, bool, int) -> Optional[str]
    """生成 ResNet-18 消融实验组收敛曲线。"""
    save_path = os.path.join(figures_dir, "training_curves_ablation.png")
    return _plot_curve_panel(
        metrics_map=metrics_map,
        exp_order=ABLATION_EXPS,
        save_path=save_path,
        title_zh="ResNet-18 消融对比：首层结构改造与数据增强影响",
        title_en="ResNet-18 Ablation: Stem Design & Data Augmentation Curves",
        use_chinese=use_chinese,
        dpi=dpi,
    )


def plot_acc_vs_params(metrics_map, figures_dir, use_chinese, dpi=300):
    # type: (Dict[str, Dict[str, Any]], str, bool, int) -> Optional[str]
    """生成测试准确率 vs 可训练参数量（对数横轴）散点效率图。"""
    if not metrics_map:
        print("[跳过] 无可用实验日志，跳过生成 acc_vs_params.png")
        return None

    save_path = os.path.join(figures_dir, "acc_vs_params.png")
    fig, ax = plt.subplots(figsize=(10.5, 6.6))

    for exp_name, payload in metrics_map.items():
        model_stats = payload.get("model_stats", {})
        test_info = payload.get("test", {})
        if "trainable_params" not in model_stats or "test_acc" not in test_info:
            continue

        trainable_params = float(model_stats["trainable_params"])
        test_acc_pct = float(test_info["test_acc"]) * 100.0
        style = _get_exp_style(exp_name)
        label = _get_exp_label(exp_name, use_chinese)
        size = 240 if exp_name == "exp3b_resnet18_cifar" else 135

        ax.scatter(
            trainable_params,
            test_acc_pct,
            s=size,
            color=style["color"],
            marker=style["marker"],
            edgecolors="#222222",
            linewidths=0.9,
            zorder=4,
            label=label,
        )

        params_m = trainable_params / 1e6
        if params_m >= 1.0:
            param_str = "{0:.2f}M".format(params_m)
        else:
            param_str = "{0:.1f}K".format(trainable_params / 1e3)

        dx, dy, ha, va = style["offset"]
        ann_text = "{0}\n({1}, {2:.2f}%)".format(label, param_str, test_acc_pct)
        ax.annotate(
            ann_text,
            xy=(trainable_params, test_acc_pct),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8.8,
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=style["color"], alpha=0.90, lw=0.9),
            arrowprops=dict(arrowstyle="-", color=style["color"], lw=0.9, shrinkA=0, shrinkB=4),
            zorder=5,
        )

    ax.set_xscale("log")
    _style_axis(ax, grid_axis="both")
    ax.set_xlim(3.2e4, 8.5e7)
    ax.set_ylim(50, 100)

    if use_chinese:
        ax.set_title("CIFAR-10 模型测试准确率与可训练参数量效率对比", fontsize=13.5, fontweight="bold", pad=12)
        ax.set_xlabel("可训练参数量（trainable_params，对数刻度）", fontsize=11)
        ax.set_ylabel("测试集准确率 (%)", fontsize=11)
    else:
        ax.set_title("CIFAR-10 Test Accuracy vs. Trainable Parameters", fontsize=13.5, fontweight="bold", pad=12)
        ax.set_xlabel("Trainable Parameters (trainable_params, Log Scale)", fontsize=11)
        ax.set_ylabel("Test Accuracy (%)", fontsize=11)

    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("[生成] {0}".format(save_path))
    return save_path


def plot_test_metrics_bar(metrics_map, figures_dir, use_chinese, dpi=300):
    # type: (Dict[str, Dict[str, Any]], str, bool, int) -> Optional[str]
    """生成各实验组 Test Accuracy 与 Macro-F1 横向柱状对比图。"""
    if not metrics_map:
        print("[跳过] 无可用实验日志，跳过生成 test_metrics_comparison.png")
        return None

    save_path = os.path.join(figures_dir, "test_metrics_comparison.png")
    exp_names = list(metrics_map.keys())
    y_pos = np.arange(len(exp_names))
    bar_h = 0.36

    test_accs = [float(metrics_map[k]["test"]["test_acc"]) * 100.0 for k in exp_names]
    macro_f1s = [float(metrics_map[k]["test"]["macro_f1"]) * 100.0 for k in exp_names]
    labels = [_get_exp_label(k, use_chinese) for k in exp_names]

    fig, ax = plt.subplots(figsize=(11.2, max(5.2, 0.85 * len(exp_names) + 1.5)))
    bars_acc = ax.barh(
        y_pos + bar_h / 2.0,
        test_accs,
        height=bar_h,
        color="#2b6cb0",
        label="测试准确率 (Test Accuracy)" if use_chinese else "Test Accuracy (%)",
        alpha=0.92,
    )
    bars_f1 = ax.barh(
        y_pos - bar_h / 2.0,
        macro_f1s,
        height=bar_h,
        color="#38a169",
        label="宏平均 F1 (Macro-F1)" if use_chinese else "Macro-F1 (%)",
        alpha=0.88,
    )

    for bar in bars_acc:
        w = float(bar.get_width())
        ax.text(w + 0.5, bar.get_y() + bar.get_height() / 2.0, "{0:.2f}%".format(w), va="center", ha="left", fontsize=8.8)
    for bar in bars_f1:
        w = float(bar.get_width())
        ax.text(w + 0.5, bar.get_y() + bar.get_height() / 2.0, "{0:.2f}%".format(w), va="center", ha="left", fontsize=8.8)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(45, 103)
    _style_axis(ax, grid_axis="x")

    if use_chinese:
        ax.set_title("各实验组隔离测试集准确率与 Macro-F1 对比", fontsize=13.5, fontweight="bold", pad=30)
        ax.set_xlabel("指标值 (%)", fontsize=11)
    else:
        ax.set_title("Test Accuracy & Macro-F1 Across Experiments", fontsize=13.5, fontweight="bold", pad=30)
        ax.set_xlabel("Score (%)", fontsize=11)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.075),
        ncol=2,
        frameon=True,
        fontsize=9.5,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("[生成] {0}".format(save_path))
    return save_path


def plot_confusion_matrix(metrics_map, main_exp, figures_dir, use_chinese, dpi=300):
    # type: (Dict[str, Dict[str, Any]], str, str, bool, int) -> Optional[str]
    """生成主力模型 10x10 混淆矩阵热力图。"""
    if main_exp not in metrics_map:
        print("[跳过] 主力实验 {0} 日志缺失，跳过生成混淆矩阵。".format(main_exp))
        return None

    cm_raw = metrics_map[main_exp].get("test", {}).get("confusion_matrix")
    if not cm_raw:
        print("[跳过] 实验 {0} 缺少 test.confusion_matrix 字段，跳过生成混淆矩阵。".format(main_exp))
        return None

    cm = np.asarray(cm_raw, dtype=np.int64)
    class_names = list(config.CLASS_NAMES)
    if cm.shape != (len(class_names), len(class_names)):
        print("[跳过] 混淆矩阵维度异常 ({0})，跳过生成。".format(cm.shape))
        return None

    save_path = os.path.join(figures_dir, "exp3b_confusion_matrix.png")
    fig, ax = plt.subplots(figsize=(9.2, 8.0))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("样本数量" if use_chinese else "Sample Count", fontsize=10)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=9.8)
    ax.set_yticklabels(class_names, fontsize=9.8)

    thresh = float(cm.max()) / 2.0 if cm.size > 0 else 0.0
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            val = int(cm[row, col])
            txt_color = "white" if float(val) > thresh else "#1a202c"
            weight = "bold" if row == col or val >= 30 else "normal"
            ax.text(col, row, str(val), ha="center", va="center", color=txt_color, fontsize=9.0, fontweight=weight)

    test_acc = float(metrics_map[main_exp]["test"].get("test_acc", 0.0)) * 100.0
    exp_label = _get_exp_label(main_exp, use_chinese)
    if use_chinese:
        ax.set_title("{0} 测试集 10×10 混淆矩阵 (Test Acc = {1:.2f}%)".format(exp_label, test_acc), fontsize=12.8, fontweight="bold", pad=12)
        ax.set_xlabel("预测类别 (Predicted Label)", fontsize=11)
        ax.set_ylabel("真实类别 (True Label)", fontsize=11)
    else:
        ax.set_title("{0} Confusion Matrix (Test Acc = {1:.2f}%)".format(exp_label, test_acc), fontsize=12.8, fontweight="bold", pad=12)
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("True Label", fontsize=11)

    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("[生成] {0}".format(save_path))
    return save_path


def plot_per_class_metrics(metrics_map, main_exp, figures_dir, use_chinese, dpi=300):
    # type: (Dict[str, Dict[str, Any]], str, str, bool, int) -> Optional[str]
    """生成主力模型各类别 Precision / Recall / F1 分组柱状图。"""
    if main_exp not in metrics_map:
        print("[跳过] 主力实验 {0} 日志缺失，跳过生成各类别指标图。".format(main_exp))
        return None

    per_class = metrics_map[main_exp].get("test", {}).get("per_class")
    if not isinstance(per_class, dict) or not per_class:
        print("[跳过] 实验 {0} 缺少 test.per_class 字段，跳过生成各类别指标图。".format(main_exp))
        return None

    class_names = list(config.CLASS_NAMES)
    precisions = [float(per_class[c]["precision"]) * 100.0 for c in class_names]
    recalls = [float(per_class[c]["recall"]) * 100.0 for c in class_names]
    f1s = [float(per_class[c]["f1"]) * 100.0 for c in class_names]

    save_path = os.path.join(figures_dir, "exp3b_per_class_metrics.png")
    x = np.arange(len(class_names), dtype=np.float64) * 1.18
    w = 0.30

    fig, ax = plt.subplots(figsize=(16.5, 6.0))
    b_prec = ax.bar(x - w, precisions, width=w, color="#3182ce", label="精确率 (Precision)" if use_chinese else "Precision (%)")
    b_rec = ax.bar(x, recalls, width=w, color="#dd6b20", label="召回率 (Recall)" if use_chinese else "Recall (%)")
    b_f1 = ax.bar(x + w, f1s, width=w, color="#2f855a", label="F1 分数 (F1)" if use_chinese else "F1 Score (%)")

    for bars in (b_prec, b_rec, b_f1):
        for bar in bars:
            h = float(bar.get_height())
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.25,
                "{0:.1f}".format(h),
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=20, ha="right", fontsize=10)
    ax.set_ylim(80, 101.5)
    _style_axis(ax, grid_axis="y")

    exp_label = _get_exp_label(main_exp, use_chinese)
    if use_chinese:
        ax.set_title("{0} 各类别 Precision / Recall / F1 诊断".format(exp_label), fontsize=13.2, fontweight="bold", pad=30)
        ax.set_ylabel("百分比 (%)", fontsize=11)
    else:
        ax.set_title("{0} Per-Class Precision, Recall & F1".format(exp_label), fontsize=13.2, fontweight="bold", pad=30)
        ax.set_ylabel("Score (%)", fontsize=11)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=3,
        frameon=True,
        fontsize=9.5,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("[生成] {0}".format(save_path))
    return save_path


def load_cifar10_test_images(data_dir=None):
    # type: (Optional[str]) -> Optional[np.ndarray]
    """使用纯标准库 + NumPy 读取官方 test_batch，返回 uint8 的 (10000, 3, 32, 32)。"""
    try:
        resolved = config.resolve_data_dir(data_dir)
    except FileNotFoundError as exc:
        print("[提示] 未找到 CIFAR-10 数据集，跳过误判样本拼图: {0}".format(exc))
        return None

    if not resolved and os.path.isfile(config.AISTUDIO_TAR_PATH):
        if not os.path.isdir(config.AISTUDIO_WORK_DIR):
            os.makedirs(config.AISTUDIO_WORK_DIR)
        with tarfile.open(config.AISTUDIO_TAR_PATH, "r:gz") as tf:
            tf.extractall(config.AISTUDIO_WORK_DIR)
        resolved = config.resolve_data_dir()

    if not resolved:
        print("[提示] 无法定位 CIFAR-10 test_batch，跳过误判样本拼图。")
        return None

    test_path = os.path.join(resolved, config.CIFAR_TEST_FILE)
    if not os.path.isfile(test_path):
        print("[提示] 测试批次文件不存在 ({0})，跳过误判样本拼图。".format(test_path))
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Warning)
        with open(test_path, "rb") as f:
            batch = pickle.load(f, encoding="latin1")
    data = np.asarray(batch["data"], dtype=np.uint8)
    images = data.reshape(
        data.shape[0],
        config.IMAGE_SHAPE[0],
        config.IMAGE_SHAPE[1],
        config.IMAGE_SHAPE[2],
    )
    return images


def plot_misclassified_samples(metrics_map, main_exp, figures_dir, data_dir, use_chinese, dpi=300, max_samples=24):
    # type: (Dict[str, Dict[str, Any]], str, str, Optional[str], bool, int, int) -> Optional[str]
    """生成主力模型高置信度误判样本拼图（对应 test_batch 原始 0-based 索引）。"""
    if main_exp not in metrics_map:
        print("[跳过] 主力实验 {0} 日志缺失，跳过生成误判样本拼图。".format(main_exp))
        return None

    samples = metrics_map[main_exp].get("test", {}).get("misclassified_samples", [])
    if not samples:
        print("[跳过] 实验 {0} 无 misclassified_samples 记录，跳过生成误判样本拼图。".format(main_exp))
        return None

    test_images = load_cifar10_test_images(data_dir=data_dir)
    if test_images is None:
        return None

    selected = samples[:max_samples]
    count = len(selected)
    ncols = 6 if count > 16 else 4
    nrows = int(math.ceil(float(count) / float(ncols)))

    save_path = os.path.join(figures_dir, "exp3b_misclassified_samples.png")
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.15, nrows * 2.35))
    axes_flat = np.asarray(axes).reshape(-1)

    for idx, ax in enumerate(axes_flat):
        if idx >= count:
            ax.axis("off")
            continue

        item = selected[idx]
        sample_idx = int(item["index"])
        if sample_idx < 0 or sample_idx >= test_images.shape[0]:
            ax.axis("off")
            continue

        img_hwc = np.transpose(test_images[sample_idx], (1, 2, 0))
        ax.imshow(img_hwc, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])

        true_cls = str(item["true_class"])
        pred_cls = str(item["pred_class"])
        conf_pct = float(item["confidence"]) * 100.0
        ax.set_title(
            "#{0} ({1:.1f}%)\nT:{2} / P:{3}".format(sample_idx, conf_pct, true_cls, pred_cls),
            fontsize=8.4,
            pad=4,
            color="#9b2c2c",
        )

    exp_label = _get_exp_label(main_exp, use_chinese)
    if use_chinese:
        fig.suptitle(
            "{0} 高置信度误判测试样本拼图 (T=真实, P=预测, 共 {1} 例)".format(exp_label, count),
            fontsize=13,
            fontweight="bold",
            y=0.985,
        )
    else:
        fig.suptitle(
            "{0} High-Confidence Misclassified Samples (T=True, P=Pred, n={1})".format(exp_label, count),
            fontsize=13,
            fontweight="bold",
            y=0.985,
        )

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("[生成] {0}".format(save_path))
    return save_path


def generate_all_figures(
    output_dir=config.OUTPUT_DIR,
    figures_dir=None,
    data_dir=None,
    main_exp="exp3b_resnet18_cifar",
    dpi=300,
    include_smoke=False,
):
    # type: (str, Optional[str], Optional[str], str, int, bool) -> List[str]
    """生成全套报告图表，返回成功生成的图像路径列表。"""
    target_figures_dir = figures_dir if figures_dir else os.path.join(output_dir, "figures")
    if not os.path.isdir(target_figures_dir):
        os.makedirs(target_figures_dir)

    use_chinese = configure_matplotlib_font()
    metrics_map = load_experiment_metrics(output_dir=output_dir, include_smoke=include_smoke)
    if not metrics_map:
        print("[提示] 未加载到任何有效实验日志，未生成图表。")
        return []

    generated = []  # type: List[str]
    candidates = [
        plot_evolution_curves(metrics_map, target_figures_dir, use_chinese, dpi=dpi),
        plot_ablation_curves(metrics_map, target_figures_dir, use_chinese, dpi=dpi),
        plot_acc_vs_params(metrics_map, target_figures_dir, use_chinese, dpi=dpi),
        plot_test_metrics_bar(metrics_map, target_figures_dir, use_chinese, dpi=dpi),
        plot_confusion_matrix(metrics_map, main_exp, target_figures_dir, use_chinese, dpi=dpi),
        plot_per_class_metrics(metrics_map, main_exp, target_figures_dir, use_chinese, dpi=dpi),
        plot_misclassified_samples(
            metrics_map, main_exp, target_figures_dir, data_dir, use_chinese, dpi=dpi
        ),
    ]
    for path in candidates:
        if path is not None:
            generated.append(path)

    print("[完成] 共生成 {0} 张图表，输出目录: {1}".format(len(generated), target_figures_dir))
    return generated


def parse_args(argv=None):
    # type: (Optional[List[str]]) -> argparse.Namespace
    parser = argparse.ArgumentParser(description="CIFAR-10 真实实验日志多维度可视化脚本 (Dev-3)")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=config.OUTPUT_DIR,
        help="实验输出根目录（默认: outputs/）",
    )
    parser.add_argument(
        "--figures-dir",
        type=str,
        default=None,
        help="图表输出目录（默认: <output-dir>/figures）",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="可选 CIFAR-10 数据目录路径，用于加载 test_batch 绘制误判样本",
    )
    parser.add_argument(
        "--main-exp",
        type=str,
        default="exp3b_resnet18_cifar",
        help="主力诊断实验名称（默认: exp3b_resnet18_cifar）",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="输出图像分辨率 DPI（默认: 300）",
    )
    parser.add_argument(
        "--include-smoke",
        action="store_true",
        help="是否包含 smoke_test=True 的日志（默认仅使用正式实验日志）",
    )
    return parser.parse_args(argv)


def main(argv=None):
    # type: (Optional[List[str]]) -> int
    args = parse_args(argv)
    generate_all_figures(
        output_dir=args.output_dir,
        figures_dir=args.figures_dir,
        data_dir=args.data_dir,
        main_exp=args.main_exp,
        dpi=args.dpi,
        include_smoke=bool(args.include_smoke),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
