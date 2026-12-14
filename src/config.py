"""全局配置：随机种子、类别映射、跨平台数据路径探测与方案 A 七组实验预设。

⚠️ 团队约定：本文件为 Dev-1 主责，但集中冻结了全体成员共享的常量与 7 组实验配置
（含 Dev-2 负责的 exp3a~exp4）。修改 SEED / BATCH_SIZE / MEAN / STD / EXPERIMENTS
前需全员同步，避免跨机实验结果口径不一致。

兼容约束：仅使用 Python 3.7 语法与 PaddlePaddle 2.2.2 / 3.x 通用接口。
"""

import os

from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 全局随机种子（保证跨开发机数据切分与训练初始化完全一致）
# ---------------------------------------------------------------------------
SEED = 42

# ---------------------------------------------------------------------------
# CIFAR-10 基础信息
# ---------------------------------------------------------------------------
NUM_CLASSES = 10

CLASS_NAMES = [
    "airplane",   # 0
    "automobile", # 1
    "bird",       # 2
    "cat",        # 3
    "deer",       # 4
    "dog",        # 5
    "frog",       # 6
    "horse",      # 7
    "ship",       # 8
    "truck",      # 9
]

# 官方训练样本总数与固定分层切分规模（10 类）
NUM_TRAIN_TOTAL = 50000
NUM_TRAIN = 45000      # 每类 4500
NUM_VAL = 5000         # 每类 500
NUM_TEST = 10000       # 每类 1000（官方 test_batch，严格隔离）
PER_CLASS_TRAIN = 4500
PER_CLASS_VAL = 500
PER_CLASS_TEST = 1000

# 输入与归一化参数（CIFAR-10 通道均值 / 标准差）
IMAGE_SHAPE = (3, 32, 32)
BATCH_SIZE = 128
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

# ---------------------------------------------------------------------------
# 目录探测
# ---------------------------------------------------------------------------
# 仓库根目录（src/ 的上一级），用于定位本地数据集
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 本地开发机数据目录（已解压）
LOCAL_DATA_DIR = os.path.join(
    REPO_ROOT, "cifar-10-python", "cifar-10-batches-py"
)

# AI Studio 平台路径
AISTUDIO_WORK_DIR = "/home/aistudio/work"
AISTUDIO_EXTRACTED_DIR = os.path.join(AISTUDIO_WORK_DIR, "cifar-10-batches-py")
AISTUDIO_TAR_PATH = "/home/aistudio/data/cifar-10-python.tar.gz"

# 运行产物统一落盘目录（禁止写入系统盘临时目录）
OUTPUT_DIR = os.path.join(REPO_ROOT, "outputs")

CIFAR_BATCH_FILES = [
    "data_batch_1",
    "data_batch_2",
    "data_batch_3",
    "data_batch_4",
    "data_batch_5",
]
CIFAR_TEST_FILE = "test_batch"


def is_valid_cifar_dir(path):
    # type: (Optional[str]) -> bool
    """判断目录是否包含完整的 CIFAR-10 批次文件。"""
    if not path or not os.path.isdir(path):
        return False
    required = CIFAR_BATCH_FILES + [CIFAR_TEST_FILE]
    for fname in required:
        if not os.path.isfile(os.path.join(path, fname)):
            return False
    return True


def resolve_data_dir(override=None):
    # type: (Optional[str]) -> str
    """按优先级探测可用的已解压 CIFAR-10 目录。

    探测顺序：显式传入 -> 本地开发机目录 -> AI Studio 已解压目录。
    仅返回已存在的目录；若均不存在则抛出带探测清单的错误（解压 tar 包由
    dataset.resolve_data_dir 负责，本函数只做目录级探测）。
    """
    candidates = []  # type: List[str]
    if override:
        candidates.append(override)
    candidates.append(LOCAL_DATA_DIR)
    candidates.append(AISTUDIO_EXTRACTED_DIR)

    for cand in candidates:
        if is_valid_cifar_dir(cand):
            return cand

    if os.path.isfile(AISTUDIO_TAR_PATH):
        # 命中 AI Studio 压缩包：交由 dataset 层解压后重新调用本函数
        return ""

    detail_lines = ["未找到可用的 CIFAR-10 数据目录，已探测以下路径："]
    for cand in candidates:
        detail_lines.append("  - {0} (存在完整批次文件: {1})".format(
            cand, is_valid_cifar_dir(cand)
        ))
    detail_lines.append("  - {0} (tar 包存在: {1})".format(
        AISTUDIO_TAR_PATH, os.path.isfile(AISTUDIO_TAR_PATH)
    ))
    raise FileNotFoundError("\n".join(detail_lines))


def ensure_output_dir():
    # type: () -> str
    """确保工作区 outputs/ 存在并返回其路径。"""
    if not os.path.isdir(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    return OUTPUT_DIR


# ---------------------------------------------------------------------------
# 方案 A 七组实验预设（Dev-1 冻结全表，Dev-2 的 exp3/exp4 也在此登记）
# ---------------------------------------------------------------------------
# 字段说明：
#   model_name  : 传给 model factory（src/models.build_model）的模型标识
#   epochs      : 计划训练轮数
#   batch_size  : 批大小
#   augment     : 是否启用训练期随机增强
#   optimizer   : {type: adam|sgd, lr, weight_decay, (momentum)}
#   scheduler   : {type: cosine}
#   owner / label: 负责开发者与人类可读描述（仅供日志与报告引用）
_EXPERIMENTS = {
    "exp0_mlp": {
        "model_name": "mlp",
        "epochs": 40,
        "batch_size": BATCH_SIZE,
        "augment": True,
        "optimizer": {"type": "adam", "lr": 1e-3, "weight_decay": 1e-4},
        "scheduler": {"type": "cosine"},
        "owner": "Dev-1",
        "label": "全连接基线",
    },
    "exp1_lenet5": {
        "model_name": "lenet5",
        "epochs": 40,
        "batch_size": BATCH_SIZE,
        "augment": True,
        "optimizer": {"type": "adam", "lr": 1e-3, "weight_decay": 1e-4},
        "scheduler": {"type": "cosine"},
        "owner": "Dev-1",
        "label": "早期浅层 CNN 基线",
    },
    "exp2_vgg11_bn": {
        "model_name": "vgg11_bn",
        "epochs": 80,
        "batch_size": BATCH_SIZE,
        "augment": True,
        "optimizer": {
            "type": "sgd",
            "lr": 0.05,
            "momentum": 0.9,
            "weight_decay": 5e-4,
        },
        "scheduler": {"type": "cosine"},
        "owner": "Dev-1",
        "label": "深层纯 3x3 卷积堆叠代表",
    },
    "exp3a_resnet18_imagenet_stem": {
        "model_name": "resnet18_imagenet_stem",
        "epochs": 80,
        "batch_size": BATCH_SIZE,
        "augment": True,
        "optimizer": {
            "type": "sgd",
            "lr": 0.1,
            "momentum": 0.9,
            "weight_decay": 5e-4,
        },
        "scheduler": {"type": "cosine"},
        "owner": "Dev-2",
        "label": "标准 ImageNet 首层 ResNet-18 对照组",
    },
    "exp3b_resnet18_cifar": {
        "model_name": "resnet18_cifar",
        "epochs": 100,
        "batch_size": BATCH_SIZE,
        "augment": True,
        "optimizer": {
            "type": "sgd",
            "lr": 0.1,
            "momentum": 0.9,
            "weight_decay": 5e-4,
        },
        "scheduler": {"type": "cosine"},
        "owner": "Dev-2",
        "label": "核心主力模型（CIFAR 适配首层）",
    },
    "exp3c_resnet18_no_aug": {
        "model_name": "resnet18_cifar",
        "epochs": 100,
        "batch_size": BATCH_SIZE,
        "augment": False,
        "optimizer": {
            "type": "sgd",
            "lr": 0.1,
            "momentum": 0.9,
            "weight_decay": 5e-4,
        },
        "scheduler": {"type": "cosine"},
        "owner": "Dev-2",
        "label": "主力模型去除增强的消融对照组",
    },
    "exp4_densenet_cifar": {
        "model_name": "densenet_cifar",
        "epochs": 100,
        "batch_size": BATCH_SIZE,
        "augment": True,
        "optimizer": {
            "type": "sgd",
            "lr": 0.1,
            "momentum": 0.9,
            "weight_decay": 1e-4,
        },
        "scheduler": {"type": "cosine"},
        "owner": "Dev-2",
        "label": "轻量 DenseNet-BC 进阶对比组",
    },
}

EXPERIMENTS = _EXPERIMENTS  # type: Dict[str, Dict]
