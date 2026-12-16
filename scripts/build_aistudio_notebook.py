"""AI Studio 自包含提交版 Notebook 构建脚本（Dev-3 主责）。

职责：
  - 将 CIFAR-10 配置、跨平台数据管道、6 种经典网络模型、训练评估引擎
    与可视化诊断流程按依赖顺序自包含组装为单个 Jupyter Notebook：
    notebooks/cifar10_classic_cnn_aistudio.ipynb；
  - 生成后自动校验 nbformat 4 结构、零外部 src.* 依赖，以及全部代码单元格
    的 Python 3.7 AST 语法兼容性。

兼容约束：本脚本及生成的 Notebook 均严格遵守 Python 3.7 语法与 PaddlePaddle 2.2.2+ API。
"""

import ast
import json
import os
import sys

from typing import Any, Dict, List


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUTPUT_NB = os.path.join(
    REPO_ROOT, "notebooks", "cifar10_classic_cnn_aistudio.ipynb"
)


def _to_source_lines(text):
    # type: (str) -> List[str]
    cleaned = text.strip("\n")
    if not cleaned:
        return []
    return cleaned.splitlines(True)


def make_markdown_cell(text):
    # type: (str) -> Dict[str, Any]
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _to_source_lines(text),
    }


def make_code_cell(code):
    # type: (str) -> Dict[str, Any]
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _to_source_lines(code),
    }


CELL_1_MD = """# CIFAR-10 图像分类：经典卷积神经网络演进与消融实验（AI Studio 提交版）

本项目为北京交通大学《人工智能》课程大作业（AI Studio 项目 ID：`10946326`），采用**方案 A（经典网络演进 + 关键消融）**与五人协同开发架构：
- **基础与演进模型**：`MLP` → `LeNet-5`（3 通道适配）→ `VGG-11 (BN)` → `ResNet-18`（CIFAR 适配首层）→ `DenseNet-BC (L=40, k=12)`；
- **关键消融对照**：ImageNet 标准首层 vs CIFAR 小图首层、训练期随机数据增强开关对比；
- **环境兼容**：严格遵守 `Python 3.7` 语法与 `PaddlePaddle 2.2.2` / `3.x` 通用 API，兼容本地 GPU 与 AI Studio 平台（含免费 CPU 环境）。

## 双运行模式说明（Cell 5）
- **`eval_checkpoint`（权重复评模式）**：若检测到主力模型 `exp3b_resnet18_cifar` 最佳权重 `best_model.pdparams`（支持 `/home/aistudio/work/` 与工作区 `outputs/` 路径），自动校验 SHA-256 与 `state_dict` 后加载权重，在 10,000 张测试集上复现 **94.76%** 准确率与分类诊断报告。
- **`demo_train`（轻量训练演示模式）**：若未放置预训练权重，自动执行 `exp1_lenet5` 的 1-epoch 端到端训练 → 验证选优 → 隔离测试评估全链路（免费 CPU 亦可快速跑通）。
- 默认 `RUN_MODE = "auto"`：有权重时自动复评，无权重时自动演示轻量训练流程。"""


CELL_2_CODE = """# ==============================================================================
# 1. 基础环境初始化、全局配置与跨平台路径探测
# ==============================================================================
import datetime
import hashlib
import json
import math
import os
import pickle
import platform
import random
import tarfile
import time
import warnings

from typing import Any, Dict, List, Optional, Tuple

import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import numpy as np
import paddle
import paddle.nn as nn

# ------------------------------------------------------------------------------
# 全局常量与随机种子
# ------------------------------------------------------------------------------
SEED = 42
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

NUM_TRAIN_TOTAL = 50000
NUM_TRAIN = 45000
NUM_VAL = 5000
NUM_TEST = 10000
PER_CLASS_TRAIN = 4500
PER_CLASS_VAL = 500
PER_CLASS_TEST = 1000

IMAGE_SHAPE = (3, 32, 32)
BATCH_SIZE = 128
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

# 跨平台路径常量（AI Studio 与本地开发机双兼容）
AISTUDIO_WORK_DIR = "/home/aistudio/work"
AISTUDIO_EXTRACTED_DIR = os.path.join(AISTUDIO_WORK_DIR, "cifar-10-batches-py")
AISTUDIO_TAR_PATH = "/home/aistudio/data/cifar-10-python.tar.gz"
LOCAL_DATA_CANDIDATES = [
    os.path.join(os.getcwd(), "cifar-10-python", "cifar-10-batches-py"),
    os.path.join(os.path.dirname(os.getcwd()), "cifar-10-python", "cifar-10-batches-py"),
    AISTUDIO_EXTRACTED_DIR,
]

CIFAR_BATCH_FILES = [
    "data_batch_1",
    "data_batch_2",
    "data_batch_3",
    "data_batch_4",
    "data_batch_5",
]
CIFAR_TEST_FILE = "test_batch"

EXPERIMENTS = {
    "exp0_mlp": {
        "model_name": "mlp",
        "epochs": 40,
        "batch_size": BATCH_SIZE,
        "augment": True,
        "optimizer": {"type": "adam", "lr": 1e-3, "weight_decay": 1e-4},
        "scheduler": {"type": "cosine"},
        "label": "全连接基线",
    },
    "exp1_lenet5": {
        "model_name": "lenet5",
        "epochs": 40,
        "batch_size": BATCH_SIZE,
        "augment": True,
        "optimizer": {"type": "adam", "lr": 1e-3, "weight_decay": 1e-4},
        "scheduler": {"type": "cosine"},
        "label": "早期浅层 CNN 基线",
    },
    "exp2_vgg11_bn": {
        "model_name": "vgg11_bn",
        "epochs": 80,
        "batch_size": BATCH_SIZE,
        "augment": True,
        "optimizer": {"type": "sgd", "lr": 0.05, "momentum": 0.9, "weight_decay": 5e-4},
        "scheduler": {"type": "cosine"},
        "label": "深层纯 3x3 卷积堆叠代表",
    },
    "exp3a_resnet18_imagenet_stem": {
        "model_name": "resnet18_imagenet_stem",
        "epochs": 80,
        "batch_size": BATCH_SIZE,
        "augment": True,
        "optimizer": {"type": "sgd", "lr": 0.1, "momentum": 0.9, "weight_decay": 5e-4},
        "scheduler": {"type": "cosine"},
        "label": "标准 ImageNet 首层 ResNet-18 对照组",
    },
    "exp3b_resnet18_cifar": {
        "model_name": "resnet18_cifar",
        "epochs": 100,
        "batch_size": BATCH_SIZE,
        "augment": True,
        "optimizer": {"type": "sgd", "lr": 0.1, "momentum": 0.9, "weight_decay": 5e-4},
        "scheduler": {"type": "cosine"},
        "label": "核心主力模型（CIFAR 适配首层）",
    },
    "exp3c_resnet18_no_aug": {
        "model_name": "resnet18_cifar",
        "epochs": 100,
        "batch_size": BATCH_SIZE,
        "augment": False,
        "optimizer": {"type": "sgd", "lr": 0.1, "momentum": 0.9, "weight_decay": 5e-4},
        "scheduler": {"type": "cosine"},
        "label": "主力模型去除增强的消融对照组",
    },
    "exp4_densenet_cifar": {
        "model_name": "densenet_cifar",
        "epochs": 100,
        "batch_size": BATCH_SIZE,
        "augment": True,
        "optimizer": {"type": "sgd", "lr": 0.1, "momentum": 0.9, "weight_decay": 1e-4},
        "scheduler": {"type": "cosine"},
        "label": "轻量 DenseNet-BC 进阶对比组",
    },
}


def set_seed(seed):
    # type: (int) -> None
    random.seed(seed)
    np.random.seed(seed)
    paddle.seed(seed)


def setup_device():
    # type: () -> Tuple[str, str]
    use_cuda = False
    try:
        use_cuda = bool(paddle.is_compiled_with_cuda())
    except Exception:
        use_cuda = False

    if use_cuda:
        device_str = "gpu:0"
        try:
            paddle.set_device(device_str)
            device_name = "CUDA GPU"
            try:
                device_name = str(paddle.device.cuda.get_device_name(0))
            except Exception:
                device_name = "CUDA GPU"
            return device_str, device_name
        except Exception:
            pass

    paddle.set_device("cpu")
    return "cpu", "CPU"


def configure_matplotlib_font():
    # type: () -> bool
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "WenQuanYi Micro Hei",
        "Noto Sans CJK SC",
        "PingFang SC",
        "STHeiti",
        "Source Han Sans SC",
    ]
    available = set()
    for entry in font_manager.fontManager.ttflist:
        if getattr(entry, "name", None):
            available.add(entry.name)

    matched = None  # type: Optional[str]
    for cand in candidates:
        if cand in available:
            matched = cand
            break

    plt.rcParams["axes.unicode_minus"] = False
    if matched is not None:
        plt.rcParams["font.sans-serif"] = [matched, "DejaVu Sans"]
        return True
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    return False


def get_output_root():
    # type: () -> str
    if os.path.isdir(AISTUDIO_WORK_DIR):
        out_dir = os.path.join(AISTUDIO_WORK_DIR, "outputs")
    else:
        out_dir = os.path.join(os.getcwd(), "outputs")
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    return out_dir


set_seed(SEED)
DEVICE_STR, DEVICE_NAME = setup_device()
USE_CHINESE = configure_matplotlib_font()
OUTPUT_ROOT = get_output_root()

print("Python 版本:", platform.python_version())
print("PaddlePaddle 版本:", paddle.__version__)
print("运行设备:", DEVICE_STR, "(", DEVICE_NAME, ")")
print("中文字体支持:", USE_CHINESE)
print("持久化输出目录:", OUTPUT_ROOT)"""


CELL_3_MD = """## 2. 数据自动解压、确定性分层切分与纯 NumPy 预处理

- 自动探测本地已解压目录或 AI Studio `/home/aistudio/data/cifar-10-python.tar.gz`（按需解压至 `/home/aistudio/work/cifar-10-batches-py`）；
- 官方 50,000 训练样本按每类独立随机种子切分为 **45,000 训练 / 5,000 验证**（每类 4,500 / 500 严格均衡）；
- 官方 10,000 张 `test_batch` 严格隔离，仅用于最终测试评估；
- 预处理与训练期随机增强（四周补零 4px 后 `32×32` 随机裁剪 + 概率 0.5 水平翻转）全部采用纯 NumPy 实现，消除 Paddle 2.x/3.x 视觉变换行为差异。"""


CELL_4_CODE = """# ==============================================================================
# 2. CIFAR-10 数据管道（兼容本地目录与 AI Studio tar.gz 自动解压）
# ==============================================================================
def is_valid_cifar_dir(path):
    # type: (Optional[str]) -> bool
    if not path or not os.path.isdir(path):
        return False
    for fname in CIFAR_BATCH_FILES + [CIFAR_TEST_FILE]:
        if not os.path.isfile(os.path.join(path, fname)):
            return False
    return True


def resolve_data_dir(data_dir=None):
    # type: (Optional[str]) -> str
    candidates = []  # type: List[str]
    if data_dir:
        candidates.append(data_dir)
    candidates.extend(LOCAL_DATA_CANDIDATES)

    for cand in candidates:
        if is_valid_cifar_dir(cand):
            return cand

    if os.path.isfile(AISTUDIO_TAR_PATH):
        print("[数据] 命中 AI Studio 压缩包，正在解压至:", AISTUDIO_WORK_DIR)
        if not os.path.isdir(AISTUDIO_WORK_DIR):
            os.makedirs(AISTUDIO_WORK_DIR)
        with tarfile.open(AISTUDIO_TAR_PATH, "r:gz") as tf:
            tf.extractall(AISTUDIO_WORK_DIR)
        if is_valid_cifar_dir(AISTUDIO_EXTRACTED_DIR):
            return AISTUDIO_EXTRACTED_DIR

    raise FileNotFoundError(
        "未找到可用的 CIFAR-10 数据目录。已检查: {0} 与 {1}".format(
            candidates, AISTUDIO_TAR_PATH
        )
    )


def _unpickle_batch(path):
    # type: (str) -> Tuple[np.ndarray, List[int]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Warning)
        with open(path, "rb") as f:
            batch = pickle.load(f, encoding="latin1")
    data = np.asarray(batch["data"], dtype=np.uint8)
    if "labels" in batch:
        labels = list(batch["labels"])
    else:
        labels = list(batch["fine_labels"])
    return data, labels


def stratified_split(labels):
    # type: (np.ndarray) -> Tuple[np.ndarray, np.ndarray]
    train_idx = []  # type: List[int]
    val_idx = []    # type: List[int]
    for class_id in range(NUM_CLASSES):
        cls_indices = np.where(labels == class_id)[0]
        rs = np.random.RandomState(SEED + class_id)
        perm = rs.permutation(cls_indices.shape[0])
        cls_indices = cls_indices[perm]
        train_idx.extend(cls_indices[:PER_CLASS_TRAIN].tolist())
        val_idx.extend(
            cls_indices[PER_CLASS_TRAIN:PER_CLASS_TRAIN + PER_CLASS_VAL].tolist()
        )
    return (
        np.asarray(train_idx, dtype=np.int64),
        np.asarray(val_idx, dtype=np.int64),
    )


def load_cifar10(data_dir=None):
    # type: (Optional[str]) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]
    resolved = resolve_data_dir(data_dir=data_dir)
    print("[数据] 使用 CIFAR-10 数据目录:", resolved)

    train_data = []
    train_labels = []
    for fname in CIFAR_BATCH_FILES:
        d, l = _unpickle_batch(os.path.join(resolved, fname))
        train_data.append(d)
        train_labels.extend(l)
    x_train_all = np.concatenate(train_data, axis=0)
    y_train_all = np.asarray(train_labels, dtype=np.int64)

    x_test_flat, y_test_list = _unpickle_batch(os.path.join(resolved, CIFAR_TEST_FILE))
    y_test = np.asarray(y_test_list, dtype=np.int64)

    train_idx, val_idx = stratified_split(y_train_all)

    def _to_images(flat):
        n = flat.shape[0]
        return flat.reshape(n, IMAGE_SHAPE[0], IMAGE_SHAPE[1], IMAGE_SHAPE[2])

    x_train = _to_images(x_train_all[train_idx])
    y_train = y_train_all[train_idx]
    x_val = _to_images(x_train_all[val_idx])
    y_val = y_train_all[val_idx]
    x_test = _to_images(x_test_flat)
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


class CIFAR10Dataset(paddle.io.Dataset):
    '''纯 NumPy 预处理与可开关数据增强的数据集封装。'''

    def __init__(self, images, labels, augment=False):
        # type: (np.ndarray, np.ndarray, bool) -> None
        super(CIFAR10Dataset, self).__init__()
        self.images = images
        self.labels = np.asarray(labels, dtype=np.int64)
        self.augment = bool(augment)
        self._mean = np.asarray(MEAN, dtype=np.float32).reshape(1, 1, 3)
        self._std = np.asarray(STD, dtype=np.float32).reshape(1, 1, 3)

    def __len__(self):
        return int(self.images.shape[0])

    def _augment(self, img):
        # type: (np.ndarray) -> np.ndarray
        padded = np.pad(img, ((4, 4), (4, 4), (0, 0)), mode="constant")
        top = np.random.randint(0, 9)
        left = np.random.randint(0, 9)
        img = padded[top:top + 32, left:left + 32, :]
        if np.random.rand() < 0.5:
            img = img[:, ::-1, :]
        return img

    def __getitem__(self, index):
        img = self.images[index]
        img = np.transpose(img, (1, 2, 0))
        if self.augment:
            img = self._augment(img)
        img = img.astype(np.float32) / 255.0
        img = (img - self._mean) / self._std
        img = np.transpose(img, (2, 0, 1))
        label = int(self.labels[index])
        return img.astype(np.float32), np.asarray([label], dtype=np.int64)


(x_train, y_train), (x_val, y_val), (x_test, y_test) = load_cifar10()
print("训练集形状:", x_train.shape, "验证集形状:", x_val.shape, "测试集形状:", x_test.shape)
print("每类样本数 (Train/Val/Test):",
      np.bincount(y_train).min(), "/",
      np.bincount(y_val).min(), "/",
      np.bincount(y_test).min())"""


CELL_5_MD = """## 3. 经典神经网络模型库定义与前向校验

内联方案 A 全部 6 种网络架构（均仅使用 Paddle 2.0+ 稳定算子）：
1. `MLP`（全连接基线）
2. `LeNet5`（3 通道 32×32 适配版）
3. `VGG11_BN`（纯 3×3 卷积 + BN + GAP）
4. `ResNet18ImageNetStem`（7×7 stride=2 + MaxPool 标准首层）
5. `ResNet18CIFAR`（3×3 stride=1 无池化首层，核心主力架构）
6. `DenseNetBC`（L=40, k=12, θ=0.5，轻量特征复用）"""


CELL_6_CODE = """# ==============================================================================
# 3. 经典模型库与统一构建工厂（与 src/models/ 保持层命名完全一致）
# ==============================================================================
class MLP(nn.Layer):
    def __init__(self, num_classes=10):
        super(MLP, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(3 * 32 * 32, 512)
        self.bn1 = nn.BatchNorm1D(512)
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1D(256)
        self.fc3 = nn.Linear(256, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.flatten(x)
        x = self.dropout(self.relu(self.bn1(self.fc1(x))))
        x = self.dropout(self.relu(self.bn2(self.fc2(x))))
        return self.fc3(x)


class LeNet5(nn.Layer):
    def __init__(self, num_classes=10):
        super(LeNet5, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2D(3, 6, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2D(kernel_size=2, stride=2),
            nn.Conv2D(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2D(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def _conv_bn_relu(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2D(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2D(out_channels),
        nn.ReLU(),
    )


class VGG11_BN(nn.Layer):
    def __init__(self, num_classes=10):
        super(VGG11_BN, self).__init__()
        self.features = nn.Sequential(
            _conv_bn_relu(3, 64),
            nn.MaxPool2D(kernel_size=2, stride=2),
            _conv_bn_relu(64, 128),
            nn.MaxPool2D(kernel_size=2, stride=2),
            _conv_bn_relu(128, 256),
            _conv_bn_relu(256, 256),
            nn.MaxPool2D(kernel_size=2, stride=2),
            _conv_bn_relu(256, 512),
            _conv_bn_relu(512, 512),
            nn.MaxPool2D(kernel_size=2, stride=2),
            _conv_bn_relu(512, 512),
            _conv_bn_relu(512, 512),
        )
        self.pool = nn.AdaptiveAvgPool2D(1)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = paddle.flatten(x, 1)
        return self.classifier(x)


class BasicBlock(nn.Layer):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2D(
            in_channels, out_channels, kernel_size=3, stride=stride,
            padding=1, bias_attr=False
        )
        self.bn1 = nn.BatchNorm2D(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2D(
            out_channels, out_channels, kernel_size=3, stride=1,
            padding=1, bias_attr=False
        )
        self.bn2 = nn.BatchNorm2D(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2D(
                    in_channels, out_channels, kernel_size=1, stride=stride,
                    bias_attr=False
                ),
                nn.BatchNorm2D(out_channels),
            )
        else:
            self.shortcut = None

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.shortcut is not None:
            residual = self.shortcut(x)
        return self.relu(out + residual)


class ResNet18(nn.Layer):
    def __init__(self, num_classes=10, stem_type="cifar"):
        super(ResNet18, self).__init__()
        if stem_type == "imagenet":
            self.conv1 = nn.Conv2D(
                3, 64, kernel_size=7, stride=2, padding=3, bias_attr=False
            )
            self.use_max_pool = True
        elif stem_type == "cifar":
            self.conv1 = nn.Conv2D(
                3, 64, kernel_size=3, stride=1, padding=1, bias_attr=False
            )
            self.use_max_pool = False
        else:
            raise ValueError("stem_type 必须是 'imagenet' 或 'cifar'")

        self.bn1 = nn.BatchNorm2D(64)
        self.relu = nn.ReLU()
        self.max_pool = nn.MaxPool2D(kernel_size=3, stride=2, padding=1)
        self.in_channels = 64
        self.layer1 = self._make_layer(64, blocks=2, stride=1)
        self.layer2 = self._make_layer(128, blocks=2, stride=2)
        self.layer3 = self._make_layer(256, blocks=2, stride=2)
        self.layer4 = self._make_layer(512, blocks=2, stride=2)
        self.avg_pool = nn.AdaptiveAvgPool2D(1)
        self.classifier = nn.Linear(512, num_classes)

    def _make_layer(self, out_channels, blocks, stride):
        layers = [BasicBlock(self.in_channels, out_channels, stride=stride)]
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        if self.use_max_pool:
            x = self.max_pool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avg_pool(x)
        x = paddle.flatten(x, 1)
        return self.classifier(x)


class ResNet18ImageNetStem(ResNet18):
    def __init__(self, num_classes=10):
        super(ResNet18ImageNetStem, self).__init__(
            num_classes=num_classes, stem_type="imagenet"
        )


class ResNet18CIFAR(ResNet18):
    def __init__(self, num_classes=10):
        super(ResNet18CIFAR, self).__init__(
            num_classes=num_classes, stem_type="cifar"
        )


class DenseLayer(nn.Layer):
    def __init__(self, in_channels, growth_rate, bottleneck_size=4):
        super(DenseLayer, self).__init__()
        inter_channels = bottleneck_size * growth_rate
        self.bn1 = nn.BatchNorm2D(in_channels)
        self.relu1 = nn.ReLU()
        self.conv1 = nn.Conv2D(
            in_channels, inter_channels, kernel_size=1, bias_attr=False
        )
        self.bn2 = nn.BatchNorm2D(inter_channels)
        self.relu2 = nn.ReLU()
        self.conv2 = nn.Conv2D(
            inter_channels, growth_rate, kernel_size=3, stride=1,
            padding=1, bias_attr=False
        )

    def forward(self, x):
        out = self.conv1(self.relu1(self.bn1(x)))
        return self.conv2(self.relu2(self.bn2(out)))


class DenseBlock(nn.Layer):
    def __init__(self, in_channels, num_layers, growth_rate):
        super(DenseBlock, self).__init__()
        self.layers = nn.LayerList()
        for layer_index in range(num_layers):
            layer_in_channels = in_channels + layer_index * growth_rate
            self.layers.append(DenseLayer(layer_in_channels, growth_rate))

    def forward(self, x):
        features = [x]
        for layer in self.layers:
            new_features = layer(paddle.concat(features, axis=1))
            features.append(new_features)
        return paddle.concat(features, axis=1)


class Transition(nn.Layer):
    def __init__(self, in_channels, out_channels):
        super(Transition, self).__init__()
        self.bn = nn.BatchNorm2D(in_channels)
        self.relu = nn.ReLU()
        self.conv = nn.Conv2D(
            in_channels, out_channels, kernel_size=1, bias_attr=False
        )
        self.pool = nn.AvgPool2D(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.conv(self.relu(self.bn(x)))
        return self.pool(x)


class DenseNetBC(nn.Layer):
    def __init__(
        self,
        num_classes=10,
        depth=40,
        growth_rate=12,
        compression=0.5,
        initial_channels=24,
    ):
        super(DenseNetBC, self).__init__()
        if (depth - 4) % 6 != 0:
            raise ValueError("DenseNet-BC 深度必须满足 depth = 6n + 4")

        layers_per_block = (depth - 4) // 6
        self.conv1 = nn.Conv2D(
            3, initial_channels, kernel_size=3, stride=1,
            padding=1, bias_attr=False
        )

        channels = initial_channels
        self.block1 = DenseBlock(channels, layers_per_block, growth_rate)
        channels += layers_per_block * growth_rate
        transition_channels = int(channels * compression)
        self.transition1 = Transition(channels, transition_channels)

        channels = transition_channels
        self.block2 = DenseBlock(channels, layers_per_block, growth_rate)
        channels += layers_per_block * growth_rate
        transition_channels = int(channels * compression)
        self.transition2 = Transition(channels, transition_channels)

        channels = transition_channels
        self.block3 = DenseBlock(channels, layers_per_block, growth_rate)
        channels += layers_per_block * growth_rate
        self.bn = nn.BatchNorm2D(channels)
        self.relu = nn.ReLU()
        self.avg_pool = nn.AdaptiveAvgPool2D(1)
        self.classifier = nn.Linear(channels, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.transition1(self.block1(x))
        x = self.transition2(self.block2(x))
        x = self.block3(x)
        x = self.relu(self.bn(x))
        x = self.avg_pool(x)
        x = paddle.flatten(x, 1)
        return self.classifier(x)


_MODEL_BUILDERS = {
    "mlp": MLP,
    "lenet5": LeNet5,
    "vgg11_bn": VGG11_BN,
    "resnet18_imagenet_stem": ResNet18ImageNetStem,
    "resnet18_cifar": ResNet18CIFAR,
    "densenet_cifar": DenseNetBC,
}


def build_model(name, **kwargs):
    if name not in _MODEL_BUILDERS:
        raise NotImplementedError("未知模型: {0}".format(name))
    return _MODEL_BUILDERS[name](**kwargs)


def count_parameters(model):
    total = 0
    trainable = 0
    for param in model.parameters():
        numel = int(np.prod(param.shape))
        total += numel
        if not param.stop_gradient:
            trainable += numel
    return total, trainable


print("=== 6 种模型前向形状与参数量核对 ===")
_dummy = paddle.randn([2, 3, 32, 32])
for _mname in ["mlp", "lenet5", "vgg11_bn", "resnet18_imagenet_stem", "resnet18_cifar", "densenet_cifar"]:
    _m = build_model(_mname)
    _m.eval()
    with paddle.no_grad():
        _out = _m(_dummy)
    _tot, _trn = count_parameters(_m)
    print("  {0:<24s} | out={1} | total={2:>10,} | trainable={3:>10,}".format(
        _mname, tuple(_out.shape), _tot, _trn
    ))"""


CELL_7_MD = """## 4. 训练与多维度评估引擎

封装跨版本标量提取 `to_scalar()`、优化器与余弦退火调度器、单轮训练/验证循环以及隔离测试集全量评估（整体准确率、Macro-F1、各类别 Precision/Recall/F1、10×10 混淆矩阵与高置信度错分样例）。"""


CELL_8_CODE = """# ==============================================================================
# 4. 训练与评估引擎（兼容 PaddlePaddle 2.2.2 与 3.3.1）
# ==============================================================================
def to_scalar(val):
    # type: (Any) -> float
    if hasattr(val, "numpy"):
        arr = np.asarray(val.numpy())
        return float(arr.item())
    return float(val)


def build_scheduler(opt_cfg, sched_cfg, total_epochs):
    # type: (Dict[str, Any], Optional[Dict[str, Any]], int) -> Any
    base_lr = float(opt_cfg["lr"])
    if not sched_cfg:
        return base_lr
    sched_type = str(sched_cfg.get("type", "")).lower()
    if sched_type == "cosine":
        return paddle.optimizer.lr.CosineAnnealingDecay(
            learning_rate=base_lr,
            T_max=max(int(total_epochs), 1),
        )
    return base_lr


def build_optimizer(opt_cfg, params, learning_rate):
    # type: (Dict[str, Any], List[Any], Any) -> Any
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

        bs = int(labels.shape[0])
        total_loss += to_scalar(loss) * bs
        preds = paddle.argmax(logits, axis=1)
        correct = paddle.sum(paddle.cast(preds == labels, "int64"))
        total_correct += int(round(to_scalar(correct)))
        total_samples += bs

    if total_samples == 0:
        return 0.0, 0.0
    return total_loss / float(total_samples), float(total_correct) / float(total_samples)


def evaluate_loader(model, loader, loss_fn, collect_details=False):
    # type: (nn.Layer, Any, nn.Layer, bool) -> Dict[str, Any]
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    all_true = []  # type: List[np.ndarray]
    all_pred = []  # type: List[np.ndarray]
    all_conf = []  # type: List[np.ndarray]

    with paddle.no_grad():
        for batch_x, batch_y in loader:
            labels = batch_y.reshape([-1])
            logits = model(batch_x)
            loss = loss_fn(logits, labels)

            bs = int(labels.shape[0])
            total_loss += to_scalar(loss) * bs
            preds = paddle.argmax(logits, axis=1)
            correct = paddle.sum(paddle.cast(preds == labels, "int64"))
            total_correct += int(round(to_scalar(correct)))
            total_samples += bs

            if collect_details:
                probs = nn.functional.softmax(logits, axis=1)
                probs_np = np.asarray(probs.numpy(), dtype=np.float64)
                preds_np = np.asarray(preds.numpy(), dtype=np.int64)
                labels_np = np.asarray(labels.numpy(), dtype=np.int64)
                all_true.append(labels_np)
                all_pred.append(preds_np)
                all_conf.append(np.max(probs_np, axis=1))

    avg_loss = (total_loss / float(total_samples)) if total_samples > 0 else 0.0
    avg_acc = (float(total_correct) / float(total_samples)) if total_samples > 0 else 0.0
    res = {"loss": float(avg_loss), "acc": float(avg_acc), "num_samples": int(total_samples)}  # type: Dict[str, Any]

    if collect_details:
        if all_true:
            y_true = np.concatenate(all_true, axis=0)
            y_pred = np.concatenate(all_pred, axis=0)
            confidences = np.concatenate(all_conf, axis=0)
        else:
            y_true = np.zeros((0,), dtype=np.int64)
            y_pred = np.zeros((0,), dtype=np.int64)
            confidences = np.zeros((0,), dtype=np.float64)
        res["y_true"] = y_true
        res["y_pred"] = y_pred
        res["confidences"] = confidences
    return res


def compute_classification_metrics(y_true, y_pred, confidences, class_names, top_k_errors=24):
    # type: (np.ndarray, np.ndarray, np.ndarray, List[str], int) -> Dict[str, Any]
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
        precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
        recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0.0 else 0.0
        per_class[cls_name] = {
            "class_id": int(cls_id),
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": int(np.sum(cm[cls_id, :])),
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    wrong_indices = np.where(y_true != y_pred)[0]
    misclassified = []  # type: List[Dict[str, Any]]
    if wrong_indices.shape[0] > 0 and top_k_errors > 0:
        order = np.argsort(-confidences[wrong_indices], kind="mergesort")
        for idx in wrong_indices[order[:top_k_errors]]:
            idx_int = int(idx)
            true_id = int(y_true[idx_int])
            pred_id = int(y_pred[idx_int])
            misclassified.append({
                "index": idx_int,
                "true_label": true_id,
                "true_class": class_names[true_id],
                "pred_label": pred_id,
                "pred_class": class_names[pred_id],
                "confidence": round(float(confidences[idx_int]), 6),
            })

    return {
        "test_acc": round(test_acc, 6),
        "macro_precision": round(float(np.mean(precisions)) if precisions else 0.0, 6),
        "macro_recall": round(float(np.mean(recalls)) if recalls else 0.0, 6),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 6),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "misclassified_samples": misclassified,
    }"""


CELL_9_MD = """## 5. 双模式执行：主力权重复评 / 轻量训练演示

可通过下方变量控制执行模式：
- `RUN_MODE = "auto"`：自动探测 `CHECKPOINT_CANDIDATES` 是否存在 `exp3b_resnet18_cifar` 权重文件；存在则执行 SHA-256 核验与完整 10,000 测试集复评；不存在则自动运行 `DEMO_EXP_NAME`（默认 `exp1_lenet5`，1 epoch）轻量训练演示闭环。
- 如需强制演示训练流程，可将 `RUN_MODE` 设为 `"demo_train"`。"""


CELL_10_CODE = """# ==============================================================================
# 5. 主流程执行：自动选择「权重复评」或「轻量训练演示」
# ==============================================================================
RUN_MODE = "auto"  # 可选: "auto" | "eval_checkpoint" | "demo_train"
EXPECTED_EXP3B_SHA256 = "2044a5b2bb44470d521d135fef980a8942953cdaf31372d2e4fb4dceda27e962"
CHECKPOINT_CANDIDATES = [
    "/home/aistudio/work/best_model.pdparams",
    "/home/aistudio/work/exp3b_resnet18_cifar/best_model.pdparams",
    os.path.join(os.getcwd(), "outputs", "exp3b_resnet18_cifar", "best_model.pdparams"),
    os.path.join(os.path.dirname(os.getcwd()), "outputs", "exp3b_resnet18_cifar", "best_model.pdparams"),
    os.path.join(os.getcwd(), "best_model.pdparams"),
]
DEMO_EXP_NAME = "exp1_lenet5"
DEMO_EPOCHS = 1


def find_checkpoint(candidates):
    # type: (List[str]) -> Optional[str]
    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand
    return None


def file_sha256(path):
    # type: (str) -> str
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


ckpt_path = find_checkpoint(CHECKPOINT_CANDIDATES)
if RUN_MODE == "auto":
    active_mode = "eval_checkpoint" if ckpt_path is not None else "demo_train"
else:
    active_mode = RUN_MODE

test_ds = CIFAR10Dataset(x_test, y_test, augment=False)
test_loader = paddle.io.DataLoader(
    test_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False, num_workers=0
)
loss_fn = nn.CrossEntropyLoss()

if active_mode == "eval_checkpoint":
    if ckpt_path is None:
        raise FileNotFoundError("RUN_MODE='eval_checkpoint' 但未找到权重文件: {0}".format(CHECKPOINT_CANDIDATES))
    actual_hash = file_sha256(ckpt_path)
    print("[权重复评] 加载权重:", ckpt_path)
    print("[权重复评] SHA-256:", actual_hash)
    if actual_hash == EXPECTED_EXP3B_SHA256:
        print("[权重复评] SHA-256 与 Dev-2 交接主力权重完全匹配！")
    else:
        print("[提示] SHA-256 与默认 exp3b 清单不同，继续进行结构校验并评估。")

    active_exp_name = "exp3b_resnet18_cifar"
    active_model_name = "resnet18_cifar"
    model = build_model(active_model_name)
    state = paddle.load(ckpt_path)
    expected_state = model.state_dict()
    if set(state.keys()) != set(expected_state.keys()):
        raise ValueError("权重 state_dict 键集合与 resnet18_cifar 不匹配！")
    for k, tensor in expected_state.items():
        if list(state[k].shape) != list(tensor.shape):
            raise ValueError("权重张量形状不匹配: {0}".format(k))
    model.set_state_dict(state)
else:
    print("[轻量演示] 未检测到预训练权重，启动端到端轻量训练演示:", DEMO_EXP_NAME, "| epochs =", DEMO_EPOCHS)
    active_exp_name = DEMO_EXP_NAME
    exp_cfg = EXPERIMENTS[active_exp_name]
    active_model_name = str(exp_cfg["model_name"])
    model = build_model(active_model_name)

    train_ds = CIFAR10Dataset(x_train, y_train, augment=bool(exp_cfg["augment"]))
    val_ds = CIFAR10Dataset(x_val, y_val, augment=False)
    train_loader = paddle.io.DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False, num_workers=0)
    val_loader = paddle.io.DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False, num_workers=0)

    opt_cfg = exp_cfg["optimizer"]
    scheduler = build_scheduler(opt_cfg, exp_cfg.get("scheduler"), DEMO_EPOCHS)
    optimizer = build_optimizer(opt_cfg, model.parameters(), scheduler)

    demo_ckpt = os.path.join(OUTPUT_ROOT, "{0}_demo_best.pdparams".format(active_exp_name))
    best_val_acc = -1.0
    for ep in range(1, DEMO_EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, loss_fn, optimizer)
        val_res = evaluate_loader(model, val_loader, loss_fn, collect_details=False)
        if hasattr(scheduler, "step"):
            scheduler.step()
        mark = ""
        if float(val_res["acc"]) > best_val_acc:
            best_val_acc = float(val_res["acc"])
            paddle.save(model.state_dict(), demo_ckpt)
            mark = " *"
        print("  Epoch {0:2d}/{1:2d} | train_loss={2:.4f} train_acc={3:.4f} | val_loss={4:.4f} val_acc={5:.4f} | {6:.1f}s{7}".format(
            ep, DEMO_EPOCHS, tr_loss, tr_acc, val_res["loss"], val_res["acc"], time.time() - t0, mark
        ))
    model.set_state_dict(paddle.load(demo_ckpt))

test_eval = evaluate_loader(model, test_loader, loss_fn, collect_details=True)
eval_metrics = compute_classification_metrics(
    y_true=test_eval["y_true"],
    y_pred=test_eval["y_pred"],
    confidences=test_eval["confidences"],
    class_names=CLASS_NAMES,
    top_k_errors=24,
)
eval_metrics["test_loss"] = round(float(test_eval["loss"]), 6)
eval_metrics["num_samples"] = int(test_eval["num_samples"])

print("\\n=== 测试集评估汇总 ({0} / {1}) ===".format(active_exp_name, active_model_name))
print("评估样本数:", eval_metrics["num_samples"])
print("Test Accuracy: {0:.4f} ({1:.2f}%)".format(eval_metrics["test_acc"], eval_metrics["test_acc"] * 100.0))
print("Test Loss:     {0:.6f}".format(eval_metrics["test_loss"]))
print("Macro-F1:      {0:.4f} ({1:.2f}%)".format(eval_metrics["macro_f1"], eval_metrics["macro_f1"] * 100.0))
print("\\n各类别指标明细:")
for cname in CLASS_NAMES:
    cstats = eval_metrics["per_class"][cname]
    print("  {0:<12s} | P={1:.2f}% | R={2:.2f}% | F1={3:.2f}%".format(
        cname, cstats["precision"] * 100.0, cstats["recall"] * 100.0, cstats["f1"] * 100.0
    ))"""


CELL_11_MD = """## 6. 诊断结果可视化（混淆矩阵与高置信度错分样例）

在当前环境中内联展示 10×10 混淆矩阵热力图及 Top-16 高置信度误判测试样本拼图，并将高清图表同步保存至持久化输出目录。"""


CELL_12_CODE = """# ==============================================================================
# 6. 内联可视化展示：混淆矩阵与高置信度错分样例
# ==============================================================================
cm = np.asarray(eval_metrics["confusion_matrix"], dtype=np.int64)
fig, ax = plt.subplots(figsize=(8.6, 7.4))
im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

ticks = np.arange(len(CLASS_NAMES))
ax.set_xticks(ticks)
ax.set_yticks(ticks)
ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="right")
ax.set_yticklabels(CLASS_NAMES)

thresh = float(cm.max()) / 2.0 if cm.size > 0 else 0.0
for r in range(cm.shape[0]):
    for c in range(cm.shape[1]):
        val = int(cm[r, c])
        ax.text(
            c, r, str(val),
            ha="center", va="center",
            color="white" if float(val) > thresh else "#1a202c",
            fontsize=8.8,
        )

acc_pct = eval_metrics["test_acc"] * 100.0
if USE_CHINESE:
    ax.set_title("{0} 测试集混淆矩阵 (Acc = {1:.2f}%)".format(active_exp_name, acc_pct), fontweight="bold")
    ax.set_xlabel("预测类别 (Predicted)")
    ax.set_ylabel("真实类别 (True)")
else:
    ax.set_title("{0} Confusion Matrix (Acc = {1:.2f}%)".format(active_exp_name, acc_pct), fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

fig.tight_layout()
cm_save_path = os.path.join(OUTPUT_ROOT, "{0}_aistudio_cm.png".format(active_exp_name))
fig.savefig(cm_save_path, dpi=200, bbox_inches="tight")
plt.show()
plt.close(fig)

errors = eval_metrics.get("misclassified_samples", [])[:16]
if errors:
    ncols = 4
    nrows = int(math.ceil(float(len(errors)) / float(ncols)))
    fig2, axes2 = plt.subplots(nrows, ncols, figsize=(ncols * 2.5, nrows * 2.6))
    axes_flat = np.asarray(axes2).reshape(-1)
    for i, ax_i in enumerate(axes_flat):
        if i >= len(errors):
            ax_i.axis("off")
            continue
        item = errors[i]
        sidx = int(item["index"])
        ax_i.imshow(np.transpose(x_test[sidx], (1, 2, 0)), interpolation="nearest")
        ax_i.set_xticks([])
        ax_i.set_yticks([])
        ax_i.set_title(
            "#{0} ({1:.1f}%)\\nT:{2} / P:{3}".format(
                sidx, item["confidence"] * 100.0, item["true_class"], item["pred_class"]
            ),
            fontsize=8.5,
            color="#9b2c2c",
        )
    if USE_CHINESE:
        fig2.suptitle("{0} 高置信度误判测试样本 Top-{1}".format(active_exp_name, len(errors)), fontweight="bold", y=0.99)
    else:
        fig2.suptitle("{0} Top-{1} Misclassified Samples".format(active_exp_name, len(errors)), fontweight="bold", y=0.99)
    fig2.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    err_save_path = os.path.join(OUTPUT_ROOT, "{0}_aistudio_errors.png".format(active_exp_name))
    fig2.savefig(err_save_path, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig2)
    print("[保存] 图表已写入:", cm_save_path, "与", err_save_path)"""


def build_notebook(output_path=DEFAULT_OUTPUT_NB):
    # type: (str) -> str
    cells = [
        make_markdown_cell(CELL_1_MD),
        make_code_cell(CELL_2_CODE),
        make_markdown_cell(CELL_3_MD),
        make_code_cell(CELL_4_CODE),
        make_markdown_cell(CELL_5_MD),
        make_code_cell(CELL_6_CODE),
        make_markdown_cell(CELL_7_MD),
        make_code_cell(CELL_8_CODE),
        make_markdown_cell(CELL_9_MD),
        make_code_cell(CELL_10_CODE),
        make_markdown_cell(CELL_11_MD),
        make_code_cell(CELL_12_CODE),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.7.4",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    parent_dir = os.path.dirname(output_path)
    if parent_dir and not os.path.isdir(parent_dir):
        os.makedirs(parent_dir)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, ensure_ascii=False, indent=2)
    return output_path


def validate_notebook_python37(nb_path):
    # type: (str) -> None
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    if int(nb.get("nbformat", 0)) != 4:
        raise ValueError("Notebook nbformat 必须为 4")

    cells = nb.get("cells", [])
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    if not code_cells:
        raise ValueError("Notebook 中没有代码单元格")

    combined_parts = []  # type: List[str]
    for idx, cell in enumerate(code_cells, 1):
        src = "".join(cell.get("source", []))
        if "from src" in src or "import src" in src:
            raise AssertionError("第 {0} 个代码单元格包含外部 src 导入，违背自包含要求".format(idx))
        try:
            ast.parse(src, filename="cell_{0}.py".format(idx), feature_version=(3, 7))
        except TypeError:
            ast.parse(src, filename="cell_{0}.py".format(idx), feature_version=7)
        combined_parts.append(src)

    combined_src = "\n\n".join(combined_parts)
    try:
        ast.parse(combined_src, filename=nb_path, feature_version=(3, 7))
    except TypeError:
        ast.parse(combined_src, filename=nb_path, feature_version=7)

    print("[PASS] Notebook 结构与 Python 3.7 AST 校验通过：共 {0} 个单元格（其中 {1} 个代码单元格），无外部 src 依赖。".format(
        len(cells), len(code_cells)
    ))


def main():
    # type: () -> int
    nb_path = build_notebook(DEFAULT_OUTPUT_NB)
    print("[生成] 已写入 AI Studio Notebook:", nb_path)
    validate_notebook_python37(nb_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
