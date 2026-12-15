"""CIFAR-10 数据管道（Dev-1 主责）。

职责：
  - 跨平台路径探测与 AI Studio tar 包按需解压；
  - 官方训练集确定性分层切分为 45,000 训练 / 5,000 验证，test_batch 严格隔离；
  - 纯 numpy 的可开关训练期数据增强（四周补零 RandomCrop(32,4) + 概率 0.5 水平翻转），
    绕过 paddle.vision.transforms 在 2.x / 3.x 间的行为差异。

兼容约束：仅使用 Python 3.7 语法与 PaddlePaddle 2.2.2 / 3.x 通用接口。
"""

import os
import pickle
import tarfile

import numpy as np
import paddle

from src import config


def _unpickle_batch(path):
    # type: (str) -> tuple
    """反序列化单个 CIFAR-10 python 批次文件。

    返回 (data, labels)：data 为 uint8 的 (N, 3072)，labels 为 Python list[int]。
    CIFAR-10 python 版本使用 latin1 编码。
    """
    with open(path, "rb") as f:
        batch = pickle.load(f, encoding="latin1")
    data = np.asarray(batch["data"], dtype=np.uint8)
    if "labels" in batch:
        labels = list(batch["labels"])
    else:  # 极旧版本使用 "fine_labels"
        labels = list(batch["fine_labels"])
    return data, labels


def resolve_data_dir(data_dir=None):
    # type: (str) -> str
    """返回可用的已解压 CIFAR-10 目录；命中 AI Studio tar 包时先按需解压再复用。"""
    resolved = config.resolve_data_dir(data_dir)
    if resolved:
        return resolved

    # config 返回空串表示仅命中 AI Studio 压缩包，需解压至 /home/aistudio/work
    tar_path = config.AISTUDIO_TAR_PATH
    if os.path.isfile(tar_path):
        if not os.path.isdir(config.AISTUDIO_WORK_DIR):
            os.makedirs(config.AISTUDIO_WORK_DIR)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(config.AISTUDIO_WORK_DIR)
        resolved = config.resolve_data_dir()
        if resolved:
            return resolved

    # 走到这里说明压缩包解压后仍未命中有效数据目录，显式抛出异常避免返回空串
    raise FileNotFoundError(
        "已尝试从 {0} 解压至 {1}，但仍未找到完整的 CIFAR-10 数据目录（期望目录：{2}）。"
        .format(tar_path, config.AISTUDIO_WORK_DIR, config.AISTUDIO_EXTRACTED_DIR)
    )


def stratified_split(labels):
    # type: (np.ndarray) -> tuple
    """按类别确定性分层切分，返回 (train_idx, val_idx)。

    每类使用独立的 RandomState(SEED + class_id)，使切分结果与类别遍历顺序无关、
    跨开发机完全一致（10 类每类 4,500 训练 / 500 验证）。
    """
    train_idx = []  # type: list
    val_idx = []    # type: list
    for class_id in range(config.NUM_CLASSES):
        cls_indices = np.where(labels == class_id)[0]
        rs = np.random.RandomState(config.SEED + class_id)
        perm = rs.permutation(cls_indices.shape[0])
        cls_indices = cls_indices[perm]
        train_idx.extend(cls_indices[:config.PER_CLASS_TRAIN].tolist())
        val_idx.extend(
            cls_indices[
                config.PER_CLASS_TRAIN:config.PER_CLASS_TRAIN + config.PER_CLASS_VAL
            ].tolist()
        )
    return (
        np.asarray(train_idx, dtype=np.int64),
        np.asarray(val_idx, dtype=np.int64),
    )


def load_cifar10(data_dir=None):
    # type: (str) -> tuple
    """加载并切分 CIFAR-10。

    返回 ((x_train, y_train), (x_val, y_val), (x_test, y_test))：
      x_* 为 uint8 的 (N, 3, 32, 32)，y_* 为 int64 的 (N,)。
    测试集仅在最终评估时使用，训练/验证流程不得触及其样本。
    """
    resolved = resolve_data_dir(data_dir)

    train_data = []
    train_labels = []
    for fname in config.CIFAR_BATCH_FILES:
        d, l = _unpickle_batch(os.path.join(resolved, fname))
        train_data.append(d)
        train_labels.extend(l)
    x_train_all = np.concatenate(train_data, axis=0)
    y_train_all = np.asarray(train_labels, dtype=np.int64)

    x_test_flat, y_test = _unpickle_batch(
        os.path.join(resolved, config.CIFAR_TEST_FILE)
    )
    y_test = np.asarray(y_test, dtype=np.int64)

    train_idx, val_idx = stratified_split(y_train_all)

    def _to_images(flat):
        n = flat.shape[0]
        return flat.reshape(n, config.IMAGE_SHAPE[0], config.IMAGE_SHAPE[1],
                            config.IMAGE_SHAPE[2])

    x_train = _to_images(x_train_all[train_idx])
    y_train = y_train_all[train_idx]
    x_val = _to_images(x_train_all[val_idx])
    y_val = y_train_all[val_idx]
    x_test = _to_images(x_test_flat)

    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


class CIFAR10Dataset(paddle.io.Dataset):
    """CIFAR-10 数据集：纯 numpy 预处理与可开关增强。

    输入样本为 uint8 的 (N, 3, 32, 32)；__getitem__ 输出 float32 的 (3, 32, 32)，
    已完成 [0,1] 缩放与按通道归一化。
    """

    def __init__(self, images, labels, augment=False):
        # type: (np.ndarray, np.ndarray, bool) -> None
        super(CIFAR10Dataset, self).__init__()
        self.images = images
        self.labels = np.asarray(labels, dtype=np.int64)
        self.augment = augment

    def __len__(self):
        return int(self.images.shape[0])

    def _augment(self, img):
        # type: (np.ndarray) -> np.ndarray
        """对 HWC uint8 图像做四周补零裁剪与随机水平翻转（仅训练期）。"""
        padded = np.pad(img, ((4, 4), (4, 4), (0, 0)), mode="constant")
        top = np.random.randint(0, 9)   # 0..8
        left = np.random.randint(0, 9)  # 0..8
        img = padded[top:top + 32, left:left + 32, :]
        if np.random.rand() < 0.5:
            img = img[:, ::-1, :]
        return img

    def __getitem__(self, index):
        img = self.images[index]                        # (3, 32, 32) uint8
        img = np.transpose(img, (1, 2, 0))              # -> HWC
        if self.augment:
            img = self._augment(img)
        img = img.astype(np.float32) / 255.0            # [0, 1]
        mean = np.asarray(config.MEAN, dtype=np.float32).reshape(1, 1, 3)
        std = np.asarray(config.STD, dtype=np.float32).reshape(1, 1, 3)
        img = (img - mean) / std
        img = np.transpose(img, (2, 0, 1))              # -> CHW
        label = int(self.labels[index])
        return img.astype(np.float32), np.asarray([label], dtype=np.int64)
