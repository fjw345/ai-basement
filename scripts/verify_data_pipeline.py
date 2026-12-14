"""Dev-1 数据管道校验脚本（对应 tasks.md 1.4）。

校验项：
  1. 训练 45,000（每类 4,500）/ 验证 5,000（每类 500）/ 测试 10,000（每类 1,000）；
  2. 单样本输出形状 (3, 32, 32)、dtype float32、归一化数值范围正常；
  3. 开启增强后样本与关闭增强的原始样本存在差异（裁剪/翻转生效）；
  4. 连续两次 load_cifar10 切分结果完全一致（跨机确定性）。

用法：python scripts/verify_data_pipeline.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config
from src.dataset import CIFAR10Dataset, load_cifar10

_results = []  # type: list


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    _results.append((status, name, detail))
    print("[{0}] {1}{2}".format(status, name, ("  -> " + detail) if detail else ""))


def main():
    print("加载 CIFAR-10 并做确定性分层切分 ...")
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = load_cifar10()

    # 1. 数量校验
    check("训练集总数 = 45,000", x_tr.shape[0] == config.NUM_TRAIN,
          "实际 {0}".format(x_tr.shape[0]))
    check("验证集总数 = 5,000", x_va.shape[0] == config.NUM_VAL,
          "实际 {0}".format(x_va.shape[0]))
    check("测试集总数 = 10,000", x_te.shape[0] == config.NUM_TEST,
          "实际 {0}".format(x_te.shape[0]))

    # 每类均衡
    tr_counts = np.bincount(y_tr, minlength=config.NUM_CLASSES)
    va_counts = np.bincount(y_va, minlength=config.NUM_CLASSES)
    te_counts = np.bincount(y_te, minlength=config.NUM_CLASSES)
    check("训练集每类 4,500",
          bool(np.all(tr_counts == config.PER_CLASS_TRAIN)),
          "各类计数 {0}".format(tr_counts.tolist()))
    check("验证集每类 500",
          bool(np.all(va_counts == config.PER_CLASS_VAL)),
          "各类计数 {0}".format(va_counts.tolist()))
    check("测试集每类 1,000",
          bool(np.all(te_counts == config.PER_CLASS_TEST)),
          "各类计数 {0}".format(te_counts.tolist()))

    # 2. 单样本形状 / dtype / 数值范围（关闭增强）
    ds_plain = CIFAR10Dataset(x_tr, y_tr, augment=False)
    img, label = ds_plain[0]
    check("单样本形状 = (3, 32, 32)", tuple(img.shape) == (3, 32, 32),
          "实际 {0}".format(tuple(img.shape)))
    check("单样本 dtype = float32", img.dtype == np.float32,
          "实际 {0}".format(img.dtype))
    check("归一化数值合理（|x| < 6 且无 NaN/Inf）",
          bool(np.all(np.isfinite(img)) and np.max(np.abs(img)) < 6.0),
          "min={0:.3f} max={1:.3f}".format(float(img.min()), float(img.max())))
    check("标签形状 = (1,)", tuple(label.shape) == (1,),
          "实际 {0}".format(tuple(label.shape)))

    # 3. 增强生效：对比前 10 个样本，至少一个与原始不同
    np.random.seed(config.SEED)
    ds_aug = CIFAR10Dataset(x_tr, y_tr, augment=True)
    diff_count = 0
    for i in range(10):
        a, _ = ds_plain[i]
        b, _ = ds_aug[i]
        if not np.array_equal(a, b):
            diff_count += 1
    check("数据增强生效（10 样本中至少 1 个与原始不同）", diff_count > 0,
          "差异样本数 {0}/10".format(diff_count))

    # 4. 切分确定性：再次加载应完全一致
    print("再次加载以验证切分确定性 ...")
    (x_tr2, y_tr2), (x_va2, y_va2), _ = load_cifar10()
    check("训练切分确定性", bool(np.array_equal(y_tr, y_tr2)),
          "两次标签序列一致")
    check("验证切分确定性", bool(np.array_equal(y_va, y_va2)),
          "两次标签序列一致")
    check("训练样本内容确定性", bool(np.array_equal(x_tr, x_tr2)))

    # 汇总
    n_fail = sum(1 for r in _results if r[0] == "FAIL")
    print("\n==== 汇总: {0} 项通过, {1} 项失败 ====".format(
        len(_results) - n_fail, n_fail))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
