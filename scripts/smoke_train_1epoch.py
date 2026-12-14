"""Dev-1 本地冒烟训练脚本（非正式训练引擎）。

目的：在 CPU 上以极小步数打通「数据 -> 模型 -> loss -> 反向 -> optimizer.step」
全链路，快速确认代码可跑通、loss 呈下降趋势。

⚠️ 本脚本 NOT 正式训练入口：
  - 不产出 metrics.json / summary.csv（该契约归 Dev-3 的 engine）；
  - 正式 40/40/80 epoch 训练在 Dev-3 交付 run_experiments.py 后由
    config.EXPERIMENTS 驱动执行（见 tasks.md 4.1）。

用法：python scripts/smoke_train_1epoch.py [--max-steps 80]
"""

import argparse
import os
import random
import sys

import numpy as np
import paddle
import paddle.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config
from src.dataset import CIFAR10Dataset, load_cifar10
from src.models import build_model, count_parameters


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    paddle.seed(seed)


def build_optimizer(opt_cfg, params):
    """按配置构造优化器，兼容 Paddle 2.2.2 与 3.x 的 SGD momentum 传参差异。

    Paddle 2.x: SGD(..., momentum=0.9) 直接传参；
    Paddle 3.x: SGD 构造不再接受 momentum 关键字，需通过参数组 dict 传入。
    ⚠️ Dev-3 的 src/engine.py 应采用同样的兼容处理。
    """
    if opt_cfg["type"] == "adam":
        return paddle.optimizer.Adam(
            learning_rate=opt_cfg["lr"],
            weight_decay=opt_cfg.get("weight_decay", 0.0),
            parameters=params,
        )
    momentum = opt_cfg.get("momentum", 0.9)
    weight_decay = opt_cfg.get("weight_decay", 0.0)
    try:
        return paddle.optimizer.SGD(
            learning_rate=opt_cfg["lr"],
            momentum=momentum,
            weight_decay=weight_decay,
            parameters=params,
        )
    except TypeError:
        return paddle.optimizer.SGD(
            learning_rate=opt_cfg["lr"],
            weight_decay=weight_decay,
            parameters=[{"params": params, "momentum": momentum}],
        )


def run_one(model_name, train_ds, cfg, max_steps):
    print("\n---- 冒烟训练: {0} ----".format(model_name))
    model = build_model(model_name)
    total, trainable = count_parameters(model)
    print("参数量: total={0:,} trainable={1:,}".format(total, trainable))

    optimizer = build_optimizer(cfg["optimizer"], model.parameters())

    loss_fn = nn.CrossEntropyLoss()
    loader = paddle.io.DataLoader(
        train_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True
    )

    model.train()
    losses = []  # type: list
    accs = []    # type: list
    steps = 0
    for batch_x, batch_y in loader:
        logits = model(batch_x)
        loss = loss_fn(logits, batch_y.reshape([-1]))
        loss.backward()
        optimizer.step()
        optimizer.clear_grad()

        loss_val = float(loss.numpy())
        pred = paddle.argmax(logits, axis=1)
        acc_val = float(paddle.mean(
            paddle.cast(pred == batch_y.reshape([-1]), "float32")).numpy())
        losses.append(loss_val)
        accs.append(acc_val)

        steps += 1
        if steps % 10 == 0:
            print("  step {0:3d} | loss={1:.4f} | acc={2:.3f}".format(
                steps, loss_val, acc_val))
        if max_steps and steps >= max_steps:
            break

    first = float(np.mean(losses[:10]))
    last = float(np.mean(losses[-10:]))
    print("  首 10 步平均 loss={0:.4f} -> 末 10 步平均 loss={1:.4f}, "
          "平均 acc={2:.3f}".format(first, last, float(np.mean(accs))))
    if last < first:
        print("  [PASS] loss 呈下降趋势")
        return True
    print("  [WARN] loss 未明显下降（步数过少或学习率设置所致，仅供冒烟参考）")
    return False


def main():
    parser = argparse.ArgumentParser(description="Dev-1 冒烟训练（CPU 小步数）")
    parser.add_argument("--max-steps", type=int, default=80,
                        help="每个模型最大训练步数（0 表示跑满一个 epoch）")
    args = parser.parse_args()

    set_seed(config.SEED)
    device = "gpu:0" if paddle.is_compiled_with_cuda() else "cpu"
    paddle.set_device(device)
    print("设备: {0} | Paddle {1}".format(device, paddle.__version__))

    (x_tr, y_tr), _, _ = load_cifar10()
    train_ds = CIFAR10Dataset(
        x_tr, y_tr, augment=config.EXPERIMENTS["exp0_mlp"]["augment"]
    )

    all_pass = True
    for exp_name in ["exp0_mlp", "exp1_lenet5", "exp2_vgg11_bn"]:
        cfg = config.EXPERIMENTS[exp_name]
        ok = run_one(cfg["model_name"], train_ds, cfg, args.max_steps)
        all_pass = all_pass and ok

    print("\n==== 冒烟训练结束: {0} ====".format(
        "全部通过" if all_pass else "存在告警，见上"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
