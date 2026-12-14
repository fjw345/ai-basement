"""模型工厂与参数统计（Dev-1 起头，Dev-2 负责扩展深层模型）。

⚠️ 协作约定：
  - 本文件由 Dev-1 先完成基线模型种子（mlp / lenet5 / vgg11_bn）；
  - Dev-2 在此追加 resnet18_imagenet_stem / resnet18_cifar / densenet_cifar 的构建分支；
  - Dev-3 的训练引擎只通过 build_model() 统一入口调用，不直接依赖具体模型类。
"""

import numpy as np

from src.models.baseline import MLP, LeNet5, VGG11_BN

# 已支持的模型标识（Dev-2 扩展后在此登记深层模型）
_BASELINE_BUILDERS = {
    "mlp": MLP,
    "lenet5": LeNet5,
    "vgg11_bn": VGG11_BN,
}


def build_model(name, **kwargs):
    """按模型标识构建网络实例，统一接收 [B, 3, 32, 32]、输出 [B, 10]。"""
    if name in _BASELINE_BUILDERS:
        return _BASELINE_BUILDERS[name](**kwargs)
    raise NotImplementedError(
        "模型 '{0}' 尚未实现。基线模型（Dev-1）已支持: {1}；"
        "深层模型（Dev-2）: resnet18_imagenet_stem / resnet18_cifar / densenet_cifar "
        "待 Dev-2 扩展。".format(name, sorted(_BASELINE_BUILDERS.keys()))
    )


def count_parameters(model):
    """返回 (总参数量, 可训练参数量) 的整数计数，供 Writer-1 文码对齐核对。"""
    total = 0
    trainable = 0
    for param in model.parameters():
        numel = int(np.prod(param.shape))
        total += numel
        if not param.stop_gradient:
            trainable += numel
    return total, trainable
