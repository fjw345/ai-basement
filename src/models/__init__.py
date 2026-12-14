"""模型工厂与参数统计，支持基线模型和 Dev-2 深层模型。"""

import numpy as np

from src.models.advanced import DenseNetBC, ResNet18CIFAR, ResNet18ImageNetStem
from src.models.baseline import MLP, LeNet5, VGG11_BN


_MODEL_BUILDERS = {
    "mlp": MLP,
    "lenet5": LeNet5,
    "vgg11_bn": VGG11_BN,
    "resnet18_imagenet_stem": ResNet18ImageNetStem,
    "resnet18_cifar": ResNet18CIFAR,
    "densenet_cifar": DenseNetBC,
}


def build_model(name, **kwargs):
    """按名称构建模型，模型输入为 [B, 3, 32, 32]，输出为 [B, 10]。"""
    if name not in _MODEL_BUILDERS:
        raise NotImplementedError(
            "未知模型 '{0}'。可用模型为：{1}".format(
                name, sorted(_MODEL_BUILDERS.keys())
            )
        )
    return _MODEL_BUILDERS[name](**kwargs)


def count_parameters(model):
    """返回模型总参数量与可训练参数量。"""
    total = 0
    trainable = 0
    for param in model.parameters():
        numel = int(np.prod(param.shape))
        total += numel
        if not param.stop_gradient:
            trainable += numel
    return total, trainable
