"""Dev-1 基线模型组：MLP / LeNet-5(3 通道适配) / VGG-11(BN)。

统一约定：接收 [B, 3, 32, 32] 输入，输出 [B, 10] logits。
仅使用 PaddlePaddle 2.0 起稳定的核心算子（Conv2D / BatchNorm / ReLU / MaxPool2D /
AdaptiveAvgPool2D / Linear / Dropout / Flatten），兼容 2.2.2 与 3.x。
"""

import paddle
import paddle.nn as nn


class MLP(nn.Layer):
    """全连接基线：展平像素破坏空间结构，用于验证参数效率低下。"""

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
    """3 通道 32x32 适配版 LeNet-5（早期浅层 CNN 基线）。

    不加 BN / Dropout，保持“早期浅层基线”定位；参数量应与原始 LeNet-5 同量级。
    """

    def __init__(self, num_classes=10):
        super(LeNet5, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2D(3, 6, kernel_size=5),    # 3x32x32 -> 6x28x28
            nn.ReLU(),
            nn.MaxPool2D(kernel_size=2, stride=2),  # -> 6x14x14
            nn.Conv2D(6, 16, kernel_size=5),   # -> 16x10x10
            nn.ReLU(),
            nn.MaxPool2D(kernel_size=2, stride=2),  # -> 16x5x5
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                      # -> 400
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
    """3x3 卷积 + BN + ReLU 组合（VGG 基础单元）。"""
    return nn.Sequential(
        nn.Conv2D(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2D(out_channels),
        nn.ReLU(),
    )


class VGG11_BN(nn.Layer):
    """VGG-11 (BN)：5 组纯 3x3 卷积块，适配 32x32 小图。

    为保留可用的空间特征图，仅在 block1~block4 后各做一次 2x2 池化（共 4 次），
    block5 不池化，末特征图为 512x2x2；再经 AdaptiveAvgPool2D(1) 全局平均池化后
    接 Linear(512 -> num_classes)，以全局平均池化替代重型全连接层。
    """

    def __init__(self, num_classes=10):
        super(VGG11_BN, self).__init__()
        self.features = nn.Sequential(
            _conv_bn_relu(3, 64),               # block1: 64, 32x32
            nn.MaxPool2D(kernel_size=2, stride=2),   # -> 16x16
            _conv_bn_relu(64, 128),             # block2: 128
            nn.MaxPool2D(kernel_size=2, stride=2),   # -> 8x8
            _conv_bn_relu(128, 256),            # block3: 256, 256
            _conv_bn_relu(256, 256),
            nn.MaxPool2D(kernel_size=2, stride=2),   # -> 4x4
            _conv_bn_relu(256, 512),            # block4: 512, 512
            _conv_bn_relu(512, 512),
            nn.MaxPool2D(kernel_size=2, stride=2),   # -> 2x2
            _conv_bn_relu(512, 512),            # block5: 512, 512（不池化）
            _conv_bn_relu(512, 512),
        )
        self.pool = nn.AdaptiveAvgPool2D(1)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.features(x)       # [B, 512, 2, 2]
        x = self.pool(x)           # [B, 512, 1, 1]
        x = paddle.flatten(x, 1)   # [B, 512]
        return self.classifier(x)
