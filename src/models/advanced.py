"""Dev-2 深层模型：ResNet-18 双首层变体与 CIFAR DenseNet-BC。"""

import paddle
import paddle.nn as nn


class BasicBlock(nn.Layer):
    """ResNet-18 基本残差块。"""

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
    """可配置首层的 ResNet-18，包含四个 [2, 2, 2, 2] 残差阶段。"""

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


class DenseLayer(nn.Layer):
    """DenseNet-BC bottleneck 层，输出增长率指定的新特征。"""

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
    """通过通道拼接复用此前所有特征的 DenseBlock。"""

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
    """DenseNet-BC 过渡层，压缩通道并将空间尺寸减半。"""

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
    """适配 CIFAR-10 的 DenseNet-BC，默认深度 40、增长率 12。"""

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


class ResNet18ImageNetStem(ResNet18):
    """使用 ImageNet 标准首层的 ResNet-18。"""

    def __init__(self, num_classes=10):
        super(ResNet18ImageNetStem, self).__init__(
            num_classes=num_classes, stem_type="imagenet"
        )


class ResNet18CIFAR(ResNet18):
    """使用 CIFAR 小图首层的 ResNet-18。"""

    def __init__(self, num_classes=10):
        super(ResNet18CIFAR, self).__init__(
            num_classes=num_classes, stem_type="cifar"
        )
