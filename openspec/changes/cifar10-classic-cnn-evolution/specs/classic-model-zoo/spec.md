## ADDED Requirements

### Requirement: 模块化解耦的模型工厂与参数统计
模型库 MUST 提供解耦的模块组织与统一的工厂接口，支持基线模型组（`Dev-1`）与深层改进模型组（`Dev-2`）并行开发，并提供精确的参数量统计供开发验证与报告组（`Writer-1`）核对。

#### Scenario: 按模型标识构建网络并校验输入输出形状
- **WHEN** 调用统一模型构建接口并传入受支持的模型名称（`mlp`、`lenet5`、`vgg11_bn`、`resnet18_imagenet_stem`、`resnet18_cifar`、`densenet_cifar`）以及批量输入张量 `[B, 3, 32, 32]` 时
- **THEN** 模型正常完成前向传播并输出形状为 `[B, 10]` 的分类 logits 张量

#### Scenario: 输出结构元数据与参数统计供文码对齐
- **WHEN** 模型实例化完成后请求参数统计信息时
- **THEN** 返回该模型的总参数量与可训练参数量（整数计数），确保 `Writer-1` 撰写「方法描述」时的网络参数表与代码实现严格一致

### Requirement: 针对 32x32 小图的经典结构适配与对照
模型库 MUST 同时支持 `ResNet-18` 的标准大图首层对照组与 `32×32` 小图适配主干结构，并为 `VGG-11` 与 `DenseNet-BC` 提供适配小尺寸特征图的池化与分类头设计。

#### Scenario: ResNet-18 双首层结构对照
- **WHEN** 分别构建 `resnet18_imagenet_stem` 与 `resnet18_cifar` 时
- **THEN** `resnet18_imagenet_stem` 保留 `7×7 (stride=2)` 首层卷积与 `3×3 (stride=2)` 最大池化；而 `resnet18_cifar` 将首层替换为 `3×3 (stride=1)` 卷积且省略初始最大池化，后续 4 个残差阶段保持一致以便公平对比

#### Scenario: VGG-11 与 DenseNet-BC 小图尺寸安全下采样
- **WHEN** 构建 `vgg11_bn` 与 `densenet_cifar` 并对 `32×32` 图像进行前向计算时
- **THEN** 卷积与过渡层的下采样步数保证特征图空间维度不坍缩为零，并在全局平均池化后接线性分类头，避免传统全连接层导致的过量参数膨胀

### Requirement: Python 3.7 与 PaddlePaddle 2.2.2 接口兼容
所有模型定义源码 MUST 严格遵守 `Python 3.7` 语法边界及 `PaddlePaddle 2.2.2` 与 `3.3.1` 共同支持的算子接口。

#### Scenario: 语法与 API 兼容性检查
- **WHEN** 对模型源码运行 `Python 3.7` AST 语法解析器检查，或在成员本地 `PaddlePaddle 3.x` 与 AI Studio `PaddlePaddle 2.2.2` 环境中导入并执行前向/反向传播时
- **THEN** 代码不包含海象运算符、内置泛型注解（如 `list[int]`）或联合类型 `|` 等 3.8+ 语法，也不调用 PaddlePaddle 2.3+ 才引入或已废弃的接口
