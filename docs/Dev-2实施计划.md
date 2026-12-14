# Dev-2 实施计划

**适用分支**：`Dev-2`
**计划依据**：`openspec/changes/cifar10-classic-cnn-evolution/` 中的任务清单、模型规格与项目协作流程
**当前结论**：模型实现、六模型动态校验与 Dev-2 四组实验配置核对已完成。M1 结构、参数量和配置交接资料已整理在本文档，OpenSpec 的 Writer-1 任务 `2.4` 待报告组完成文案整合。正式实验仍需等待 Dev-3 训练入口就绪并完成全组冒烟联调。

## 一、当前代码状态

- `src/config.py` 已登记 Dev-2 的四组实验名称、模型标识、训练轮数和优化器配置。
- `src/dataset.py` 与 CIFAR-10 本地数据目录已存在。
- `src/models/baseline.py` 实现了 `MLP`、`LeNet-5` 和 `VGG-11 (BN)`。
- `src/models/advanced.py` 已实现 ResNet-18 双首层变体与 DenseNet-BC，`src/models/__init__.py` 的 `build_model()` 已注册全部六种模型，`count_parameters()` 保持统一可用。
- `scripts/verify_models.py` 覆盖基线模型，`scripts/verify_advanced_models.py` 面向六种模型检查输出、反向传播、参数统计和 Python 3.7 AST。
- 当前尚无 `src/engine.py` 和 `run_experiments.py`，因此正式实验入口尚未就绪。
- 本机已创建独立 Conda 环境 `ai-basement-dev2-py311`（Python 3.11.18、Paddle GPU 3.3.1），RTX 4060 可被识别为 `gpu:0`。仓库 `.venv` 仍是早前准备的 Python 3.13 环境，不用于本次 GPU 校验。
- `outputs/` 尚无实验指标或权重产物。OpenSpec 任务 `2.2`、`2.3` 已完成，正式实验 `4.2`、`4.3` 仍待训练引擎和实际训练。

### 已执行进度（2026-12-14）

- [x] 完成 ResNet-18 双首层变体、DenseNet-BC 与模型工厂注册。
- [x] 新增覆盖六种模型的校验脚本。
- [x] 对 `src/` 与校验脚本共 7 个文件完成 Python 3.7 AST 解析及当前解释器编译检查。
- [x] 在 Python 3.11.18、Paddle GPU 3.3.1、RTX 4060（`gpu:0`）上完成全部六种模型的输出形状、交叉熵反向传播和参数统计检查。
- [x] OpenSpec 任务 `2.3` 已完成。三种新增模型与三种基线模型均输出 `[2, 10]`，反向传播成功，Python 3.7 AST 检查通过。

本次动态校验记录如下。

| 模型 | 总参数量 | 可训练参数量 |
| --- | ---: | ---: |
| `mlp` | 1,710,346 | 1,708,810 |
| `lenet5` | 62,006 | 62,006 |
| `vgg11_bn` | 9,236,618 | 9,231,114 |
| `resnet18_imagenet_stem` | 11,191,242 | 11,181,642 |
| `resnet18_cifar` | 11,183,562 | 11,173,962 |
| `densenet_cifar` | 181,210 | 176,122 |

本机 Windows GPU 校验使用 Python 3.11.18、Paddle GPU 3.3.1 cu126 wheel、NumPy 2.4.1 和 RTX 4060。Windows 下运行时，需要把当前 Conda 环境 `site-packages/nvidia/*/bin` 加入 `PATH`，并在 Python 进程中执行 `paddle.set_device("gpu:0")`。六种模型的前向和反向均实际通过。运行日志提示 Paddle 编译时 cuDNN 9.9 与环境中的 cuDNN 9.5 不一致，CIFAR pickle 加载也出现 NumPy 2.4.1 弃用警告。尚未确认该 NumPy 版本是否属于飞桨官方验证组合，也未进行降级对照，因此不据此锁定 NumPy 版本或判断兼容性问题已解决。

## 二、施工顺序

### 阶段 A：准备开发与验证环境

- [x] 确认本机 NVIDIA GPU 可用，Paddle 成功初始化 `gpu:0`。
- [x] 准备 Python 3.11.18 与 Paddle GPU 3.3.1 独立 Conda 环境 `ai-basement-dev2-py311`。
- [x] 确认 `import paddle`、GPU 设备初始化和 CIFAR-10 数据加载可运行。数据加载得到 45,000 个训练样本、5,000 个验证样本和 10,000 个测试样本，单样本格式为 `(3, 32, 32)` 的 `float32` 图像及 `int64` 标签。
- [ ] 保持源码使用 Python 3.7 语法子集，并仅使用 PaddlePaddle 2.2.2 与 3.3.1 共同支持的模型算子。

**完成标准**：能在本地环境导入 Paddle、读取现有数据，并确认训练设备。若 GPU 环境暂不可用，可先完成源码和 AST 检查，前向、反向与正式训练等环境恢复后再验证。

### 阶段 B：实现 Dev-2 模型与工厂

先在独立模块中实现模型，建议使用 `src/models/advanced.py`，降低与基线模型文件的并行编辑冲突；随后只在 `src/models/__init__.py` 增加导入和工厂注册。

#### B1. ResNet-18 双首层变体

- [x] 实现共用的 BasicBlock 和 ResNet-18 主体，包含 `[2, 2, 2, 2]` 四个残差阶段。
- [x] 实现 `resnet18_imagenet_stem`：首层 `7×7` 卷积，`stride=2`，并保留 `3×3, stride=2` 初始最大池化。
- [x] 实现 `resnet18_cifar`：首层 `3×3` 卷积，`stride=1`，不使用初始最大池化。
- [x] 确保两变体除首层及初始池化外，共用相同的残差主体和分类头，便于按实验设计进行对照。

#### B2. DenseNet-BC

- [x] 实现 `densenet_cifar`，深度 `L=40`、增长率 `k=12`、初始通道数 24。
- [x] 构建三个 DenseBlock，每个包含六组 bottleneck 卷积 `1×1 → 3×3`。
- [x] 在两个 Transition 中应用 `θ=0.5` 通道压缩和 `2×2` 平均池化。
- [x] 使用全局平均池化和线性层输出 10 类 logits。

#### B3. 工厂注册与参数统计

- [x] 将 `resnet18_imagenet_stem`、`resnet18_cifar`、`densenet_cifar` 注册进 `build_model()`。
- [x] 验证 `count_parameters()` 对三种新模型返回正确的总参数量与可训练参数量。
- [x] 确认模型默认输出 10 类。Dev-3 训练入口尚未提供，接口联调待阶段 E 完成。

### 阶段 C：完成 M1 模型库联合校验

- [x] 对全部六种模型输入 `[2, 3, 32, 32]`，确认输出形状为 `[2, 10]`。
- [x] 对六种模型分别执行一次交叉熵损失计算和反向传播，确认无形状或梯度错误。
- [x] 打印并记录六种模型参数量，供 Writer-1 核对报告中的网络参数表。
- [x] 对新增及相关 `src/*.py` 执行 Python 3.7 AST 语法检查。
- [ ] 更新模型校验覆盖范围。可扩展 `scripts/verify_models.py`，若 Dev-1 正在修改该文件，则另建 Dev-2 专用校验脚本，避免覆盖对方改动。
- [x] 在实现和验证证据齐全后勾选 OpenSpec 任务 `2.2`、`2.3`。

**完成标准**：六种模型均通过形状检查；Dev-2 三种模型均通过反向传播；语法检查通过；最终结构和参数量可复核。

### 阶段 D：完成 M1 文码对齐交接

- [x] 整理 Writer-1 所需的 ResNet 两种首层结构、DenseNet-BC 结构和实际参数统计，见下方 M1 交接表。
- [x] 与 `src/config.py` 核对四组实验的模型标识、数据增强开关、优化器和 epoch 设定。
- [x] 逐项核对模型代码、实验配置与 `openspec/changes/cifar10-classic-cnn-evolution/design.md` 描述，未发现结构或超参数差异。

**交接物**：模型结构说明、各模型参数统计、验证结果和已确认的超参数表。

#### M1 交接资料（Dev-2）

模型参数量来自 Python 3.11.18、Paddle GPU 3.3.1 下的实测，验证输入为随机张量，批量大小为 2。该检查只验证结构、输出和反向传播，不是 CIFAR-10 训练结果。

| 模型配置 | 结构摘要 | 总参数量 | 可训练参数量 |
| --- | --- | ---: | ---: |
| `resnet18_imagenet_stem` | `7×7, stride=2` 首层卷积、`3×3, stride=2` 初始最大池化，后接 `[2,2,2,2]` BasicBlock | 11,191,242 | 11,181,642 |
| `resnet18_cifar` | `3×3, stride=1` 首层卷积，不使用初始最大池化，后接相同的 `[2,2,2,2]` BasicBlock | 11,183,562 | 11,173,962 |
| `densenet_cifar` | DenseNet-BC，`L=40, k=12`，初始通道 24，三个各含六层的 bottleneck DenseBlock，两个 `θ=0.5` Transition | 181,210 | 176,122 |

四组 Dev-2 实验配置均由 `src/config.py` 与设计表核对。所有组 batch size 为 128，调度器为 cosine。

| 实验 | 模型 | Epochs | 增强 | 优化器配置 |
| --- | --- | ---: | --- | --- |
| `exp3a_resnet18_imagenet_stem` | `resnet18_imagenet_stem` | 80 | 开 | SGD，lr=0.1，momentum=0.9，weight decay=5e-4 |
| `exp3b_resnet18_cifar` | `resnet18_cifar` | 100 | 开 | SGD，lr=0.1，momentum=0.9，weight decay=5e-4 |
| `exp3c_resnet18_no_aug` | `resnet18_cifar` | 100 | 关 | SGD，lr=0.1，momentum=0.9，weight decay=5e-4 |
| `exp4_densenet_cifar` | `densenet_cifar` | 100 | 开 | SGD，lr=0.1，momentum=0.9，weight decay=1e-4 |

对照关系为 `exp3a` 与 `exp3b` 比较 ResNet 首层适配，`exp3b` 与 `exp3c` 比较随机数据增强的影响，`exp4` 与 CIFAR 版 ResNet 比较 DenseNet-BC 结构。报告中的准确率和 Loss 仍须等待正式训练日志。

### 阶段 E：等待训练入口并参加全组冒烟联调

该阶段依赖 Dev-3 完成 `src/engine.py` 与 `run_experiments.py`。等待期间可完成模型实现和独立校验，不应手工伪造正式实验指标。

- [ ] 确认统一入口可按 `config.EXPERIMENTS` 构建 Dev-2 四组模型。
- [ ] 参加全组 `--smoke-test`，检查训练、验证、最佳权重保存、测试评估和 `metrics.json` 写入链路。
- [ ] 若出现接口问题，依据真实报错修复模型或与 Dev-3 协调入口契约。
- [ ] 冒烟通过后再开始长轮次训练。

### 阶段 F：运行 Dev-2 四组正式实验并完成 M2

使用本机 GPU 和统一实验入口运行，实验配置以 `src/config.py` 为准：

| 实验                             | 模型                       | 关键对照                     | 计划轮数 |
| -------------------------------- | -------------------------- | ---------------------------- | -------: |
| `exp3a_resnet18_imagenet_stem` | `resnet18_imagenet_stem` | ResNet 标准大图首层          |       80 |
| `exp3b_resnet18_cifar`         | `resnet18_cifar`         | CIFAR 首层主力模型，启用增强 |      100 |
| `exp3c_resnet18_no_aug`        | `resnet18_cifar`         | 与 exp3b 对照，仅关闭增强    |      100 |
| `exp4_densenet_cifar`          | `densenet_cifar`         | DenseNet-BC 进阶模型         |      100 |

- [ ] 训练时使用训练集更新参数、验证集选择最佳权重，避免用测试集调参。
- [ ] 确认每组的真实 `metrics.json`、最佳权重和测试评估结果写入 `outputs/<exp_name>/`。
- [ ] 检查日志中的实验配置、epoch 历史、验证集最佳指标及测试指标与实际运行一致。
- [ ] 汇合 Dev-1 的 `exp0` 至 `exp2` 产物，刷新并核验全局 `outputs/summary.csv`。
- [ ] 在全部七组真实实验产物完整后，确认 M2 数据冻结点，并勾选 OpenSpec 任务 `4.2`、`4.3`。

**实验对照解释**：`exp3a` 与 `exp3b` 比较首层适配；`exp3b` 与 `exp3c` 比较随机数据增强影响；`exp4` 与 ResNet 主力模型比较另一种深层结构。报告结论仅基于实际日志。

### 阶段 G：结果交接与最终验收配合

- [ ] 向 Dev-3 交付四组真实日志、参数统计及模型信息，支持其生成训练曲线、准确率与参数量图、混淆矩阵和误判图。
- [ ] 向 Writer-1/Writer-2 交付模型终版结构、超参数核对结果和真实实验指标。
- [ ] 参与最终代码与报告交叉审校，确认报告数值均能追溯到 `outputs/` 产物。
- [ ] 配合 Dev-3 在 AI Studio 验证自包含 Notebook 的模型定义、数据读取和评估流程。

## 三、实验记录与交付检查

每组实验完成后检查以下内容：

- [ ] `outputs/<exp_name>/metrics.json` 存在且内容来自真实运行。
- [ ] `outputs/<exp_name>/best_model.pdparams` 存在。
- [ ] 实验名称、模型标识、增强开关、优化器和训练轮数与配置一致。
- [ ] 测试指标只用于最终评估，没有用于训练过程调参或模型选择。
- [ ] `outputs/summary.csv` 汇总本组与 Dev-1 的全部七组实验。
- [ ] 交接给报告组的参数量和指标都可由源码或实际日志复核。

## 四、当前边界与执行提醒

- Dev-2 当前首要工作是阶段 B、C、D，即实现模型、完成校验并交付 M1。
- 阶段 E 需要 Dev-3 的训练引擎，阶段 F 需要引擎和可用本机 GPU 环境。
- AI Studio 是最终 Notebook 兼容验证和作业提交平台；依项目方案，Dev-2 的完整对比实验优先在本机 GPU 执行。
- 修改共享配置、模型工厂或 OpenSpec 清单时，保留其他成员已有改动，并在验证通过后再更新任务状态。
