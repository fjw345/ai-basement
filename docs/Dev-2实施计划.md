# Dev-2 实施计划

**适用分支**：`Dev-2`
**计划依据**：`作业说明.md`、`AGENTS.md`、OpenSpec 设计与规格、远端分支和实际交付物
**更新时间**：2026-12-15

Dev-2 已完成模型实现、联合校验和四组正式训练，OpenSpec `2.2`、`2.3`、`4.2`、`4.3` 均有本地证据。七组正式结果可供团队交接。课程交付还需要报告图表、文码对齐和 AI Studio Notebook 实跑。仓库记录的截止时间为 **2026-12-31 08:00**。

## 复查结论与剩余计划

2026-12-15 已将正式结果提交 `211cece` 同步至远端 `Dev-2`。已通过 OpenSpec 严格校验、七组正式日志核对、合并版本的七组 GPU 冒烟，以及 `exp3b` 权重在本机 CPU 和 GPU 上的全量测试。已检查的分支尚未包含正式图表、AI Studio Notebook 或实验报告素材。复核结果、报告引用口径与权重用法见 [Dev-2 交接记录](Dev-2交接记录.md)。

| 顺序 | 事项与责任                                                                                                           | 完成与验收条件                                                                                                                                                                                                                                                                       |
| ---- | -------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1    | **同步正式成果和权重，Dev-2 负责。** 正式日志、汇总和技术交接资料已准备好，正式数据已同步到 `origin/Dev-2`。 | Dev-3 和报告组待确认取得同版资料。若 Notebook 加载权重，通过团队文件渠道发送已校验的 `outputs/dev2-handoff-211cece.zip`，接收者核对下方 SHA-256。                                                                                                                                  |
| 2    | **确认联调和方法描述，Dev-3 主责 `3.4`，Writer-1 主责 `2.4`，Dev-2 提供证据。**                            | Dev-3 确认团队分支的七组冒烟证据，训练、验证、保存、全量测试与汇总可追溯到提交及运行环境。Dev-2 与 Writer-1 核对两个 ResNet 首层、DenseNet-BC 配置、参数统计口径、交叉熵、带动量 SGD 和增强开关。                                                                                    |
| 3    | **验收图表与报告数字，Dev-3 主责 `5.1`、`5.2`，Writer-2 主责 `5.3`，Dev-2 核对本组结果。**               | 收敛曲线来自正式 `training.history`，准确率与参数量对比来自同版汇总，`exp3b` 混淆矩阵覆盖 10,000 张图，错分样例索引对应未打乱的官方测试集。Dev-3 交付正式图表后，由团队把图表与指标一起交给 Writer-2，完成 M2 交接。                                                             |
| 4    | **验收平台模型和报告，Dev-3 主责 `6.1`，全员参与 `6.3`。**                                                 | 在 AI Studio 实际使用 Python 3.7 与 PaddlePaddle 2.2.2 按序运行自包含 Notebook，记录数据解压、模型实例化、前向与训练演示或权重评估的输出。若加载 `exp3b`，核对权重校验值、模型标识和 10,000 张测试图的评估结果。Dev-2 核对报告中的实验结论和个人贡献，团队核对提交状态及投递要求。 |

### 旧计划遗漏的交接检查

- **图表可提交性。** `git check-ignore -v -- outputs/figures/exp3b_confusion_matrix.png` 命中工作区 `.gitignore` 中的 `*.png`。若团队通过 Git 分发图表，须确认 `outputs/figures/` 下约定的 PNG 出现在提交中。权重继续通过团队指定的文件渠道交接。
- **报告结论的范围。** 已逐字段确认 `exp3b` 与 `exp3c` 的日志配置只在 `augment` 上有差异，测试准确率差来自种子 `42` 的单次对照。首层对照还涉及 80/100 轮及余弦周期，DenseNet 与主力 ResNet 的权重衰减不同。报告分别说明这些差异。若团队确需补单因素首层对照，先用 OpenSpec 固定新的等轮数与调度预设，使用训练集和验证集做实验决策。
- **联调和复现证据。** 七组冒烟已在正式提交 `211cece` 上复跑，命令与结果见交接记录。原始日志留存在本机 `outputs/.dev2-training/smoke-211cece/`。Git 中的正式 `metrics.json` 及 `summary.csv` 是报告的数据来源。

### 权重交接记录

2026-12-15 在 Windows、PaddlePaddle 3.3.1 的 CPU 模式下，四份权重均与对应模型的状态字典键和张量形状匹配，加载后对 `[2, 3, 32, 32]` 输入产生有限的 `[2, 10]` 输出。AI Studio 的 PaddlePaddle 2.2.2 实跑仍待 `6.1` 验收。接收者可用 PowerShell `Get-FileHash` 或 Linux `sha256sum` 校验各目录下的 `best_model.pdparams`。

| 实验目录                         | SHA-256                                                              |
| -------------------------------- | -------------------------------------------------------------------- |
| `exp3a_resnet18_imagenet_stem` | `71f2459599dca9c5b73a5186fb434fc6b5b3ccf31c27c2d9e64451d2adbd46a2` |
| `exp3b_resnet18_cifar`         | `2044a5b2bb44470d521d135fef980a8942953cdaf31372d2e4fb4dceda27e962` |
| `exp3c_resnet18_no_aug`        | `e2768c6f8efeadb0da1dc965335da0841544b78db3a0c84fa76d717e00444d20` |
| `exp4_densenet_cifar`          | `46839194ebb0da21047e4b9ca2752e737dd7651348a805087c36425882394f60` |

## 一、当前代码状态

- `src/config.py` 已登记 Dev-2 的四组实验名称、模型标识、训练轮数和优化器配置。
- `src/dataset.py` 与 CIFAR-10 本地数据目录已存在。
- `src/models/baseline.py` 实现了 `MLP`、`LeNet-5` 和 `VGG-11 (BN)`。
- `src/models/advanced.py` 已实现 ResNet-18 双首层变体与 DenseNet-BC，`src/models/__init__.py` 的 `build_model()` 已注册全部六种模型，`count_parameters()` 保持统一可用。
- `scripts/verify_models.py` 覆盖基线模型，`scripts/verify_advanced_models.py` 面向六种模型检查输出、反向传播、参数统计和 Python 3.7 AST。
- 本机已创建独立 Conda 环境 `ai-basement-dev2-py311`（Python 3.11.18、Paddle GPU 3.3.1），RTX 4060 可被识别为 `gpu:0`。仓库 `.venv` 仍是早前准备的 Python 3.13 环境，不用于本次 GPU 校验。
- Dev-3 的 `ce4a93f` 已交付 `src/engine.py` 和 `run_experiments.py`（OpenSpec `3.1`–`3.3`）。`origin/dev3` 的 `0b41fdd` 包含三组基线冒烟日志，均为 `smoke_test=true`、1 epoch。
- `origin/dev-1-data-baseline` 的 `0b4b2f5` 已包含 Dev-3 的训练入口和数据读取修正，并交付 `exp0`、`exp1`、`exp2` 的正式 `metrics.json`（`smoke_test=false`，历史分别为 40、40、80 轮）及三行 `summary.csv`。汇总以这次提交的三份 JSON 为基线来源，权重按团队约定留在训练机。
- Dev-2 已在 `450bf47` 合入 `0b4b2f5`。OpenSpec 中 Dev-2 主责的 `2.2`、`2.3`、`4.2`、`4.3` 均已完成，`2.4` 待 Writer-1 整合方法文案。

### 已执行进度（2026-12-14）

- [X] 完成 ResNet-18 双首层变体、DenseNet-BC 与模型工厂注册。
- [X] 新增覆盖六种模型的校验脚本。
- [X] 对 `src/` 与校验脚本共 7 个文件完成 Python 3.7 AST 解析及当前解释器编译检查。
- [X] 在 Python 3.11.18、Paddle GPU 3.3.1、RTX 4060（`gpu:0`）上完成全部六种模型的输出形状、交叉熵反向传播和参数统计检查。
- [X] OpenSpec 任务 `2.3` 已完成。三种新增模型与三种基线模型均输出 `[2, 10]`，反向传播成功，Python 3.7 AST 检查通过。

本次动态校验记录如下。

| 模型                       |   总参数量 | 可训练参数量 |
| -------------------------- | ---------: | -----------: |
| `mlp`                    |  1,710,346 |    1,708,810 |
| `lenet5`                 |     62,006 |       62,006 |
| `vgg11_bn`               |  9,236,618 |    9,231,114 |
| `resnet18_imagenet_stem` | 11,191,242 |   11,181,642 |
| `resnet18_cifar`         | 11,183,562 |   11,173,962 |
| `densenet_cifar`         |    181,210 |      176,122 |

本机 Windows GPU 校验使用 Python 3.11.18、Paddle GPU 3.3.1 cu126 wheel、NumPy 2.4.1 和 RTX 4060。Windows 下运行时，需要把当前 Conda 环境 `site-packages/nvidia/*/bin` 加入 `PATH`，并在 Python 进程中执行 `paddle.set_device("gpu:0")`。六种模型的前向和反向均实际通过。运行日志提示 Paddle 编译时 cuDNN 9.9 与环境中的 cuDNN 9.5 不一致，CIFAR pickle 加载也出现 NumPy 2.4.1 弃用警告。尚未确认该 NumPy 版本是否属于飞桨官方验证组合，也未进行降级对照，因此不据此锁定 NumPy 版本或判断兼容性问题已解决。

## 二、施工顺序

### 阶段 A：准备开发与验证环境

- [X] 确认本机 NVIDIA GPU 可用，Paddle 成功初始化 `gpu:0`。
- [X] 准备 Python 3.11.18 与 Paddle GPU 3.3.1 独立 Conda 环境 `ai-basement-dev2-py311`。
- [X] 确认 `import paddle`、GPU 设备初始化和 CIFAR-10 数据加载可运行。数据加载得到 45,000 个训练样本、5,000 个验证样本和 10,000 个测试样本，单样本格式为 `(3, 32, 32)` 的 `float32` 图像及 `int64` 标签。
- [X] 通过 Python 3.7 AST 语法检查，完成 PaddlePaddle 3.3.1 本机运行校验。
- [ ] 配合 Dev-3 在 AI Studio 的 PaddlePaddle 2.2.2 环境核验模型运行及选定的评估流程。

**完成标准**：能在本地环境导入 Paddle、读取现有数据，并确认训练设备。若 GPU 环境暂不可用，可先完成源码和 AST 检查，前向、反向与正式训练等环境恢复后再验证。

### 阶段 B：实现 Dev-2 模型与工厂

先在独立模块中实现模型，建议使用 `src/models/advanced.py`，降低与基线模型文件的并行编辑冲突；随后只在 `src/models/__init__.py` 增加导入和工厂注册。

#### B1. ResNet-18 双首层变体

- [X] 实现共用的 BasicBlock 和 ResNet-18 主体，包含 `[2, 2, 2, 2]` 四个残差阶段。
- [X] 实现 `resnet18_imagenet_stem`：首层 `7×7` 卷积，`stride=2`，并保留 `3×3, stride=2` 初始最大池化。
- [X] 实现 `resnet18_cifar`：首层 `3×3` 卷积，`stride=1`，不使用初始最大池化。
- [X] 确保两变体除首层及初始池化外，共用相同的残差主体和分类头，便于按实验设计进行对照。

#### B2. DenseNet-BC

- [X] 实现 `densenet_cifar`，深度 `L=40`、增长率 `k=12`、初始通道数 24。
- [X] 构建三个 DenseBlock，每个包含六组 bottleneck 卷积 `1×1 → 3×3`。
- [X] 在两个 Transition 中应用 `θ=0.5` 通道压缩和 `2×2` 平均池化。
- [X] 使用全局平均池化和线性层输出 10 类 logits。

#### B3. 工厂注册与参数统计

- [X] 将 `resnet18_imagenet_stem`、`resnet18_cifar`、`densenet_cifar` 注册进 `build_model()`。
- [X] 验证 `count_parameters()` 对三种新模型返回正确的总参数量与可训练参数量。
- [X] 确认模型默认输出 10 类，训练入口联调见阶段 E。

### 阶段 C：完成 M1 模型库联合校验

- [X] 对全部六种模型输入 `[2, 3, 32, 32]`，确认输出形状为 `[2, 10]`。
- [X] 对六种模型分别执行一次交叉熵损失计算和反向传播，确认无形状或梯度错误。
- [X] 打印并记录六种模型参数量，供 Writer-1 核对报告中的网络参数表。
- [X] 对新增及相关 `src/*.py` 执行 Python 3.7 AST 语法检查。
- [X] 使用独立的 `scripts/verify_advanced_models.py` 覆盖六种模型，保留 Dev-1 的基线校验脚本。
- [X] 在实现和验证证据齐全后勾选 OpenSpec 任务 `2.2`、`2.3`。

**完成标准**：六种模型均通过形状检查；Dev-2 三种模型均通过反向传播；语法检查通过；最终结构和参数量可复核。

### 阶段 D：完成 M1 文码对齐交接

- [X] 整理 Writer-1 所需的 ResNet 两种首层结构、DenseNet-BC 结构和实际参数统计，见下方 M1 交接表。
- [X] 与 `src/config.py` 核对四组实验的模型标识、数据增强开关、优化器和 epoch 设定。
- [X] 逐项核对模型代码、实验配置与 `openspec/changes/cifar10-classic-cnn-evolution/design.md` 描述，未发现结构或超参数差异。

**交接物**：模型结构说明、各模型参数统计、验证结果和已确认的超参数表。

#### M1 交接资料（Dev-2）

模型参数量来自 Python 3.11.18、Paddle GPU 3.3.1 下的实测，验证输入为批量大小为 2 的随机张量。`count_parameters()` 的总量取 `model.parameters()` 元素数。在本机验证的 Dev-2 模型中，总量包含 BatchNorm 的均值与方差状态，可训练量按 `stop_gradient=False` 统计。报告图表应注明所用列并保持统计口径一致。

| 模型配置                   | 结构摘要                                                                                                   |   总参数量 | 可训练参数量 |
| -------------------------- | ---------------------------------------------------------------------------------------------------------- | ---------: | -----------: |
| `resnet18_imagenet_stem` | `7×7, stride=2` 首层卷积、`3×3, stride=2` 初始最大池化，后接 `[2,2,2,2]` BasicBlock                | 11,191,242 |   11,181,642 |
| `resnet18_cifar`         | `3×3, stride=1` 首层卷积，不使用初始最大池化，后接相同的 `[2,2,2,2]` BasicBlock                       | 11,183,562 |   11,173,962 |
| `densenet_cifar`         | DenseNet-BC，`L=40, k=12`，初始通道 24，三个各含六层的 bottleneck DenseBlock，两个 `θ=0.5` Transition |    181,210 |      176,122 |

四组 Dev-2 实验配置均与 `src/config.py` 和日志核对。所有组使用 batch size 128、种子 `42`、交叉熵与余弦退火。表中的带动量 SGD 在 `src/engine.py` 中由 `paddle.optimizer.Momentum` 实现，调度周期由预设训练轮数决定。

| 实验                             | 模型                       | Epochs | 增强 | 优化器配置                                   |
| -------------------------------- | -------------------------- | -----: | ---- | -------------------------------------------- |
| `exp3a_resnet18_imagenet_stem` | `resnet18_imagenet_stem` |     80 | 开   | SGD，lr=0.1，momentum=0.9，weight decay=5e-4 |
| `exp3b_resnet18_cifar`         | `resnet18_cifar`         |    100 | 开   | SGD，lr=0.1，momentum=0.9，weight decay=5e-4 |
| `exp3c_resnet18_no_aug`        | `resnet18_cifar`         |    100 | 关   | SGD，lr=0.1，momentum=0.9，weight decay=5e-4 |
| `exp4_densenet_cifar`          | `densenet_cifar`         |    100 | 开   | SGD，lr=0.1，momentum=0.9，weight decay=1e-4 |

`exp3b` 与 `exp3c` 的配置仅切换随机数据增强，可用于增强消融。`exp3a` 与 `exp3b` 同时存在首层、训练轮数（80/100）和余弦调度周期差异，报告应将结果描述为两套预设的对照。`exp4` 与 `exp3b` 的权重衰减也有差异，适合比较各自预设下的参数效率和表现。

### 阶段 E：同步团队代码并验证训练入口

- [X] 2026-12-15 在隔离工作树组合 `0b4b2f5` 的入口与 `a495164` 的模型代码，在本机 RTX 4060 上通过 7 组端到端冒烟，逐组核验了最佳权重、1 轮历史、10,000 张测试图的评估和汇总。3 份正式基线 JSON 与 `0b4b2f5` 的内容一致。组合版本的 12 个 Python 文件通过 Python 3.7 AST 检查。
- [X] 本地合并提交 `450bf47` 已纳入 Dev-3 的训练入口和 Dev-1 的三组正式基线日志。OpenSpec `tasks.md` 中 Dev-1 的 `1.1`–`1.4`、`2.1`、`4.1`，Dev-3 的 `3.1`–`3.3`，以及 Dev-2 的 `2.2`、`2.3` 均保留为完成状态。
- [X] 在合并后的正式提交 `211cece` 上复跑七组 GPU 冒烟，将联调证据整理到交接记录。
- [ ] 由 Dev-3 确认团队分支的 `3.4`。若训练源码发生变化，在更新后的分支复跑全组冒烟。

切换到 `ai-basement-dev2-py311` 并按上文配置 CUDA DLL 路径。在仓库根目录运行冒烟命令，写入独立输出目录以保护正式基线日志和权重。

```powershell
python run_experiments.py --exp all --smoke-test --output-dir outputs/smoke --num-workers 0
```

核验 7 组均为 `gpu:0`，各自产出单轮历史、最佳权重和 10,000 张测试图的评估，且 `outputs/smoke/summary.csv` 包含 7 行 `smoke_test=True`。测试结果仅用于验证链路，训练配置和权重选择使用训练集与验证集。

### 阶段 F：运行 Dev-2 四组正式实验并准备 M2 交接

以下命令记录本机正式训练顺序，使用 `src/config.py` 预设。另行验证训练链路时，在独立输出目录执行上方的冒烟命令。

```powershell
python run_experiments.py --exp exp3b_resnet18_cifar --num-workers 0
python run_experiments.py --exp exp3c_resnet18_no_aug --num-workers 0
python run_experiments.py --exp exp3a_resnet18_imagenet_stem --num-workers 0
python run_experiments.py --exp exp4_densenet_cifar --num-workers 0
python run_experiments.py --summarize-only
```

- [X] 按 `exp3b`、`exp3c`、`exp3a`、`exp4` 的顺序执行正式训练并核对四组产物。
- [X] `exp3b`、`exp3c`、`exp3a` 已通过验收，OpenSpec `4.2` 已完成。`exp3b` 的混淆矩阵和高置信度错分样例字段已核验，可用于 Dev-3 的诊断图。
- [X] `exp4` 已通过验收。`--summarize-only` 刷新了含 Dev-1 基线的正式汇总，全表恰好 7 组，轮数依次为 `40/40/80/80/100/100/100`，全部 `smoke_test=False`。指标可追溯到对应 JSON，OpenSpec `4.3` 已完成。
- [ ] Dev-3 补齐正式图表后，将 `outputs/summary.csv`、7 组 `metrics.json` 和 `outputs/figures/` 交给 Writer-2，确认 M2 数据冻结。

#### Dev-2 正式结果

数值来自 `outputs/summary.csv` 和对应实验的 `metrics.json`。

| 实验                             | 轮数 | 最佳轮次 | 最佳验证准确率 | 测试准确率 | Macro-F1 |
| -------------------------------- | ---: | -------: | -------------: | ---------: | -------: |
| `exp3a_resnet18_imagenet_stem` |   80 |       80 |         88.02% |     87.24% | 0.872458 |
| `exp3b_resnet18_cifar`         |  100 |       99 |         95.22% |     94.76% | 0.947559 |
| `exp3c_resnet18_no_aug`        |  100 |       89 |         89.64% |     88.33% | 0.882826 |
| `exp4_densenet_cifar`          |  100 |       91 |         92.06% |     91.22% | 0.912260 |

在同一模型和 100 轮的预设下，启用随机增强的 `exp3b` 比 `exp3c` 的测试准确率高 6.43 个百分点。四组最佳权重均在各自输出目录中。绘制主力模型的错分图时，可从 `outputs/exp3b_resnet18_cifar/metrics.json` 读取 `test.confusion_matrix` 和 `test.misclassified_samples`。

### 阶段 G：结果交接与最终验收配合

- [X] 同步正式结果到 `origin/Dev-2`，整理 Dev-3、Writer-1 和 Writer-2 所需的证据及引用口径。
- [X] 生成并校验 `exp3b` 权重交接包，使用权重分别在本机 CPU 和 GPU 完成 10,000 张测试图的复评，两次准确率均为 94.76%。
- [ ] Dev-3 和报告组确认取得同版正式成果。
- [ ] Dev-3 完成联调确认，Writer-1 完成方法描述核对。
- [ ] Dev-3 与 Writer-2 完成图表和指标交接，Dev-2 核对图文一致性。
- [ ] Dev-3 留存 AI Studio 实跑与提交记录，Dev-2 配合核对模型、评估结果和报告贡献。

## 三、实验记录与交付检查

每组实验完成后检查以下内容：

- [X] `outputs/<exp_name>/metrics.json` 的 `smoke_test` 为 `false`，`config.epochs`、`config.planned_epochs` 与 `training.history` 长度等于预设轮数。
- [X] 实验名、模型标识、增强开关、优化器、调度器与集中配置一致，环境字段记录运行设备及 Python、Paddle 版本，`config.seed` 为 `42`。
- [X] `best_model.pdparams` 已保存，`training.best_epoch` 对应最高验证准确率。测试部分 `test.num_samples` 为 10,000，混淆矩阵为 `10×10` 且计数和为 10,000。
- [ ] 发给 Dev-3 和报告组的指标可追溯至对应的正式 JSON，`exp3b` 最佳权重按需通过团队指定方式共享供 Notebook 评估。

## 四、当前边界与执行提醒

- 正式训练使用本机 GPU。AI Studio 的 Python 3.7、PaddlePaddle 2.2.2 运行验证随 Dev-3 的 Notebook 交付完成。
- 四组单卡正式训练合计约 2 小时 18 分钟，按正式日志的 `training.total_train_time_sec` 相加得到 8,281.171 秒。
