## Context

本项目为北京交通大学《人工智能》课程大作业，已锁定 `CIFAR-10` 图像分类任务并确定采用 **方案 A（经典网络演进 + 关键消融）**，由 **5 人团队（3 名实验开发者 `Dev-1`/`Dev-2`/`Dev-3` + 2 名实验报告写作者 `Writer-1`/`Writer-2`）** 协作交付。项目采用“团队本地并行训练 + 平台兼容提交 + 报告平行撰写”策略：
- **本地训练侧**：团队成员在配备 NVIDIA GPU（如 RTX 4060 等）的本地开发机上，通过独立虚拟环境 `.venv`（推荐 `Python 3.11` + `paddlepaddle-gpu 3.3.1` + `numpy` + `matplotlib` + `scikit-learn` + `tqdm`）并行运行各自负责的实验组，并统一将权重、日志与图表产物落盘至项目工作区 `outputs/`（避免占用系统盘临时空间）。
- **平台提交侧**：百度飞桨 AI Studio（项目 ID `10946326`），默认运行环境为 `Python 3.7` + `PaddlePaddle 2.2.2`，原始压缩包位于 `/home/aistudio/data/cifar-10-python.tar.gz`，持久化工作区为 `/home/aistudio/work`。
- **报告协作侧**：2 名实验报告写作者与 3 名开发者同步推进，以 `proposal.md`、`design.md` 与 `outputs/` 中的真实实验产物作为唯一事实来源，避免等待全部训练结束后才仓促动笔。

## Goals / Non-Goals

**Goals:**
- 建立职责解耦、低冲突的 5 人团队代码与文档协作架构，明确 `Dev-1` / `Dev-2` / `Dev-3` / `Writer-1` / `Writer-2` 的分工边界与里程碑交接物；
- 实现跨开发机与跨版本兼容（纯 `numpy` 增强、`Paddle 2.2.2` / `3.3.1` 通用 API、`Python 3.7` 语法子集与 AST 自动检查），确保不同成员跑出的实验口径完全一致、可汇合对比；
- 支持按实验组独立运行并在工作区 `outputs/` 中自动聚合生成全局 `summary.csv`；
- 产出一份可直接上传 AI Studio 运行或评估的自包含 `.ipynb` 文件、全套诊断可视化图表，以及覆盖 5 人分工的四板块实验报告素材文档。

**Non-Goals:**
- 不引入第三方大规模视觉库（如外部拓展包或高版本专用算子），不下载 ImageNet 外部预训练权重；
- 不在本阶段纳入其余 3 个平台数据集（`MNIST`、`新冠辅助诊断`、`images`）；
- 严禁在真实运行日志产出前，在报告文档或可视化脚本中填充任何预设、估算或占位准确率/Loss 数值。

## Decisions

### 1. 5 人团队模块解耦与 Dev-Writer 交接契约
- **职责与文件 ownership 划分**（降低并行修改冲突）：
  - **`Dev-1`（数据工程与基线实验负责人）**：主责 `src/config.py`、`src/dataset.py`、数据管道校验脚本，以及基础模型实现与训练运行（`exp0_mlp`、`exp1_lenet5`、`exp2_vgg11_bn`）。
  - **`Dev-2`（核心架构与消融实验负责人）**：主责深层及改进模型实现（`ResNet-18` 双首层变体、`DenseNet-BC`）与统一模型构建/参数统计工厂，以及核心与消融实验训练运行（`exp3a_resnet18_imagenet_stem`、`exp3b_resnet18_cifar`、`exp3c_resnet18_no_aug`、`exp4_densenet_cifar`）。
  - **`Dev-3`（训练评估引擎、可视化与平台提交负责人）**：主责 `src/engine.py`、`run_experiments.py`、全组 `--smoke-test` 联调、真实日志可视化模块 `src/visualize.py`，以及 AI Studio 自包含提交版 `notebooks/cifar10_classic_cnn_aistudio.ipynb` 的生成、AST 校验与平台提交。
  - **`Writer-1`（问题建模与方法描述负责人）**：在开发组搭框架期间并行完成实验报告「一、问题建模」与「二、方法描述」（含 CIFAR-10 数据特征、预处理与增强公式、5 类网络结构演进图/表及超参数设定），并在阶段 2 末与 `Dev-1`、`Dev-2` 完成“文码对齐”核对。
  - **`Writer-2`（实验结果分析、分工汇总与统稿负责人）**：在阶段 4~5 接收 `Dev-1`/`Dev-2` 汇总的 `outputs/summary.csv`、`metrics.json` 与 `Dev-3` 生成的 `outputs/figures/*.png`，撰写「三、实验结果分析」（定量排名、参数效率分析、小图改造与增强消融结论、混淆矩阵与误判案例归因），汇总 5 人「四、贡献与分工」，组织全员交叉审校后完成最终格式定稿与助教邮箱投递。
- **跨开发机结果聚合契约**：每组实验产物独立写入 `outputs/<exp_name>/metrics.json`（含实验配置、种子、设备名、Paddle 版本、每轮历史曲线、测试集多维度指标及错分样例索引），每次 `run_experiments.py` 执行完毕或触发汇总命令时，自动扫描 `outputs/*/metrics.json` 并重新生成统一的 `outputs/summary.csv`，使不同开发者在不同开发机运行不同实验组后只需合并 `metrics.json` 即可一键生成全局对比表与图表。
- **并行里程碑与交接点**：
  - **M1（基建与方法对齐点）**：`Dev-1`/`Dev-2`/`Dev-3` 完成数据管道、模型库与 7 组 `--smoke-test` 联调 → `Writer-1` 锁定网络结构、参数量与超参数描述。
  - **M2（实验数据冻结点）**：`Dev-1` 完成 `exp0`~`exp2`，`Dev-2` 完成 `exp3a`~`exp4`，`Dev-3` 产出全部真实图表 → 向 `Writer-2` 正式冻结并交付 `outputs/summary.csv` 与 `outputs/figures/`。
  - **M3（双交付物联合验收点）**：`Dev-3` 验证 AI Studio Notebook 跑通并提交平台；`Writer-1` 与 `Writer-2` 完成四板块报告定稿并经全组核对真实指标与个人分工后发往助教邮箱。

### 2. 跨版本 PaddlePaddle（2.2.2 vs 3.3.1）与 Python 3.7 兼容策略
- **决策**：
  1. **语法限定**：全部源码与导出 Notebook 严格使用 `Python 3.7` 语法（使用 `typing.Dict` / `List` / `Optional` / `Tuple` 替代 `dict[...]`、`int | None`，不使用海象运算符 `:=` 和 `match`）。
  2. **纯 NumPy 数据预处理与增强**：绕过 `paddle.vision.transforms` 在 2.x 与 3.x 之间的行为差异，在 `paddle.io.Dataset.__getitem__` 中统一用 `numpy` 完成图像还原（`reshape(3, 32, 32)` → `HWC` 增强 → `CHW float32` 归一化），保障所有开发者本地环境与 AI Studio 预处理完全一致。
  3. **张量标量提取与设备切换兼容**：统一封装标量提取函数 `float(np.asarray(tensor.numpy()).item())`，兼容 `Paddle 2.2.2` 返回 `[1]` 一维数组与 `Paddle 3.3.1` 返回 `0-d` 标量数组的差异；设备初始化使用 `paddle.set_device('gpu:0' if paddle.is_compiled_with_cuda() else 'cpu')`。
  4. **基础算子白名单**：仅使用 `nn.Conv2D`、`nn.BatchNorm2D`、`nn.ReLU`、`nn.MaxPool2D`、`nn.AvgPool2D`、`nn.AdaptiveAvgPool2D`、`nn.Linear`、`nn.Dropout`、`nn.Flatten`、`nn.CrossEntropyLoss`、`paddle.optimizer.SGD`、`paddle.optimizer.Adam` 与 `paddle.optimizer.lr.CosineAnnealingDecay` 等自 Paddle 2.0 起即稳定的核心 API。
- **模块化代码组织考量**：为方便 `Dev-1` 与 `Dev-2` 并行编写各自负责的模型且不发生同文件合并冲突，`src/models.py` 可作为统一注册与导出入口，或按 `src/models/` 子模块拆分为基线模型文件（`Dev-1`）与深层改进模型文件（`Dev-2`）再统一导出 `build_model()` 与 `count_parameters()`。

### 3. 方案 A 模型架构与受控实验矩阵设计
所有模型统一接收 `[B, 3, 32, 32]` 输入并输出 `[B, 10]` logits，统一在固定种子切分的 45,000 训练 / 5,000 验证集上筛选最优验证权重，最终在 10,000 测试集上评估：

| 实验标识 | 负责开发者 | 模型架构 | 关键结构设计 | 数据增强 | 优化器与调度预设 | 计划 Epochs |
| :--- | :---: | :--- | :--- | :---: | :--- | :---: |
| `exp0_mlp` | `Dev-1` | `MLP` | `3072 → 512 → 256 → 10`（含 `BatchNorm1D` + `ReLU` + `Dropout(0.3)`） | 开 | `Adam(lr=1e-3, weight_decay=1e-4)` + Cosine | 40 |
| `exp1_lenet5` | `Dev-1` | `LeNet-5` | 3 通道适配：`Conv(3→6, 5×5) → Pool → Conv(6→16, 5×5) → Pool → FC(400→120→84→10)` | 开 | `Adam(lr=1e-3, weight_decay=1e-4)` + Cosine | 40 |
| `exp2_vgg11_bn` | `Dev-1` | `VGG-11 (BN)` | 5 组 `3×3` 卷积块（通道 `64, 128, 256, 512, 512`）+ `BN` + 4 次 `2×2` 池化（末特征图 `2×2`）→ `AdaptiveAvgPool2D(1)` → `Linear(512→10)` | 开 | `SGD(lr=0.05, momentum=0.9, wd=5e-4)` + Cosine | 80 |
| `exp3a_resnet18_imagenet_stem` | `Dev-2` | `ResNet-18` (标准首层) | 首层 `7×7, s=2, pad=3` + `MaxPool(3×3, s=2)` + `[2,2,2,2]` BasicBlock | 开 | `SGD(lr=0.1, momentum=0.9, wd=5e-4)` + Cosine | 80 |
| `exp3b_resnet18_cifar` | `Dev-2` | `ResNet-18` (CIFAR 适配主力) | 首层 `3×3, s=1, pad=1`（**无初始 MaxPool**）+ `[2,2,2,2]` BasicBlock | 开 | `SGD(lr=0.1, momentum=0.9, wd=5e-4)` + Cosine | 100 |
| `exp3c_resnet18_no_aug` | `Dev-2` | `ResNet-18` (CIFAR 适配) | 与 `exp3b` 结构及超参完全一致，仅关闭随机增强 | **关** | `SGD(lr=0.1, momentum=0.9, wd=5e-4)` + Cosine | 100 |
| `exp4_densenet_cifar` | `Dev-2` | `DenseNet-BC` (L=40, k=12) | 首层 `3×3`（`24` 通道）+ 3 个 DenseBlock（各 6 组 Bottleneck `1×1→3×3`）+ 2 个 Transition（`θ=0.5` 压缩 + `AvgPool2D(2)`）→ 全局平均池化 → `Linear` | 开 | `SGD(lr=0.1, momentum=0.9, wd=1e-4)` + Cosine | 100 |

### 4. 单文件 Notebook 协同导出与工作区输出规范
- **自包含 Notebook 导出（`Dev-3` 主责）**：本地采用模块化 `src/` 工程便于 3 名开发者协作与测试；提交至 AI Studio 时通过组装逻辑将核心模块按依赖顺序集成进 `notebooks/cifar10_classic_cnn_aistudio.ipynb`，避免平台多文件导入路径问题。
- **工作区落盘与绘图保护**：所有实验输出统一写入工作区 `outputs/`，禁止向开发机系统盘临时目录写入大体积中间文件，单组实验仅保留覆盖式最佳权重 `best_model.pdparams`；Matplotlib 导入时强制使用无头 `Agg` 后端并配置中文字体回退（`SimHei` / `Microsoft YaHei` / `WenQuanYi Micro Hei`，缺失时自动回退英文标注），避免不同开发机渲染出现方框乱码。

## Risks / Trade-offs

- **[Risk] 多名开发者并发编辑模型或配置文件导致合并冲突** → **Mitigation**: 通过 `src/config.py` 集中冻结实验字典，将基线模型（`Dev-1`）与深层改进模型（`Dev-2`）在模块或文件边界内清晰隔离，训练/可视化（`Dev-3`）仅通过统一工厂接口与 JSON 日志格式对接。
- **[Risk] 不同开发机硬件或软件环境差异导致跨机实验对比口径不一致** → **Mitigation**: 通过固定全局随机种子、统一使用 `src/dataset.py` 与 `src/engine.py` 同一套数据处理/评估代码，并在 `metrics.json` 中强制记录硬件设备、Paddle 版本与随机种子元数据以便审计。
- **[Risk] 报告写作者与开发者并行推进时，报告描述的架构/超参细节与最终代码不一致** → **Mitigation**: 设立 M1“文码对齐”与 M2“数据冻结”两个明确交接点，`Writer-1` 根据 `src/models` 与 `src/config.py` 终版核对参数量与超参数表，`Writer-2` 严格仅从 `outputs/summary.csv` 与 `outputs/figures/` 引用数据。
- **[Risk] 本地 `paddlepaddle-gpu 3.3.1` 与 AI Studio `PaddlePaddle 2.2.2` 存在 API 差异** → **Mitigation**: 严格限定 `Python 3.7` 语法子集与 Paddle 基础算子白名单，并在导出 Notebook 后执行 AST 语法校验及在 AI Studio 环境实测运行评估流程。
- **[Risk] 团队成员未确认 5 人组队合规性或助教邮箱** → **Mitigation**: 在交接与提交前由成员核对课程群/课堂通知，确认 5 人组队规范及实验报告投递邮箱与模板要求。
