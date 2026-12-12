## Why

北京交通大学《人工智能》基础课程项目已确定选择 **CIFAR-10**（10 类 `32×32` 彩色图像分类）作为核心实验任务，并由 **5 人团队协同完成（3 名实验开发者 `Dev-1` / `Dev-2` / `Dev-3` + 2 名实验报告写作者 `Writer-1` / `Writer-2`）**。为充分发挥团队并行协作优势并避免仅调用单一模型导致实验单薄，需要建立一套覆盖课堂核心网络演进脉络、边界清晰、支持跨开发机复现的方案 A 实验与报告协作体系，同时兼顾团队本地 GPU 高效并行训练、百度飞桨 AI Studio（`Python 3.7` + `PaddlePaddle 2.2.2`）兼容提交与高质量四板块实验报告产出。

## What Changes

- **5 人协同分工与并行交付体系**：
  - **实验开发组（`Dev-1`、`Dev-2`、`Dev-3`）**：按“数据与基线实验”、“核心深层模型与消融”、“训练引擎、可视化与平台提交”三条清晰边界解耦开发，各自独立输出结构化实验日志与图表并汇总至统一工作区；
  - **实验报告组（`Writer-1`、`Writer-2`）**：在开发组搭建与训练期间同步推进「问题建模」与「方法描述」起草，并在开发组交付真实运行日志与图表后完成「实验结果分析」、5 人「贡献与分工」汇总及全稿统稿。
- **跨环境数据读取与预处理管道**：建立兼容团队成员本地数据目录（`cifar-10-python/cifar-10-batches-py/`）与 AI Studio 挂载压缩包（`/home/aistudio/data/cifar-10-python.tar.gz` 解压至 `/home/aistudio/work`）的自动路径解析与加载器；使用统一固定种子分层切分为 45,000 训练 / 5,000 验证集，严格隔离 10,000 `test_batch`；使用纯 `numpy` 实现归一化及可开关的训练期数据增强（`RandomCrop(32, padding=4)` + `RandomHorizontalFlip(0.5)`）。
- **双版本兼容的经典模型家族（5 类模型，6 种构建配置）**：严格遵循 `Python 3.7` 语法与 `PaddlePaddle 2.2.2` / `3.3.1` 通用 API，实现 `MLP`、`LeNet-5`、`VGG-11 (BN)`、`ResNet-18`（标准 ImageNet 首层版与 CIFAR `3×3` 无池化首层版）及 `DenseNet-BC`（CIFAR 轻量版），并提供模块化解耦注册与参数量统计。
- **方案 A 受控对比实验矩阵（共 7 组，由 `Dev-1` 与 `Dev-2` 分组负责训练）**：
  1. `exp0_mlp`（`Dev-1`）：全连接基线（验证展平像素破坏空间结构与参数效率低下）；
  2. `exp1_lenet5`（`Dev-1`）：早期浅层 CNN 基线（3 通道 `32×32` 适配）；
  3. `exp2_vgg11_bn`（`Dev-1`）：深层纯 `3×3` 卷积堆叠代表（全局平均池化替代重型 FC）；
  4. `exp3a_resnet18_imagenet_stem`（`Dev-2`）：标准首层（`7×7, s=2` + `MaxPool`）ResNet-18 对照组；
  5. `exp3b_resnet18_cifar`（`Dev-2`）：**核心主力模型**（`3×3, s=1` 首层、无初始 `MaxPool` + 数据增强 + 余弦退火学习率）；
  6. `exp3c_resnet18_no_aug`（`Dev-2`）：主力模型去除训练期随机增强的消融对照组；
  7. `exp4_densenet_cifar`（`Dev-2`）：轻量 `DenseNet-BC` 进阶对比组（对比特征拼接复用与参数效率）。
- **统一训练评估引擎、日志聚合与双交付物产出（`Dev-3` + 报告组协同）**：提供单组/全量/冒烟测试调度、跨机运行独立 `metrics.json` 落盘与 `summary.csv` 自动聚合、真实日志驱动的多维度对比图表、AI Studio 自包含提交版 `.ipynb` 以及面向 5 人团队的实验报告素材文档。

## Capabilities

### New Capabilities
- `cifar10-data-pipeline`: 跨开发机与 AI Studio 平台的数据路径探测、按需解压、确定性分层训练/验证划分、测试集隔离、通道归一化与纯 NumPy 可开关数据增强。
- `classic-model-zoo`: 支持双组开发者并行扩展、兼容 `Python 3.7` 与 `PaddlePaddle 2.2.2`/`3.3.1` 的 5 类经典网络（`MLP`、`LeNet-5`、`VGG-11-BN`、`ResNet-18` 双首层变体、`DenseNet-BC`）构建工厂与参数统计。
- `experiment-runner-and-eval`: 固定随机种子、支持按开发者分组执行 7 组实验与自动聚合汇总表、基于验证集保存最佳权重至工作区 `outputs/`，以及多维度测试集评估与环境元数据记录。
- `visualization-and-submission`: 基于真实实验日志的多维度对比图表生成、AI Studio 自包含 Notebook 产出以及包含 5 人「贡献与分工」的四板块实验报告素材整理。

### Modified Capabilities

## Impact

- **新增目录与协作文件边界**：将在仓库新增 `src/`（按分工拆分为配置/数据、经典模型子模块、引擎与可视化模块）、`run_experiments.py`（统一实验调度入口）、`notebooks/`（AI Studio 提交版 `.ipynb`）、`docs/`（实验报告素材与分工汇总文档）及 `outputs/`（各实验独立日志、权重与汇总图表目录）。
- **运行环境与跨机复现**：团队本地训练机可使用 `.venv`（如 `Python 3.11` + `paddlepaddle-gpu 3.3.1` + `numpy` + `matplotlib` + `scikit-learn` + `tqdm`），同时所有源码与导出 Notebook 保持 `Python 3.7` 与 `PaddlePaddle 2.2.2` 兼容性，确保在 AI Studio 平台顺利运行与评阅。
- **存储与版本控制**：所有权重、日志与图表统一落盘至项目工作区 `outputs/`，避免占用开发机系统盘临时空间；大体积模型权重、本地数据集与临时缓存通过 `.gitignore` 忽略，仅将源码、结构化轻量报告素材及规格文档纳入协作仓库。
