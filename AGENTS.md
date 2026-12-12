# AGENTS.md

本文件为在 `d:\ai-basement` 工作区协助完成《人工智能》课程项目的 AI Agent 提供项目背景、环境约束与开发指导。

## 1. 项目背景

- **项目名称**：人工智能基础课程项目（北京交通大学《人工智能》课程作业）
- **目标平台**：百度飞桨 AI Studio（项目 ID：`10946326`）
- **截止时间**：`2026-12-31 08:00`
- **团队模式**：5 人协作小组（3 名实验开发者 `Dev-1` / `Dev-2` / `Dev-3` + 2 名实验报告写作者 `Writer-1` / `Writer-2`）
- **当前状态**：已选定 **`CIFAR-10` 图像分类** 作为课程项目选题，本地已准备数据集目录 `cifar-10-python/cifar-10-batches-py/`，现按 5 人协同方案进入实验设计与编码阶段。详细任务背景见 [作业说明.md](./作业说明.md)。

## 2. 运行环境与目录约定（团队本地 GPU 训练 + AI Studio 提交）

本项目采用 **“团队本地 NVIDIA GPU（如 RTX 4060）并行训练调参 + AI Studio 兼容提交”** 模式：

- **本地训练侧**：
  - 团队成员在各自配备 NVIDIA GPU（如 RTX 4060）的本地开发机上使用独立 `.venv` 虚拟环境（`Python 3.11` + `paddlepaddle-gpu 3.3.1`）完成数据预处理、模型训练与对比实验；本地数据集目录统一约定为 `cifar-10-python/cifar-10-batches-py/`。
  - 代码必须集中管理随机种子、路径与运行配置，实现跨成员复现及本地 Windows 路径与 AI Studio Linux 路径的清晰分离。
  - 所有权重、日志与图表产物统一落盘至项目工作区 `outputs/`，避免占用开发机系统盘临时目录。
- **AI Studio 提交侧**：
  - **Python 版本**：`Python 3.7`（避免使用 Python 3.8+ 才引入的语法，如海象运算符 `:=`、高版本类型注解语法 `list[str]` / `int | None` 等）。
  - **深度学习框架**：默认预装 `PaddlePaddle 2.2.2`（`import paddle`）。如非必要或用户明确要求切换为 PyTorch，优先使用 `PaddlePaddle 2.2.2` 兼容的 API，避免使用更高版本 PaddlePaddle 新增或已废弃的接口。
  - **平台目录结构**：
    - 数据集挂载目录：`/home/aistudio/data`（`cifar-10-python.tar.gz` 所在只读/原始压缩包目录）
    - 持久化工作目录：`/home/aistudio/work`（解压后的数据、权重与输出结果存放目录）
    - 第三方扩展库目录（如需要持久化安装）：`/home/aistudio/external-libraries`

## 3. 已选数据集与任务边界

本项目聚焦于 **CIFAR-10 图像分类任务**：

- **目标数据集**：`cifar-10-python.tar.gz`（解压后为 `cifar-10-batches-py/`），共 10 类、60,000 张 `32×32` 彩色图像（`data_batch_1`~`data_batch_5` 共 50,000 张训练图，`test_batch` 共 10,000 张测试图）。
- **平台其余数据集说明**：挂载数据集（ID：`143050`）中其余 3 个压缩包（`MNIST.zip`、`新冠辅助诊断数据集.zip`、`images.zip`）仅作为作业背景记录，**不纳入本项目编码与实验范围**。

**Agent 行为准则**：
- 围绕 CIFAR-10 开展可复现的对比实验设计（如 Baseline CNN 与适配 `32×32` 小图的 ResNet 改进模型），明确训练集/验证集划分方式，禁止在未验证测试集之前调参泄露测试信息。
- 编写数据解压与读取脚本时，必须兼容直接读取本地 `cifar-10-python/cifar-10-batches-py/` 与从 `/home/aistudio/data/cifar-10-python.tar.gz` 解压读取，检查目标路径是否存在并处理好跨平台路径拼接。

## 4. 交付物要求

协助用户产出时需兼顾两项交付物：

1. **可运行的源码 / Notebook**：
   - 包含完整的流程：数据解压与检查 → 数据集定义与预处理 → 模型定义 → 训练循环（记录 Loss 与 Accuracy）→ 验证/测试评估与结果可视化。
   - 代码应结构清晰、注释清楚，方便用户直接复制到 AI Studio Notebook 单元格中分步运行。
2. **实验报告素材 / 大纲**：
   - 必须覆盖 4 个核心板块：**问题建模**、**方法描述**、**实验结果分析**、**贡献与分工**。
   - 涉及实验数据时，只引用用户实际运行输出的结果，禁止编造准确率、Loss 数值或图表数据。

## 5. 5 人团队角色分工与交接契约

本项目采用 **3 名实验开发者 + 2 名实验报告写作者** 的分工协作模式：

- **角色分工**：
  - `Dev-1`（数据工程与基线实验负责人）：负责工程基建、`src/config.py`、`src/dataset.py` 及基础实验组（`exp0_mlp`、`exp1_lenet5`、`exp2_vgg11_bn`）的实现与训练。
  - `Dev-2`（核心架构与消融实验负责人）：负责 `ResNet-18` 双首层变体、`DenseNet-BC` 与统一模型工厂 `src/models.py`，运行主力及进阶实验组（`exp3a`、`exp3b`、`exp3c`、`exp4`）。
  - `Dev-3`（训练评估引擎、可视化与平台提交负责人）：负责 `src/engine.py`、`run_experiments.py`、全组 `--smoke-test` 联调、`src/visualize.py` 及 AI Studio 自包含 Notebook 的验证与平台提交。
  - `Writer-1`（问题建模与方法描述负责人）：同步起草实验报告「一、问题建模」与「二、方法描述」，并与 `Dev-1`/`Dev-2` 核对模型结构与超参数细节确保文码一致。
  - `Writer-2`（实验结果分析、分工汇总与统稿负责人）：依据真实日志与图表撰写「三、实验结果分析」，汇总 5 人「四、贡献与分工」并负责报告定稿与投递。
- **交接与协作契约**：
  - **代码模块解耦**：`Dev-1`、`Dev-2`、`Dev-3` 按职责边界分工编辑对应模块与实验组，统一通过 `outputs/<exp_name>/metrics.json` 落盘并自动聚合为 `outputs/summary.csv`。
  - **唯一事实来源（Dev → Writer）**：报告组只引用 `outputs/` 中真实运行产出的指标日志与 `outputs/figures/` 图表，严禁在实验未完成时填充估算数据。
  - **语言规范**：全程使用简体中文进行交流、撰写文档与代码注释（代码标识符、路径、API 名称保持英文原样）。
  - **不确定信息**：助教邮箱、5 人组队合规性、报告模板等信息在平台页面中缺失，遇到相关问题时提醒团队成员核对课程群或课堂通知，不要自行猜测。

## 6. 项目约定

为保证 5 人团队开发、跨机实验复现与文档协作的一致性，本仓库遵循以下约定（OpenSpec 上下文配置见 [openspec/config.yaml](./openspec/config.yaml)）：

1. **仓库目录约定（按需创建）**：
   - `openspec/`：OpenSpec 规格、变更提案与项目配置（[config.yaml](./openspec/config.yaml)）
   - `.agent/skills/` 与 `.agent/workflows/`：项目级 OpenSpec 工作流技能与命令模板
   - `src/` 与 `notebooks/`：模块化源码（配置、数据、模型、引擎、可视化）与 AI Studio 自包含 Notebook 文件
   - `outputs/`：本地实验权重、结构化指标日志（`metrics.json`、`summary.csv`）与报告图表（大体积权重由 `.gitignore` 忽略）
   - `docs/` 或根目录文档：作业说明与实验报告素材（如 [作业说明.md](./作业说明.md)）
2. **开发流程约定（Spec-Driven）**：
   - 围绕已选定的 CIFAR-10 图像分类任务，较大功能、模型结构或实验方案变更优先通过 OpenSpec 工作流（如 `/opsx:propose` → `/opsx:apply` → `/opsx:archive`）先明确提案、规格、分工与任务清单，再并行编写代码与报告，保持实验设计与代码、报告三方同步。
3. **代码与实验复现约定**：
   - 固定随机种子（如 `paddle.seed` / `numpy.random.seed`），集中管理超参数与路径配置，做好团队本地 GPU 与 AI Studio 路径分离。
   - 严格遵守 `Python 3.7` 与 `PaddlePaddle 2.2.2` 兼容性（若未明确切换框架）。
   - 所有实验准确率、Loss 等数据必须来自真实运行日志，禁止虚构或估算结果。
4. **命名与文档约定**：
   - 代码文件、函数与变量使用英文 `snake_case`（类使用 `PascalCase`）；文档、提交说明与代码注释统一使用简体中文。
