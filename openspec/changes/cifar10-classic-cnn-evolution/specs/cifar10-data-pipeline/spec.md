## ADDED Requirements

### Requirement: 跨平台数据路径探测与按需解压
系统 MUST 支持自动探测并兼容团队任意成员的本地开发机目录与百度飞桨 AI Studio 平台的 CIFAR-10 数据路径，并在需要时自动完成一次性解压。

#### Scenario: 团队本地开发机直接读取已解压数据目录
- **WHEN** 任意开发组成员（`Dev-1` / `Dev-2` / `Dev-3`）在本地工作区运行且存在 `cifar-10-python/cifar-10-batches-py/`（含 `data_batch_1`~`data_batch_5` 与 `test_batch`）
- **THEN** 数据管道直接从本地目录加载数据文件，无需重新解压或访问网络下载

#### Scenario: AI Studio 环境自动解压压缩包并复用持久目录
- **WHEN** 程序在 AI Studio 运行且存在 `/home/aistudio/data/cifar-10-python.tar.gz`，同时目标解压目录 `/home/aistudio/work/cifar-10-batches-py` 尚不存在
- **THEN** 数据管道使用 `tarfile` 将压缩包解压至 `/home/aistudio/work`；若目标目录已存在则直接跳过解压并复用现有文件

#### Scenario: 缺失有效数据路径时清晰报错
- **WHEN** 本地默认路径、AI Studio 路径及显式传入的数据路径均不存在完整 CIFAR-10 批次文件
- **THEN** 程序立即抛出包含已探测路径清单的明确错误提示，而不静默下载或继续执行

### Requirement: 确定性分层切分与测试集隔离
系统 MUST 使用固定随机种子对官方训练样本进行确定性分层切分，确保不同开发者在不同开发机上获得完全一致的数据划分，并保证官方测试集在整个训练与调参过程中完全隔离。

#### Scenario: 跨开发机一致的分层等比例切分
- **WHEN** 任意开发者加载 `data_batch_1`~`data_batch_5` 共 50,000 张训练图像后
- **THEN** 按统一固定随机种子进行分层抽样，切分出 45,000 张训练样本（10 类每类严格 4,500 张）与 5,000 张验证样本（10 类每类严格 500 张），且不同成员使用相同种子得到的样本索引完全一致

#### Scenario: 官方测试集严格隔离
- **WHEN** 执行模型训练、超参数调整或基于验证集筛选最佳权重时
- **THEN** 来自 `test_batch` 的 10,000 张图像不得参与前向训练或验证集选择逻辑，仅在最终测试评估阶段被加载一次

### Requirement: 跨版本一致的预处理与可开关数据增强
数据加载管道 MUST 使用纯 `numpy` 实现图像格式转换、通道归一化及可配置的训练期随机数据增强，确保在成员本地 `PaddlePaddle 3.x` 与 AI Studio `PaddlePaddle 2.2.2` 环境下预处理行为完全一致。

#### Scenario: 启用训练期数据增强
- **WHEN** 实验配置启用数据增强且读取训练集单张样本时
- **THEN** 对还原后的 `32×32×3` 图像执行四周补零 `RandomCrop(32, padding=4)` 与概率为 `0.5` 的 `RandomHorizontalFlip`，随后转换为 `CHW` 顺序的 `float32` 张量并按 CIFAR-10 通道均值与标准差完成归一化

#### Scenario: 关闭数据增强用于消融或评估
- **WHEN** 实验配置关闭数据增强（如 `exp3c_resnet18_no_aug`）或读取验证集与测试集样本时
- **THEN** 跳过随机裁剪与水平翻转，仅执行确定性的 `[0, 1]` 缩放、CIFAR-10 通道归一化与 `CHW` `float32` 转换
