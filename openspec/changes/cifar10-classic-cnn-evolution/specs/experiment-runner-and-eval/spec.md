## ADDED Requirements

### Requirement: 固定随机种子与方案 A 分组实验调度
实验引擎 MUST 支持固定全局随机种子以保证跨成员实验可复现，并集中管理方案 A 的 7 组对比与消融实验配置，支持不同开发者按组并行运行与全链路冒烟测试。

#### Scenario: 全局确定性种子与环境元数据记录
- **WHEN** 任意开发者启动某一组实验训练前
- **THEN** 系统使用配置中的统一随机种子同时初始化 `random`、`numpy.random` 与 `paddle.seed`，并在实验元数据日志中记录随机种子、执行设备与 PaddlePaddle 版本信息

#### Scenario: 支持按组独立运行、全量运行与冒烟测试
- **WHEN** 开发者通过命令行参数指定运行单组或多组实验（如 `Dev-1` 运行 `exp0_mlp`/`exp1_lenet5`/`exp2_vgg11_bn`，`Dev-2` 运行 `exp3a`~`exp4`），或指定 `--exp all`、`--smoke-test` 时
- **THEN** 调度器按约定执行对应实验；在 `--smoke-test` 模式下每组实验仅执行 1 个 epoch 与完整验证/测试评估链路，以在联调阶段快速验证全组代码端到端无报错

### Requirement: 基于验证集的最佳权重保存与工作区输出约束
训练引擎 MUST 按轮次记录训练与验证指标，仅依据验证集表现更新最佳权重，并将所有产物统一保存至项目工作区 `outputs/` 目录内。

#### Scenario: 训练过程追踪与最佳权重更新
- **WHEN** 每个训练 epoch 结束并在 5,000 张验证集上完成评估后
- **THEN** 系统记录当前 epoch 的训练 Loss、训练 Accuracy、验证 Loss、验证 Accuracy 与学习率；仅当验证集 Accuracy 高于历史最优值时覆盖保存 `best_model.pdparams`

#### Scenario: 工作区统一落盘防止占用开发机系统盘
- **WHEN** 程序在团队成员本地开发机或 AI Studio 平台保存模型权重、每轮日志及评估文件时
- **THEN** 所有文件统一写入工作区下的 `outputs/<exp_name>/`（AI Studio 下位于 `/home/aistudio/work/outputs/`），严禁向系统盘临时目录写入大体积中间文件

### Requirement: 多维度测试集评估与跨机结果自动聚合
评估模块 MUST 加载最佳验证权重在官方测试集上执行全量推理，输出结构化真实指标日志，并支持将不同开发者分别产出的独立实验日志自动聚合为全局对比表。

#### Scenario: 完整测试集评估指标落盘
- **WHEN** 单组实验训练完成或单独触发评估流程时
- **THEN** 程序加载该实验的 `best_model.pdparams`，在 10,000 张 `test_batch` 上计算整体 Test Accuracy、10 个类别各自的 Precision / Recall / F1-score / 类别准确率、10×10 混淆矩阵、总参数量与训练耗时，并将真实数值写入 `outputs/<exp_name>/metrics.json`

#### Scenario: 跨开发机独立日志自动聚合为汇总表
- **WHEN** 任一实验评估结束或显式运行汇总刷新命令时
- **THEN** 系统自动扫描 `outputs/*/metrics.json` 并重新生成统一的 `outputs/summary.csv`，便于 `Dev-3` 绘图与 `Writer-2` 直接引用全组实验对比结果
