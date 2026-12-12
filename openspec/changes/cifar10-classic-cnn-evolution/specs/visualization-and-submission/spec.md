## ADDED Requirements

### Requirement: 真实日志驱动的多维度对比与诊断可视化
可视化模块 MUST 仅基于 `outputs/` 中已落盘的真实实验日志数据生成报告所需图表，严禁在部分实验尚未交付时填充估算或虚构数值。

#### Scenario: 生成全组对比图表与主力模型诊断图
- **WHEN** `Dev-3` 在收集到已完成实验的真实 `metrics.json` 与 `summary.csv` 后运行可视化脚本时
- **THEN** 在 `outputs/figures/` 生成高分辨率图像，包含：多实验组 Train/Val Loss 与 Accuracy 收敛对比曲线、各模型“测试集准确率 vs 参数量”效率对比图、主力模型（`exp3b_resnet18_cifar`）10×10 混淆矩阵热力图，以及若干典型高置信度误判样本可视化拼图（标注真实类别与预测类别）

#### Scenario: 仅部分成员完成实验时的安全跳过与提示
- **WHEN** 仅完成了部分开发者的实验日志（如仅 `Dev-1` 完成了 `exp0`~`exp2`）而调用对比可视化脚本时
- **THEN** 图表仅绘制当前已存在合法日志的实验组，并对尚未交付日志的实验给出清晰提示，不生成任何假数据点

### Requirement: AI Studio 兼容提交 Notebook 交付
系统 MUST 提供一份自包含的 Jupyter Notebook（`.ipynb`），由 `Dev-3` 负责校验并确保可在百度飞桨 AI Studio 的 `Python 3.7` 与 `PaddlePaddle 2.2.2` 环境中按单元格顺序直接运行和提交。

#### Scenario: AI Studio 平台兼容验证
- **WHEN** 将生成的 Notebook 上传至 AI Studio 项目 `10946326` 并在默认 `Python 3.7 + PaddlePaddle 2.2.2` 环境（含免费 CPU 环境）按顺序执行单元格时
- **THEN** Notebook 能自动从 `/home/aistudio/data/cifar-10-python.tar.gz` 解压读取数据，完成模型定义、轻量训练演示或加载已有权重执行完整测试集评估与图表展示，全流程无语法或 API 兼容报错

### Requirement: 面向五人协作的四板块实验报告素材整理
项目 MUST 输出一份与真实运行日志严格绑定的结构化实验报告素材文档，明确支持 `Writer-1` 与 `Writer-2` 按分工完成四板块撰写并如实记录 5 名团队成员的贡献。

#### Scenario: 报告素材结构完整性与五人分工记录
- **WHEN** 报告组结合开发组交付的真实日志与图表整理 `docs/实验报告素材.md` 时
- **THEN** 文档包含「一、问题建模」（`Writer-1`）、「二、方法描述」（`Writer-1`）、「三、实验结果分析」（`Writer-2`）及「四、贡献与分工」（`Writer-2` 汇总 `Dev-1`/`Dev-2`/`Dev-3`/`Writer-1`/`Writer-2` 真实分工）4 个完整板块，且所有实验数值严格溯源至 `outputs/summary.csv` 与 `metrics.json`
