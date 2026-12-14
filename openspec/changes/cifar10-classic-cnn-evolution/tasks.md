## 1. 工程基建、跨环境数据管道与报告前置起草（阶段 1 并行）

- [x] 1.1 [Dev-1] 创建 `src/`、`notebooks/`、`docs/` 与 `outputs/` 目录结构，并在 `.gitignore` 补充忽略 `outputs/` 下大体积权重文件（`*.pdparams`）及临时产物的规则
- [x] 1.2 [Dev-1] 实现 `src/config.py`，集中管理全局随机种子、团队本地/AI Studio 跨平台数据与输出路径探测逻辑、类别名称映射及方案 A 七组实验预设字典
- [x] 1.3 [Dev-1] 实现 `src/dataset.py`，支持 `cifar-10-batches-py/` 反序列化、AI Studio `/home/aistudio/data/cifar-10-python.tar.gz` 按需解压至 `/home/aistudio/work`、确定性分层切分（45,000 训练 / 5,000 验证 / 10,000 隔离测试）与纯 NumPy 可开关数据增强
- [x] 1.4 [Dev-1] 编写并运行数据管道验证脚本，校验分层切分各类别数量均衡（4,500/500/1,000）、关闭/开启增强输出形状与数值范围正常
- [ ] 1.5 [Writer-1] 与开发组确认选题边界后，并行起草 `docs/实验报告素材.md` 中「一、问题建模」与「二、方法描述」框架（CIFAR-10 任务定义、划分策略与增强原理）

## 2. 方案 A 模型库并行实现与文码对齐（阶段 2 并行）

- [x] 2.1 [Dev-1] 实现基线与纯卷积模型组：`MLP`（`3072→512→256→10` 含 BN/Dropout）、3 通道 `32×32` 适配版 `LeNet-5` 与 `VGG-11 (BN)`（5 组 `3×3` 卷积块 + 全局平均池化分类头）
- [ ] 2.2 [Dev-2] 实现核心改进与密集连接模型组：`ResNet-18` 双首层变体（`resnet18_imagenet_stem` 与 `resnet18_cifar`）、`DenseNet-BC (L=40, k=12)` 轻量适配结构，以及统一模型构建工厂 `build_model()` 与参数统计 `count_parameters()`
- [ ] 2.3 [Dev-2] 运行模型库联合校验，验证全部 6 种模型配置输入 `[2, 3, 32, 32]` 均输出 `[2, 10]`、正常反向传播且通过 `Python 3.7` AST 语法兼容性检查
- [ ] 2.4 [Writer-1] 根据终版模型结构与 `src/config.py` 参数统计输出，与 `Dev-1`、`Dev-2` 核对并补全「二、方法描述」中的 5 类网络演进对比表与超参数配置表（M1 文码对齐里程碑）

## 3. 训练评估引擎与全组冒烟联调（阶段 3）

- [x] 3.1 [Dev-3] 实现 `src/engine.py`，封装随机种子固定、跨版本兼容标量提取、训练/验证单轮循环、基于验证集最佳 Accuracy 覆盖保存 `best_model.pdparams` 及结构化 `metrics.json` 落盘（含设备与版本元数据）
- [x] 3.2 [Dev-3] 在 `src/engine.py` 中实现测试集全量评估与汇总聚合逻辑，计算整体 Test Accuracy、10 个类别各自的 Precision / Recall / F1 / 类别准确率、10×10 混淆矩阵与高置信度错分样例，并支持扫描 `outputs/*/metrics.json` 自动生成 `outputs/summary.csv`
- [x] 3.3 [Dev-3] 实现 `run_experiments.py` 命令行入口，支持 `--exp <name|all>`、`--epochs` 覆盖、`--smoke-test`（1-epoch 端到端链路测试）与 `--summarize-only` 汇总刷新
- [ ] 3.4 [Dev-3] 在本地 GPU 环境（`.venv`）执行 `run_experiments.py --exp all --smoke-test`，验证 7 组实验的训练、验证保存、测试评估、`metrics.json` 与 `summary.csv` 链路全通

## 4. 方案 A 全量对比与消融实验分组执行（阶段 4 并行）

- [x] 4.1 [Dev-1] 运行基线与纯卷积对照组 `exp0_mlp`（40 epochs）、`exp1_lenet5`（40 epochs）与 `exp2_vgg11_bn`（80 epochs），核验 `outputs/exp0_mlp/`、`outputs/exp1_lenet5/` 与 `outputs/exp2_vgg11_bn/` 真实指标日志与权重落盘
- [ ] 4.2 [Dev-2] 运行 ResNet 双首层对照组与主力增强消融组 `exp3a_resnet18_imagenet_stem`（80 epochs）、`exp3b_resnet18_cifar`（100 epochs）与 `exp3c_resnet18_no_aug`（100 epochs），核验各自真实日志与测试评估结果
- [ ] 4.3 [Dev-2] 运行轻量密集网络进阶组 `exp4_densenet_cifar`（100 epochs），并与 `Dev-1` 产物汇合刷新 `outputs/summary.csv`，核验全部 7 组真实测试结果完整无缺（M2 数据冻结点）

## 5. 多维度可视化与实验结果分析（阶段 5 交接与并行）

- [ ] 5.1 [Dev-3] 实现 `src/visualize.py`，配置无头 `Agg` 后端与中文字体回退策略，确保在部分实验缺失时安全跳过且严禁填充占位数据
- [ ] 5.2 [Dev-3] 基于 7 组真实运行日志生成 `outputs/figures/` 全套报告图表（训练/验证 Loss 与 Accuracy 收敛曲线、测试准确率-参数量散点图、主力模型 `exp3b_resnet18_cifar` 10×10 混淆矩阵热力图与典型高置信度误判样本拼图）并交付报告组
- [ ] 5.3 [Writer-2] 严格引用 `outputs/summary.csv`、各实验 `metrics.json` 与 `outputs/figures/` 图表，撰写 `docs/实验报告素材.md` 中「三、实验结果分析」（架构演进对比、参数效率、小图首层改造与增强消融分析、易混类别与错分诊断）

## 6. 平台提交交付与五人协作报告终审（阶段 6）

- [ ] 6.1 [Dev-3] 编写构建脚本或组装自包含的 AI Studio 提交版 Notebook `notebooks/cifar10_classic_cnn_aistudio.ipynb`（含 `/home/aistudio/data` 自动解压、模型定义与评估/演示流程），完成 `Python 3.7` AST 语法校验并在 AI Studio 平台验证跑通后准备提交
- [ ] 6.2 [Writer-2] 汇总整理 `docs/实验报告素材.md` 中的「四、贡献与分工」，明确列出 `Dev-1`、`Dev-2`、`Dev-3`、`Writer-1`、`Writer-2` 五名成员的实际任务贡献与署名占位
- [ ] 6.3 [全员] 联合交叉审校代码可运行性（AI Studio 提交状态）与实验报告全文（指标溯源、助教邮箱与 5 人组队要求核对），完成最终双交付物投递
