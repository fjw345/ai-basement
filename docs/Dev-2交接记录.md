# Dev-2 交接记录

## 正式结果与报告引用

正式数据来自提交 `211cece`。交接分支为 `origin/Dev-2`。已核对汇总表与七份 `outputs/<exp_name>/metrics.json`，表中七组实验均为 `smoke_test=False`。基线三组来源于 Dev-1 的 `0b4b2f5`，其余四组来源于 Dev-2 的正式训练。[正式汇总](../outputs/summary.csv)

- **Writer-1** 可按结构及超参数表核对方法描述。四组使用交叉熵、带动量 SGD 和余弦退火。参数效率图如使用 `trainable_params`，标注“可训练参数量”。`total_params` 在本机统计中含 BatchNorm 的均值和方差状态。[结构与超参数表](Dev-2实施计划.md)
- **Writer-2** 可引用 `exp3b` 对 `exp3c` 的单次固定种子增强对照（测试准确率 94.76% 与 88.33%，相差 6.43 个百分点）。`exp3a` 对 `exp3b` 涉及首层、轮数及调度周期差异。`exp4` 对 `exp3b` 涉及权重衰减差异。请按各自预设描述这两项比较。
- **Dev-3** 可从正式日志的 `training.history` 绘制收敛曲线，并用 `exp3b` 日志中的 `test.confusion_matrix` 和 `test.misclassified_samples` 绘制诊断图。混淆矩阵行是真实类别，列是预测类别，错分索引从 0 开始，对应按原顺序读取的官方 `test_batch`。类别顺序与 `src/config.py` 中的 `CLASS_NAMES` 一致。[exp3b 正式日志](../outputs/exp3b_resnet18_cifar/metrics.json)

已逐一核对 `exp3b` 的 24 条高置信度错分记录，真实标签均与对应的 `test_batch` 索引一致。最大的两个非对角项为猫误判为狗 65 张、狗误判为猫 51 张。[混淆矩阵与错分样例](../outputs/exp3b_resnet18_cifar/metrics.json)

## 联调证据

2026-12-15 在正式结果提交 `211cece` 上复跑七组 GPU 冒烟。环境为 Windows、Python 3.11.18、PaddlePaddle GPU 3.3.1、RTX 4060 Laptop GPU（`gpu:0`）。

```powershell
python run_experiments.py --exp all --smoke-test --output-dir outputs/.dev2-training/smoke-211cece --num-workers 0
```

`exp0`、`exp1`、`exp2`、`exp3a`、`exp3b`、`exp3c`、`exp4` 均成功执行一轮训练及验证，保存最佳权重，完成 10,000 张测试图的评估。七份 `metrics.json` 与独立汇总逐一匹配，均为 `smoke_test=True`。命令退出码为 0，正式输出与 `211cece` 一致。原始冒烟日志留存在本机的 `outputs/.dev2-training/smoke-211cece/`，供 Dev-3 验收 `3.4` 时核对。

## exp3b 权重与复评

最佳权重来自第 99 轮，构建模型时使用 `resnet18_cifar`。文件相对路径为 `outputs/exp3b_resnet18_cifar/best_model.pdparams`。通过团队文件渠道接收后先核对 SHA-256，再从课程仓库根目录执行评估。AI Studio 端由 Dev-3 将相同模型及预处理流程纳入自包含 Notebook，并留存平台运行记录。

本机生成的 `outputs/dev2-handoff-211cece.zip` 包含该权重、SHA-256 校验清单和八份正式数据文件，已验证压缩包完整性和内容一致性，待通过团队渠道发送。

```text
2044a5b2bb44470d521d135fef980a8942953cdaf31372d2e4fb4dceda27e962
```

本机 Windows 的 PaddlePaddle 3.3.1 已通过 CPU 和 GPU 两次完整复评。两次均评估 10,000 张测试图，准确率为 94.76%，与正式日志一致。GPU 复评的测试损失为 0.207214（保留六位小数）。下方片段已通过 Python 3.7 AST 检查，AI Studio 上的 PaddlePaddle 2.2.2 实跑待验收。

```python
from hashlib import sha256
from pathlib import Path

import paddle

from src.dataset import CIFAR10Dataset, load_cifar10
from src.engine import evaluate_loader
from src.models import build_model

checkpoint = Path("outputs/exp3b_resnet18_cifar/best_model.pdparams")
expected_hash = "2044a5b2bb44470d521d135fef980a8942953cdaf31372d2e4fb4dceda27e962"
if sha256(checkpoint.read_bytes()).hexdigest() != expected_hash:
    raise ValueError("exp3b 权重 SHA-256 不匹配")

paddle.set_device("cpu")
model = build_model("resnet18_cifar")
state = paddle.load(str(checkpoint))
expected = model.state_dict()
if state.keys() != expected.keys():
    raise ValueError("exp3b 权重状态字典键不匹配")
for name, tensor in expected.items():
    if list(state[name].shape) != list(tensor.shape):
        raise ValueError("exp3b 权重张量形状不匹配: " + name)
model.set_state_dict(state)

_, _, (images, labels) = load_cifar10()
loader = paddle.io.DataLoader(
    CIFAR10Dataset(images, labels, augment=False),
    batch_size=128, shuffle=False, drop_last=False, num_workers=0,
)
result = evaluate_loader(model, loader, paddle.nn.CrossEntropyLoss())
print("paddle", paddle.__version__, "device", paddle.device.get_device())
print("samples", result["num_samples"], "accuracy", result["acc"], "loss", result["loss"])
```

Dev-3 待确认团队分支的 `3.4`，并提供正式图表与 AI Studio 的验证记录。Writer-1 待确认方法文案，Writer-2 待核对报告中的指标和图表。
