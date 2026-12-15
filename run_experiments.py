"""方案 A 实验调度与结果汇总命令行入口（Dev-3 主责）。

用法示例：
  - 运行单组实验：python run_experiments.py --exp exp0_mlp
  - 运行多组实验：python run_experiments.py --exp exp0_mlp,exp1_lenet5,exp2_vgg11_bn
  - 1-epoch 全链路冒烟测试：python run_experiments.py --exp all --smoke-test
  - 仅聚合已有 outputs/*/metrics.json：python run_experiments.py --summarize-only

兼容约束：仅使用 Python 3.7 语法与 PaddlePaddle 2.2.2 / 3.x 通用接口。
"""

import argparse
import os
import sys

from typing import Any, Dict, List

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src import config
from src.dataset import load_cifar10
from src.engine import run_experiment, summarize_experiments


def parse_exp_names(exp_arg):
    # type: (str) -> List[str]
    """解析 --exp 参数（支持 all、单个实验名或逗号分隔列表）并校验合法性。"""
    raw = (exp_arg or "all").strip()
    if raw.lower() == "all":
        return list(config.EXPERIMENTS.keys())

    names = [item.strip() for item in raw.split(",") if item.strip()]
    if not names:
        raise ValueError("--exp 参数不能为空。可选实验：{0}".format(
            ", ".join(config.EXPERIMENTS.keys())
        ))

    unknown = [name for name in names if name not in config.EXPERIMENTS]
    if unknown:
        raise ValueError(
            "未知实验标识: {0}。当前可选实验：{1}".format(
                ", ".join(unknown),
                ", ".join(config.EXPERIMENTS.keys()),
            )
        )
    return names


def print_summary_table(summary_path, rows):
    # type: (str, List[Dict[str, Any]]) -> None
    """向控制台打印当前已聚合的实验对比表。"""
    print("\n---- 汇总表已更新: {0} (共 {1} 组) ----".format(summary_path, len(rows)))
    if not rows:
        print("  (当前 outputs/ 下尚无有效的 metrics.json 日志)")
        return

    header = "{:<30s} {:<24s} {:>6s} {:>10s} {:>8s} {:>8s} {:>8s} {:>7s}".format(
        "exp_name", "model_name", "epochs", "params", "val_acc", "test_acc", "macro_f1", "smoke"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        params_val = row.get("total_params", "")
        params_str = "{0:,}".format(int(params_val)) if params_val != "" else "-"
        val_acc = row.get("best_val_acc", "")
        test_acc = row.get("test_acc", "")
        macro_f1 = row.get("macro_f1", "")
        val_str = "{0:.4f}".format(float(val_acc)) if val_acc != "" else "-"
        test_str = "{0:.4f}".format(float(test_acc)) if test_acc != "" else "-"
        f1_str = "{0:.4f}".format(float(macro_f1)) if macro_f1 != "" else "-"
        print(
            "{:<30s} {:<24s} {:>6s} {:>10s} {:>8s} {:>8s} {:>8s} {:>7s}".format(
                str(row.get("exp_name", "")),
                str(row.get("model_name", "")),
                str(row.get("epochs", "")),
                params_str,
                val_str,
                test_str,
                f1_str,
                str(row.get("smoke_test", "")),
            )
        )


def build_arg_parser():
    # type: () -> argparse.ArgumentParser
    parser = argparse.ArgumentParser(
        description="CIFAR-10 方案 A 对比与消融实验调度器 (Dev-3)"
    )
    parser.add_argument(
        "--exp",
        type=str,
        default="all",
        help="要运行的实验名称（单个、逗号分隔列表或 all，默认 all）",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="覆盖预设训练轮数（若同时指定 --smoke-test，则强制为 1 epoch）",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="启用 1-epoch 端到端冒烟测试（完整走通训练、验证保存、测试评估与日志落盘）",
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="仅扫描 outputs/*/metrics.json 并重新生成 outputs/summary.csv",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="显式指定已解压的 CIFAR-10 数据目录（默认按 config 自动探测）",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="显式指定实验输出根目录（默认项目工作区 outputs/）",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Paddle DataLoader 的工作进程数（Windows 建议保持 0）",
    )
    return parser


def main():
    # type: () -> int
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.summarize_only:
        summary_path, rows = summarize_experiments(output_dir=args.output_dir)
        print_summary_table(summary_path, rows)
        return 0

    try:
        exp_names = parse_exp_names(args.exp)
    except ValueError as exc:
        print("[ERROR] {0}".format(exc), file=sys.stderr)
        return 2

    if args.epochs is not None and args.epochs <= 0:
        print("[ERROR] --epochs 必须为正整数，当前传入: {0}".format(args.epochs), file=sys.stderr)
        return 2

    print("即将调度实验 ({0} 组): {1}".format(len(exp_names), ", ".join(exp_names)))
    if args.smoke_test:
        print("当前模式: --smoke-test (每组强制 1 epoch，用于全链路验证)")
    elif args.epochs is not None:
        print("当前模式: --epochs {0} (覆盖预设轮数)".format(args.epochs))

    # 多组实验共享同一份内存中的确定性切分数据，避免重复磁盘反序列化
    datasets = load_cifar10(data_dir=args.data_dir)

    succeeded = []  # type: List[str]
    failed = []     # type: List[str]

    for exp_name in exp_names:
        exp_cfg = config.EXPERIMENTS[exp_name]
        try:
            run_experiment(
                exp_name=exp_name,
                exp_cfg=exp_cfg,
                datasets=datasets,
                epochs_override=args.epochs,
                smoke_test=bool(args.smoke_test),
                num_workers=int(args.num_workers),
                data_dir=args.data_dir,
                output_dir=args.output_dir,
            )
            succeeded.append(exp_name)
        except NotImplementedError as exc:
            print("\n[SKIP/UNIMPLEMENTED] 实验 '{0}' 暂不可运行: {1}".format(exp_name, exc))
            failed.append("{0} (模型未实现，待对应开发者合入)".format(exp_name))
        except Exception as exc:
            print("\n[FAILED] 实验 '{0}' 执行失败: {1}".format(exp_name, exc), file=sys.stderr)
            failed.append("{0} ({1})".format(exp_name, exc))

        # 每完成一组即刷新一次汇总，保证中断后已有结果仍可溯源
        summary_path, rows = summarize_experiments(output_dir=args.output_dir)

    if not exp_names:
        summary_path, rows = summarize_experiments(output_dir=args.output_dir)

    print_summary_table(summary_path, rows)

    print("\n==== 实验调度结束 ====")
    print("成功 ({0}): {1}".format(len(succeeded), ", ".join(succeeded) if succeeded else "无"))
    if failed:
        print("未完成/失败 ({0}): {1}".format(len(failed), "; ".join(failed)))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
