"""Dev-1 模型库自证脚本（对应 tasks.md 2.1）。

校验项：
  1. 三个基线模型 mlp / lenet5 / vgg11_bn：输入 [2,3,32,32] 前向输出 [2,10]、
     反向传播无报错、打印参数总量 / 可训练量；
  2. 对 src/ 下全部 *.py 以 Python 3.7 语法解析（AST feature_version=(3,7)），
     拦截海象运算符 := 、match 语句、仅位置参数 / 等 3.8+ 语法。

说明：`list[int]` / `X | Y` 属于合法语法（运行时才报错），AST 无法拦截，
需依靠编码约定与评审保证；本脚本仅覆盖可被语法层面识别的 3.8+ 特性。

用法：python scripts/verify_models.py
"""

import ast
import glob
import os
import sys

import paddle
import paddle.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import build_model, count_parameters

_results = []  # type: list


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    _results.append((status, name, detail))
    print("[{0}] {1}{2}".format(status, name, ("  -> " + detail) if detail else ""))


def verify_forward_backward():
    class_names = ["mlp", "lenet5", "vgg11_bn"]
    for name in class_names:
        model = build_model(name)
        model.train()
        x = paddle.randn([2, 3, 32, 32])
        logits = model(x)
        shape_ok = tuple(logits.shape) == (2, 10)
        check("{0} 前向输出 [2,10]".format(name), shape_ok,
              "实际 {0}".format(tuple(logits.shape)))

        y = paddle.to_tensor([0, 1], dtype="int64")
        loss = nn.functional.cross_entropy(logits, y)
        loss.backward()
        check("{0} 反向传播成功".format(name), True,
              "loss={0:.4f}".format(float(loss.numpy())))

        total, trainable = count_parameters(model)
        check("{0} 参数量统计".format(name), total > 0 and trainable <= total,
              "total={0:,} trainable={1:,}".format(total, trainable))


def verify_python37_ast():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    py_files = sorted(
        glob.glob(os.path.join(repo_root, "src", "**", "*.py"), recursive=True)
    )
    if not py_files:
        check("找到 src/*.py 源文件", False, "未找到任何源文件")
        return
    bad = []
    for path in py_files:
        with open(path, "rb") as f:
            source = f.read()
        try:
            try:
                ast.parse(source, filename=path, feature_version=(3, 7))
            except TypeError:
                # 旧解释器仅支持 int 形式
                ast.parse(source, filename=path, feature_version=7)
        except SyntaxError as exc:
            bad.append("{0}:{1}: {2}".format(
                os.path.relpath(path, repo_root), exc.lineno, exc.msg))
    check("src/ 全部源码通过 Python 3.7 AST 语法校验", not bad,
          "{0} 个文件检查完毕".format(len(py_files)) if not bad else "; ".join(bad))


def main():
    print("校验基线模型前向 / 反向 / 参数量 ...")
    verify_forward_backward()
    print("校验源码 Python 3.7 语法兼容 ...")
    verify_python37_ast()

    n_fail = sum(1 for r in _results if r[0] == "FAIL")
    print("\n==== 汇总: {0} 项通过, {1} 项失败 ====".format(
        len(_results) - n_fail, n_fail))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
