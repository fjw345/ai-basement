"""Dev-2 深层模型校验：形状、反向传播、参数统计与 Python 3.7 语法。"""

import ast
import glob
import os
import sys

import paddle
import paddle.nn as nn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from src.models import build_model, count_parameters


MODEL_NAMES = [
    "mlp",
    "lenet5",
    "vgg11_bn",
    "resnet18_imagenet_stem",
    "resnet18_cifar",
    "densenet_cifar",
]


def verify_forward_backward():
    for name in MODEL_NAMES:
        model = build_model(name)
        model.train()
        logits = model(paddle.randn([2, 3, 32, 32]))
        if tuple(logits.shape) != (2, 10):
            raise AssertionError(
                "{0} 输出形状错误：{1}".format(name, tuple(logits.shape))
            )

        labels = paddle.to_tensor([0, 1], dtype="int64")
        loss = nn.functional.cross_entropy(logits, labels)
        loss.backward()

        total, trainable = count_parameters(model)
        if total <= 0 or trainable <= 0 or trainable > total:
            raise AssertionError(
                "{0} 参数统计异常：total={1}, trainable={2}".format(
                    name, total, trainable
                )
            )
        print(
            "[PASS] {0}: shape={1}, loss={2:.4f}, total={3:,}, trainable={4:,}".format(
                name,
                tuple(logits.shape),
                float(loss.numpy()),
                total,
                trainable,
            )
        )


def verify_python37_ast():
    py_files = sorted(
        glob.glob(os.path.join(REPO_ROOT, "src", "**", "*.py"), recursive=True)
    )
    py_files.append(os.path.abspath(__file__))
    for path in py_files:
        with open(path, "rb") as source_file:
            source = source_file.read()
        try:
            ast.parse(source, filename=path, feature_version=(3, 7))
        except TypeError:
            ast.parse(source, filename=path, feature_version=7)
    print("[PASS] Python 3.7 AST：检查 {0} 个文件".format(len(py_files)))


def main():
    verify_python37_ast()
    verify_forward_backward()


if __name__ == "__main__":
    main()
