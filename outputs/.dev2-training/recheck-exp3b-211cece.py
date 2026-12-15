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