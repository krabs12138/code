import torch
import torch.nn.functional as F


def softmax(x, dim: int, **kwargs):
    return F.softmax(x, dim=dim)


def log_softmax(x, dim: int, **kwargs):
    return F.log_softmax(x, dim=dim)


def get_activation_fn(activation: str):
    """
    简化版：只支持 BrepMFR 可能用到的激活函数，
    其他名字直接抛错方便我们发现。
    """
    act = activation.lower()
    if act in ("relu",):
        return F.relu
    if act in ("gelu",):
        return F.gelu
    if act in ("swish", "silu"):
        return F.silu
    raise RuntimeError(f"Unsupported activation function: {activation}")
