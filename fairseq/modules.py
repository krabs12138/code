# 简化版 fairseq.modules，只实现 BrepMFR 用到的三个类

import random
import torch
from torch import nn


class FairseqDropout(nn.Module):
    """
    轻量版 FairseqDropout：
    实际上就是包装了一层 nn.Dropout，忽略 fairseq 里的额外参数和 onnx 逻辑。
    """
    def __init__(self, p: float = 0.0, module_name: str = "", inplace: bool = False):
        super().__init__()
        self.p = float(p)
        self.dropout = nn.Dropout(p=self.p, inplace=inplace)

    def forward(self, x, *args, **kwargs):
        if not self.training or self.p <= 0.0:
            return x
        return self.dropout(x)


class LayerDropModuleList(nn.ModuleList):
    """
    轻量版 LayerDropModuleList：
    训练时按概率 p 随机跳过一些 layer；eval 模式下不过滤。
    """
    def __init__(self, p: float = 0.0, modules=None):
        modules = [] if modules is None else list(modules)
        super().__init__(modules)
        self.p = float(p)

    def __iter__(self):
        if self.training and self.p > 0.0:
            for m in super().__iter__():
                if random.random() > self.p:
                    yield m
        else:
            yield from super().__iter__()


class LayerNorm(nn.LayerNorm):
    """
    轻量版 LayerNorm：
    直接继承 nn.LayerNorm，忽略 fairseq 特有的参数。
    """
    def __init__(
        self,
        normalized_shape,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        **kwargs,
    ):
        super().__init__(normalized_shape, eps=eps, elementwise_affine=elementwise_affine)

def quant_noise(x, p=0.0, block_size=8):
    """
    简化版 quant_noise: 不执行任何 noise，直接 return x。
    BrepMFR 中不会依赖其真实行为，因此可以安全替代。
    """
    return x
