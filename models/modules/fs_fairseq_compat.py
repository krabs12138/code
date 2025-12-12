# 简化版 fairseq.modules 兼容层
# 只实现 BrepMFR 用到的三个类：FairseqDropout, LayerDropModuleList, LayerNorm

import random
import torch
from torch import nn


class FairseqDropout(nn.Module):
    """
    轻量版 FairseqDropout：
    实际上就是包装了一层 nn.Dropout，忽略一些 fairseq 特有的行为。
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
    训练时，以概率 p 随机“跳过”某些层；推理时正常遍历所有层。
    """
    def __init__(self, p: float = 0.0, modules=None):
        modules = [] if modules is None else list(modules)
        super().__init__(modules)
        self.p = float(p)

    def __iter__(self):
        # 训练时按 layerdrop 机制随机丢弃部分 layer
        if self.training and self.p > 0.0:
            for m in super().__iter__():
                if random.random() > self.p:
                    yield m
        else:
            # eval 模式下不丢
            yield from super().__iter__()


class LayerNorm(nn.LayerNorm):
    """
    简化版 LayerNorm：
    直接继承 PyTorch 的 nn.LayerNorm，忽略 fairseq 的额外参数。
    """
    def __init__(
        self,
        normalized_shape,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        **kwargs,
    ):
        # 忽略 export、bias、device 等 fairseq 里额外的参数
        super().__init__(normalized_shape, eps=eps, elementwise_affine=elementwise_affine)
