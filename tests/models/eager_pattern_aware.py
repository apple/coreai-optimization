# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLUConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3)
        self.bn = nn.BatchNorm2d(8)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(8, 8, 3)

    def forward(self, x):
        return self.conv2(self.relu(self.bn(self.conv(x))))


class NarrowConvBNReLUConv(nn.Module):
    """``ConvBNReLUConv`` with 4 channels."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3)
        self.bn = nn.BatchNorm2d(4)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(4, 4, 3)

    def forward(self, x):
        return self.conv2(self.relu(self.bn(self.conv(x))))


class TwoLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(8, 8)
        self.l2 = nn.Linear(8, 8)

    def forward(self, x):
        return self.l2(self.l1(x))


class LinearFanOut(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(8, 8)
        self.l2 = nn.Linear(8, 8)
        self.l3 = nn.Linear(8, 8)

    def forward(self, x):
        y = self.l1(x)
        return self.l2(y) + self.l3(y)


class LinearFanOutMul(nn.Module):
    """``LinearFanOut`` that multiplies the branches instead of adding them."""

    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(8, 8)
        self.l2 = nn.Linear(8, 8)
        self.l3 = nn.Linear(8, 8)

    def forward(self, x):
        y = self.l1(x)
        return self.l2(y) * self.l3(y)


class ResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(4, 4, 3, padding=1)
        self.bn = nn.BatchNorm2d(4)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(4, 4, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(4)
        self.relu2 = nn.ReLU()

    def forward(self, x):
        skip = self.conv(x)
        out = self.bn2(self.conv2(self.relu(self.bn(skip))))
        return self.relu2(out + skip)


class FunctionalReLUs(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3)
        self.conv2 = nn.Conv2d(4, 4, 3)

    def forward(self, x):
        return F.relu(self.conv2(F.relu(self.conv(x))))


class ConvInplaceReLUConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(4, 4, 3)

    def forward(self, x):
        return self.conv2(self.relu(self.conv(x)))


class LinearGELU(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8)
        self.gelu = nn.GELU()
        self.out = nn.Linear(8, 4)

    def forward(self, x):
        return self.out(self.gelu(self.linear(x)))


class MatMulReLU(nn.Module):
    def forward(self, x, y):
        return torch.relu(x @ y)


class InplaceAddReLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8)

    def forward(self, x, y):
        out = self.linear(x)
        out += y
        return F.relu(out)


class ConvHardswishConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3)
        self.act = nn.Hardswish()
        self.conv2 = nn.Conv2d(4, 4, 3)

    def forward(self, x):
        return self.conv2(self.act(self.conv(x)))


class BasicBlock(nn.Module):
    """torchvision-style block: one in-place ReLU module is called twice."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(4, 4, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(4)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(4, 4, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(4)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += x
        return self.relu(out)


class TwoBasicBlocks(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = BasicBlock()
        self.block2 = BasicBlock()

    def forward(self, x):
        return self.block2(self.block1(x))


class PoolCatHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3)
        self.fc = nn.Linear(8 * 3 * 3, 4)

    def forward(self, x):
        y = F.relu(self.conv(x))
        z = torch.cat([F.max_pool2d(y, 2), F.avg_pool2d(y, 2)], dim=1)
        return self.fc(torch.flatten(z, 1))


class ReusedReLU(nn.Module):
    """One ReLU module is called after both convolutions."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3)
        self.conv2 = nn.Conv2d(4, 4, 3)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.conv2(self.relu(self.conv(x))))


class ScaledReusedReLU(nn.Module):
    """One ReLU module is called after both linears; the second call sees a scaled range."""

    def __init__(self):
        super().__init__()
        self.a = nn.Linear(8, 8)
        self.b = nn.Linear(8, 8)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.b(self.relu(self.a(x))) * 4)


class AliasedLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.p1 = nn.Linear(8, 4)
        self.p2 = nn.Linear(8, 4)
        self.l = nn.Linear(4, 4)
        self.l1 = self.l

    def forward(self, x):
        return self.l(self.p1(x)) + self.l1(self.p2(x))


class ScaledAliasedLinear(nn.Module):
    """``AliasedLinear`` whose second call sees a scaled range."""

    def __init__(self):
        super().__init__()
        self.p1 = nn.Linear(8, 4)
        self.p2 = nn.Linear(8, 4)
        self.l = nn.Linear(4, 4)
        self.l1 = self.l

    def forward(self, x):
        return self.l(self.p1(x)) + self.l1(self.p2(x) * 4)
