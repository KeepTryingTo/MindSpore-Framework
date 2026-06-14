"""
@Author : Keep_Trying_Go
@Major  : Computer Science and Technology
@Hobby  : Computer Vision
@Time   : 2026/5/24-13:50
@CSDN   : https://blog.csdn.net/Keep_Trying_Go?spm=1010.2135.3001.5421
"""


"""
    mindspore.nn 是 MindSpore 的原生标准接口，
    mindspore.mint.nn 是为了方便 PyTorch 用户无痛迁移而推出的“高兼容”接口。

    也就是mindspore.nn中的相关接口功能和mindspore.mint.nn的接口功能是差不多的
    只不过是mindspore.mint.nn的接口名称和Pytorch中的接口名称相同而已
"""

import mindspore
from mindspore import nn as mp_nn
from mindspore.mint import nn as mpm_nn



class NativeNet(mp_nn.Cell):
    def __init__(self):
        super().__init__()
        # 原生接口：使用 Conv2d 和 Dense
        self.conv = mp_nn.Conv2d(
            in_channels=3,
            out_channels=64,
            kernel_size=3,
            pad_mode='pad',  # MindSpore 原生参数命名
            padding=1
        )
        self.relu = mp_nn.ReLU()
        # MindSpore 习惯将全连接层称为 Dense
        self.fc = mp_nn.Dense(64 * 224 * 224, 10)

    def construct(self, x):
        x = self.conv(x)
        x = self.relu(x)
        x = x.view(x.shape, -1) # MindSpore 常用 view 进行展平
        x = self.fc(x)
        return x

class MintNet(mpm_nn.Cell):
    def __init__(self):
        super().__init__()
        # mint 接口：底层会自动映射到昇腾优化的算子，但接口名对齐 PyTorch
        self.conv = mpm_nn.Conv2d(
            in_channels=3,
            out_channels=64,
            kernel_size=3,
            padding=1,
            bias=True,
            dtype=mindspore.float16
        )
        # 在 PyTorch 习惯中，激活函数常在前向传播中用 functional 调用,mint 提供了与 torch.nn.functional 极其相似的接口
        self.relu = mpm_nn.ReLU()

        # PyTorch 习惯将全连接层称为 Linear
        self.fc = mpm_nn.Linear(64 * 224 * 224, 10)

    def construct(self, x):
        x = self.conv(x)
        x = self.relu(x)
        x = x.view(x.shape, -1)
        x = self.fc(x)
        return x