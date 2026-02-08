import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path

# ========== 核心 SE 模块 ==========
class SELayer(nn.Module):
    """
    Squeeze-and-Excitation Layer (Hu et al., CVPR 2018)
    通过显式建模通道间依赖关系实现特征重标定
    
    参数:
        channel: 输入通道数
        reduction: 降维比例 (默认16，符合原论文)
        use_maxpool: 是否使用全局最大池化辅助 (可选增强)
    """
    def __init__(self, channel, reduction=16, use_maxpool=False):
        super(SELayer, self).__init__()
        self.use_maxpool = use_maxpool
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        if use_maxpool:
            self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # Excitation: 降维 -> ReLU -> 升维 -> Sigmoid
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        
        # Squeeze: 全局平均池化 (可选+最大池化)
        y_avg = self.avg_pool(x).view(b, c)
        if self.use_maxpool:
            y_max = self.max_pool(x).view(b, c)
            y = y_avg + y_max  # 融合两种池化
        else:
            y = y_avg
        
        # Excitation: 学习通道权重
        y = self.fc(y).view(b, c, 1, 1)
        
        # Scale: 通道重标定
        return x * y.expand_as(x)

# ========== 示例：集成 SE 的 ResNet Bottleneck ==========
class SEBottleneck(nn.Module):
    """
    ResNet Bottleneck with integrated SE block
    结构: 1x1 -> 3x3 -> 1x1 + SE + 残差连接
    """
    def __init__(self, in_channels, mid_channels, out_channels, stride=1, reduction=16):
        super(SEBottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, 
                             stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.se = SELayer(out_channels, reduction=reduction)
        
        # 残差连接适配
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        out = self.se(out)  # SE 重标定
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        return self.relu(out)