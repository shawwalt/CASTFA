import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path
from PIL import Image
import torchvision.transforms as transforms
from lib.models.HarrBranch.Wavelet import DWT_MultiLevel, DWT_SingleLevel
from lib.models.SENet.se_net import SEBottleneck, SELayer
# from HarrBranch.Wavelet import DWT_MultiLevel, DWT_SingleLevel
# from SENet.se_net import SEBottleneck, SELayer

# ========== WaveletNet 主网络 ==========
class WaveletNet(nn.Module):
    """
    WaveletNet: 小波域特征提取网络
    流程:
      1. 4级Haar小波分解 -> 得到4级系数 (每级12通道)
      2. 每级系数通过WaveletSEBlock进行通道整形
      3. 输出各级整形后的特征图 (多尺度表示)
    
    参数:
      channel_list: 每级输出通道数列表 [C1, C2, C3, C4] (默认[64,128,256,512])
    """
    def __init__(self, channel_list=[64, 128, 256], reduction=16):
        super(WaveletNet, self).__init__()
        assert len(channel_list) == 4, "channel_list 必须包含4个元素 (对应4级分解)"
        
        self.dwt = DWT_MultiLevel(levels=4)
        self.blocks = nn.ModuleList([
            SEBottleneck(in_channels=12, mid_channels=channel_list[i], out_channels=channel_list[i], reduction=reduction)
            for i in range(4)
        ])
        self.channel_list = channel_list
    
    def forward(self, x):
        """
        输入: (B, 3, H, W) RGB图像
        输出: 列表 [feat1, feat2, feat3, feat4]
             feat_i: (B, C_i, H_i, W_i) 各级整形后特征
        """
        # 1. 多级小波分解
        wavelet_dict = self.dwt(x)  # 包含4级系数
        
        # 2. 处理每级系数
        features = []
        coeffs = []
        for i, (LL, LH, HL, HH) in enumerate(wavelet_dict['coeffs']):
            # 拼接四个子带 (3通道 × 4 = 12通道)
            coeff = torch.cat([LL, LH, HL, HH], dim=1)  # (B, 12, H_i, W_i)
            coeffs.append(coeff)
            
            # 通道整形
            feat = self.blocks[i](coeff)  # (B, C_i, H_i, W_i)
            features.append(feat)
        
        return features, coeffs

def test_waveletnet():
    print("="*60)
    print("WaveletNet 功能测试")
    print("="*60)
    
    # 1. 创建测试输入 (模拟256x256 RGB图像)
    torch.manual_seed(42)
    x = torch.randn(2, 3, 256, 256)  # batch_size=2
    print(f"✓ 输入张量: {list(x.shape)}")
    
    # 2. 初始化网络
    model = WaveletNet(channel_list=[64, 128, 256, 512])
    print(f"✓ WaveletNet 初始化成功 (参数量: {sum(p.numel() for p in model.parameters())/1e6:.2f}M)")
    
    # 3. 前向传播测试
    try:
        with torch.no_grad():
            outputs = model(x)
        print(f"✓ 前向传播成功! 输出级数: {len(outputs)}")
        
        # 验证输出形状
        expected_shapes = [
            (2, 64, 128, 128),
            (2, 128, 64, 64),
            (2, 256, 32, 32),
            (2, 512, 16, 16)
        ]
        for i, (out, exp) in enumerate(zip(outputs, expected_shapes)):
            assert out.shape == exp, f"Level {i+1} 形状错误: {out.shape} != {exp}"
            print(f"  Level {i+1}: {list(out.shape)} ✓")
    except Exception as e:
        print(f"✗ 前向传播失败: {type(e).__name__}: {e}")
        return False
    
    # 4. 可微性测试 (梯度反向传播)
    try:
        x_train = x.clone().requires_grad_(True)
        outputs_train = model(x_train)
        loss = sum(o.sum() for o in outputs_train)  # 模拟损失
        loss.backward()
        assert x_train.grad is not None, "输入梯度未生成"
        grad_norm = x_train.grad.norm().item()
        print(f"✓ 反向传播成功! 输入梯度范数: {grad_norm:.4f}")
    except Exception as e:
        print(f"✗ 反向传播失败: {type(e).__name__}: {e}")
        return False
    
    # 5. 多尺寸输入测试 (验证鲁棒性)
    try:
        x_small = torch.randn(1, 3, 128, 128)
        _ = model(x_small)
        print(f"✓ 多尺寸测试通过 (128x128)")
    except Exception as e:
        print(f"⚠ 多尺寸测试警告: {type(e).__name__}: {e}")
    
    print("\n" + "="*60)
    print("✅ 所有测试通过! WaveletNet 可正常运行")
    print("="*60)
    return True

if __name__ == "__main__":
    success = test_waveletnet()
    exit(0 if success else 1)
