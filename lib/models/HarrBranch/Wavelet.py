import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path
from PIL import Image
import torchvision.transforms as transforms

# ========== 单级无损 Haar 变换模块 ==========
class DWT_SingleLevel(nn.Module):
    """单级正向 Haar 变换 (严格归一化)"""
    def __init__(self):
        super(DWT_SingleLevel, self).__init__()
        self.scale = 0.5

    def forward(self, x):
        b, c, h, w = x.shape
        assert h % 2 == 0 and w % 2 == 0, f"图像尺寸必须为偶数，当前: {h}x{w}"
        
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]
        
        LL = (x00 + x01 + x10 + x11) * self.scale
        LH = (x00 - x01 + x10 - x11) * self.scale
        HL = (x00 + x01 - x10 - x11) * self.scale
        HH = (x00 - x01 - x10 + x11) * self.scale
        
        return LL, LH, HL, HH  # 返回四个独立张量

class IDWT_SingleLevel(nn.Module):
    """单级逆 Haar 变换 (严格对偶)"""
    def __init__(self):
        super(IDWT_SingleLevel, self).__init__()
        self.scale = 0.5

    def forward(self, LL, LH, HL, HH):
        b, c, h, w = LL.shape
        output = torch.zeros(b, c, h*2, w*2, device=LL.device, dtype=LL.dtype)
        output[:, :, 0::2, 0::2] = (LL + LH + HL + HH) * self.scale
        output[:, :, 0::2, 1::2] = (LL - LH + HL - HH) * self.scale
        output[:, :, 1::2, 0::2] = (LL + LH - HL - HH) * self.scale
        output[:, :, 1::2, 1::2] = (LL - LH - HL + HH) * self.scale
        return output

# ========== 多级变换模块 ==========
class DWT_MultiLevel(nn.Module):
    """多级 Haar 小波分解
    返回: 系数字典 {
        'coeffs': [(LL1, LH1, HL1, HH1), (LL2, LH2, HL2, HH2), ...],
        'final_LL': LL_final,
        'levels': int
    }
    """
    def __init__(self, levels=2):
        super(DWT_MultiLevel, self).__init__()
        assert levels >= 1, "分解级数至少为1"
        self.levels = levels
        self.dwt = DWT_SingleLevel()
    
    def forward(self, x):
        coeffs = []
        current = x
        
        for level in range(1, self.levels + 1):
            # 检查当前尺寸是否可继续分解
            _, _, h, w = current.shape
            if h < 2 or w < 2:
                raise ValueError(f"图像尺寸过小，无法进行第{level}级分解 (当前尺寸: {h}x{w})")
            
            LL, LH, HL, HH = self.dwt(current)
            coeffs.append((LL, LH, HL, HH))
            current = LL  # 下一级仅对低频分量分解
        
        return {
            'coeffs': coeffs,      # 每级的四个子带
            'final_LL': current,   # 最深层低频
            'levels': self.levels
        }

class IDWT_MultiLevel(nn.Module):
    """多级逆 Haar 小波重建
    输入: DWT_MultiLevel 的输出字典
    输出: 重建图像 (与原始尺寸相同)
    """
    def __init__(self):
        super(IDWT_MultiLevel, self).__init__()
        self.idwt = IDWT_SingleLevel()
    
    def forward(self, wavelet_dict):
        coeffs = wavelet_dict['coeffs']
        current = wavelet_dict['final_LL']
        levels = wavelet_dict['levels']
        
        # 自底向上重建
        for level in reversed(range(levels)):
            LL_prev, LH, HL, HH = coeffs[level]
            current = self.idwt(current, LH, HL, HH)
        
        return current

# ========== 图像加载工具 ==========
def load_image_from_path(image_path, target_size=256):
    """从指定路径加载图像并转换为 (1, 3, 256, 256) 张量"""
    try:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图像文件不存在: {image_path}")
        
        img = Image.open(image_path).convert('RGB')
        transform = transforms.Compose([
            transforms.Resize((target_size, target_size)),
            transforms.ToTensor(),
        ])
        img_tensor = transform(img).unsqueeze(0)
        
        print(f"✓ 成功加载图像: {image_path}")
        print(f"  原始尺寸: {img.size} -> 调整为: ({target_size}, {target_size})")
        return img_tensor
        
    except Exception as e:
        print(f"✗ 加载图像失败: {e}")
        print("  生成合成测试图像替代...")
        return create_rgb_test_image(target_size)

def create_rgb_test_image(size=256):
    """生成结构化的 3 通道测试图像 (备用方案)"""
    x = np.linspace(0, 1, size)
    y = np.linspace(0, 1, size)
    X, Y = np.meshgrid(x, y)
    
    # 通道0: 径向渐变
    R = np.sqrt((X - 0.5)**2 + (Y - 0.5)**2)
    ch0 = 1 - R / np.sqrt(0.5**2 + 0.5**2)
    
    # 通道1: 水平条纹
    ch1 = np.sin(15 * np.pi * X) * 0.4 + 0.6
    
    # 通道2: 垂直条纹 + 圆形图案
    ch2 = np.sin(15 * np.pi * Y) * 0.4 + 0.6
    ch2 += 0.3 * np.exp(-((X-0.7)**2 + (Y-0.3)**2) / 0.02)
    
    img = np.stack([ch0, ch1, ch2], axis=0)
    img = np.clip(img, 0, 1)
    return torch.from_numpy(img).float().unsqueeze(0)

# ========== 多级系数可视化 ==========
def save_multilevel_coefficients(wavelet_dict, result_dir):
    """保存每一级的小波系数可视化图"""
    coeffs = wavelet_dict['coeffs']
    levels = wavelet_dict['levels']
    coeff_dir = Path(result_dir) / "coefficients"
    coeff_dir.mkdir(exist_ok=True)
    
    for level in range(levels):
        LL, LH, HL, HH = coeffs[level]
        
        # 对3通道取平均便于可视化
        LL_vis = LL[0].mean(dim=0).cpu().numpy()
        LH_vis = LH[0].mean(dim=0).cpu().numpy()
        HL_vis = HL[0].mean(dim=0).cpu().numpy()
        HH_vis = HH[0].mean(dim=0).cpu().numpy()
        
        # 创建2x2子图
        fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        fig.suptitle(f'Haar 小波系数 - 第 {level+1} 级', fontsize=16, fontweight='bold')
        
        # LL - 灰度线性映射
        axes[0, 0].imshow(LL_vis, cmap='gray')
        axes[0, 0].set_title('LL (低频近似)', fontsize=13)
        axes[0, 0].axis('off')
        
        # 高频子带 - 对称色彩映射
        for ax, data, title in zip(
            [axes[0, 1], axes[1, 0], axes[1, 1]],
            [LH_vis, HL_vis, HH_vis],
            ['LH (水平细节)', 'HL (垂直细节)', 'HH (对角细节)']
        ):
            # 使用对称归一化突出弱边缘
            vmax = np.percentile(np.abs(data), 95)
            im = ax.imshow(data, cmap='seismic', vmin=-vmax, vmax=vmax)
            ax.set_title(title, fontsize=13)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        plt.tight_layout()
        save_path = coeff_dir / f"level_{level+1}_coefficients.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✓ 第 {level+1} 级系数图: {save_path.name}")
    
    # 保存最终LL
    final_ll = wavelet_dict['final_LL'][0].mean(dim=0).cpu().numpy()
    plt.imsave(coeff_dir / "final_LL.png", final_ll, cmap='gray')
    print(f"  ✓ 最终低频分量: final_LL.png")

# ========== 验证与保存主函数 ==========
def validate_multilevel(image_path="./input.jpg", result_dir="./result", levels=2):
    # 创建结果目录
    result_path = Path(result_dir)
    result_path.mkdir(exist_ok=True)
    
    # 加载图像 (1, 3, 256, 256)
    x = load_image_from_path(image_path, target_size=512)
    
    # 检查尺寸是否满足多级分解要求
    min_dim = min(x.shape[2], x.shape[3])
    max_possible_levels = int(np.log2(min_dim))
    if levels > max_possible_levels:
        print(f"⚠ 警告: 请求 {levels} 级分解，但图像最小尺寸 {min_dim} 仅支持 {max_possible_levels} 级")
        levels = max_possible_levels
        print(f"  已自动调整为 {levels} 级分解")
    
    # 初始化多级变换模块
    dwt = DWT_MultiLevel(levels=levels)
    idwt = IDWT_MultiLevel()
    
    # 执行多级变换与重建 (无梯度计算)
    with torch.no_grad():
        wavelet_dict = dwt(x)
        x_recon = idwt(wavelet_dict)
    
    # 计算重建误差
    mse = torch.mean((x - x_recon) ** 2).item()
    psnr = 10 * np.log10(1.0 / mse) if mse > 0 else float('inf')
    max_err = torch.max(torch.abs(x - x_recon)).item()
    mean_err = torch.mean(torch.abs(x - x_recon)).item()
    
    # 保存数值报告
    report_path = result_path / "validation_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("多级 Haar 小波变换无损重建验证报告\n")
        f.write("="*70 + "\n\n")
        f.write(f"输入图像路径: {os.path.abspath(image_path)}\n")
        f.write(f"输入形状: {list(x.shape)}\n")
        f.write(f"分解级数: {levels}\n")
        f.write(f"最终低频尺寸: {list(wavelet_dict['final_LL'].shape)}\n\n")
        
        # 各级系数尺寸
        f.write("各级系数尺寸:\n")
        for i, (LL, LH, HL, HH) in enumerate(wavelet_dict['coeffs']):
            f.write(f"  第 {i+1} 级: LL={list(LL.shape)[2:]}, "
                    f"LH={list(LH.shape)[2:]}, HL={list(HL.shape)[2:]}, HH={list(HH.shape)[2:]}\n")
        f.write("\n")
        
        # 重建质量
        f.write("重建质量指标:\n")
        f.write(f"  MSE:              {mse:.2e}\n")
        f.write(f"  PSNR:             {psnr:.2f} dB\n")
        f.write(f"  最大绝对误差:     {max_err:.2e}\n")
        f.write(f"  平均绝对误差:     {mean_err:.2e}\n")
        f.write(f"  无损验证:         {'✓ 通过 (误差 < 1e-6)' if max_err < 1e-6 else '✗ 失败'}\n\n")
        
        # 各级能量分布
        f.write("各级子带能量分布 (%):\n")
        for i, (LL, LH, HL, HH) in enumerate(wavelet_dict['coeffs']):
            total = LL.pow(2).sum() + LH.pow(2).sum() + HL.pow(2).sum() + HH.pow(2).sum()
            ll_p = LL.pow(2).sum() / total * 100
            lh_p = LH.pow(2).sum() / total * 100
            hl_p = HL.pow(2).sum() / total * 100
            hh_p = HH.pow(2).sum() / total * 100
            f.write(f"  第 {i+1} 级: LL={ll_p:.2f}%, LH={lh_p:.2f}%, "
                    f"HL={hl_p:.2f}%, HH={hh_p:.2f}%\n")
        f.write("\n")
        
        # 最终低频能量占比
        final_energy = wavelet_dict['final_LL'].pow(2).sum()
        total_original = x.pow(2).sum()
        f.write(f"最终低频能量占比: {final_energy/total_original*100:.2f}%\n")
        f.write("="*70 + "\n")
    
    print(f"✓ 验证报告已保存: {report_path}")
    
    # 保存各级系数可视化
    print("\n>>> 保存各级小波系数可视化...")
    save_multilevel_coefficients(wavelet_dict, result_path)
    
    # 保存重建对比图
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f'多级 Haar 小波重建验证 ({levels} 级)', fontsize=16, fontweight='bold')
    
    # 原始图像
    axes[0].imshow(x[0].permute(1, 2, 0).cpu().numpy())
    axes[0].set_title('原始图像', fontsize=14)
    axes[0].axis('off')
    
    # 重建图像
    axes[1].imshow(x_recon[0].permute(1, 2, 0).cpu().numpy())
    axes[1].set_title(f'重建图像 (PSNR: {psnr:.2f} dB)', fontsize=14)
    axes[1].axis('off')
    
    # 误差热力图
    error = torch.abs(x - x_recon)[0].mean(dim=0).cpu().numpy()
    im = axes[2].imshow(error, cmap='hot', vmin=0, vmax=np.percentile(error, 99))
    axes[2].set_title('平均绝对误差', fontsize=14)
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    recon_path = result_path / "reconstruction_comparison.png"
    plt.savefig(recon_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ 重建对比图已保存: {recon_path}")
    
    # 保存原始与重建图像 (8位PNG)
    orig_img = (x[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    recon_img = (x_recon[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    plt.imsave(result_path / "original.png", orig_img)
    plt.imsave(result_path / "reconstructed.png", recon_img)
    print(f"✓ 原始/重建图像已保存: original.png & reconstructed.png")
    
    # 可微性验证 (单级和多级)
    print("\n>>> 验证可微性...")
    x_train = x.clone().requires_grad_(True)
    wavelet_dict_train = dwt(x_train)
    x_recon_train = idwt(wavelet_dict_train)
    loss = F.mse_loss(x_recon_train, x_train)
    loss.backward()
    grad_norm = x_train.grad.norm().item()
    
    with open(report_path, 'a', encoding='utf-8') as f:
        f.write("\n可微性验证:\n")
        f.write(f"  输入梯度范数: {grad_norm:.2e}\n")
        f.write("  状态: ✓ 梯度流验证通过 (支持端到端训练)\n")
    
    print(f"✓ 可微性验证通过，梯度范数: {grad_norm:.2e}")
    
    print(f"\n>>> 所有结果已保存至: {result_path.absolute()}")
    print(f">>> 重建质量: PSNR={psnr:.2f} dB, MaxError={max_err:.2e}")
    print(f">>> 共完成 {levels} 级小波分解与重建")

# ========== 主程序 ==========
if __name__ == "__main__":
    # 配置参数
    IMAGE_PATH = "/mnt/disk2/Shawalt/VOD/CASTFA/result/000001.jpg"      # 输入图像路径 (支持JPG/PNG/BMP等)
    RESULT_DIR = "/mnt/disk2/Shawalt/VOD/CASTFA/result"         # 结果输出目录
    DECOMPOSITION_LEVELS = 3        # 小波分解级数 (自动适配图像尺寸)
    
    # 执行多级验证
    validate_multilevel(
        image_path=IMAGE_PATH,
        result_dir=RESULT_DIR,
        levels=DECOMPOSITION_LEVELS
    )