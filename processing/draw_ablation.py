import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# 消融实验组件的显示顺序与中文标签映射（从左到右）
ABLATION_ORDER = [
    'GT',                    # 真值
    'Full',                  # 完整模型
    'CASTFA_wo_freq',        # 移除频域表示
    'CASTFA_wo_sfca',        # 移除空间-频率通道注意力
    'CASTFA_wo_stca',        # 移除空间-时间通道注意力
    'CASTFA_wo_temporal'     # 移除时序提取
]

# LABEL_MAP = {
#     'GT': '真值',
#     'Full': '完整模型',
#     'CASTFA_wo_freq': 'w/o 多尺度频域表示',
#     'CASTFA_wo_sfca': 'w/o 空间-频率通道注意力',
#     'CASTFA_wo_stca': 'w/o 空间-时间通道注意力',
#     'CASTFA_wo_temporal': 'w/o 时序信息提取'
# }

LABEL_MAP = {
    'GT': 'GT',
    'Full': 'CASTFA',
    'CASTFA_wo_freq': 'w/o MSFR',
    'CASTFA_wo_sfca': 'w/o SFCA',
    'CASTFA_wo_stca': 'w/o STCA',
    'CASTFA_wo_temporal': 'w/o SSGTC'
}


def find_chinese_font(font_size=24):
    """自动查找支持中文且可指定字号的系统字体"""
    font_candidates = [
        # Windows
        "SimHei.ttf",
        "Microsoft YaHei.ttf",
        "MSYH.TTC",
        "Deng.ttf",
        # macOS
        "/System/Library/Fonts/PingFang.ttc",
        "/Library/Fonts/Songti.ttc",
        # Linux
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        # 通用英文字体（支持字号）
        "DejaVuSans.ttf",
        "Arial.ttf",
        "Verdana.ttf"
    ]
    
    for font_path in font_candidates:
        try:
            font = ImageFont.truetype(font_path, font_size)
            # 验证中文字形渲染（测试字符"模"）
            bbox = font.getbbox("模")
            if bbox[2] > bbox[0]:  # 有效宽度
                print(f"✓ 使用字体: {font_path} (字号={font_size})")
                return font
        except Exception:
            continue
    
    # 最终回退：使用支持字号的默认字体（Pillow 10.0+）
    try:
        font = ImageFont.load_default(size=font_size)
        print(f"⚠ 使用默认字体 (字号={font_size})，中文可能显示异常")
        return font
    except TypeError:
        print(f"✗ 警告: Pillow版本过低，无法指定字号。请升级: pip install --upgrade Pillow>=10.0")
        return ImageFont.load_default()

def stitch_ablation_images(root_dir, video_id, frame_idx,
                          label_font_size=28,
                          label_height=45,
                          padding=15,
                          bg_color=(255, 255, 255)):
    """
    专为消融实验设计的图像拼接函数
    
    按固定顺序排列: 真值 → 完整模型 → 各消融变体
    标签自动映射为中文可读名称（无背景色）
    
    参数:
        root_dir: 根目录路径（包含CASTFA_wo_freq等子文件夹）
        video_id: 视频号（如"003"）
        frame_idx: 帧索引（如123）
        label_font_size: 标签文字大小（推荐24-36）
        label_height: 标签区域高度（建议 = 字号 × 1.6）
        padding: 图像间距（像素）
        bg_color: 画布背景色（RGB）
    
    返回:
        PIL Image对象（拼接结果）
    """
    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        raise ValueError(f"根目录不存在: {root_dir}")
    
    # 标准化命名格式
    video_str = f"{int(video_id):03d}"      # 视频号3位: 003
    frame_str = f"{int(frame_idx):06d}"     # 帧索引6位: 000123
    
    # 按预设顺序收集有效图像
    valid_items = []  # [(显示标签, 图像路径, 原始文件夹名)]
    missing_components = []
    
    for folder_name in ABLATION_ORDER:
        subdir_path = root / folder_name
        img_path = subdir_path / video_str / f"{frame_str}.jpg"
        
        if not subdir_path.exists():
            print(f"⚠ 跳过: 子文件夹不存在 '{folder_name}'")
            missing_components.append(folder_name)
            continue
            
        if not img_path.exists():
            print(f"⚠ 跳过: 图像不存在 '{folder_name}/{video_str}/{frame_str}.jpg'")
            missing_components.append(folder_name)
            continue
        
        display_label = LABEL_MAP.get(folder_name, folder_name)
        valid_items.append((display_label, img_path, folder_name))
        print(f"✓ 找到: {display_label} ← {folder_name}/{video_str}/{frame_str}.jpg")
    
    if not valid_items:
        raise FileNotFoundError(
            f"未找到任何有效图像（视频{video_str} 帧{frame_str}）。"
            f"检查路径结构: {root}/[子文件夹]/{video_str}/{frame_str}.jpg"
        )
    
    if missing_components:
        print(f"⚠ 注意: 以下组件缺失（不影响拼接）: {missing_components}")
    
    # 加载图像
    images = []
    labels = []
    for display_label, img_path, folder_name in valid_items:
        try:
            img = Image.open(img_path).convert('RGB')
            images.append(img)
            labels.append(display_label)
            print(f"  尺寸: {img.width}x{img.height}")
        except Exception as e:
            print(f"✗ 跳过损坏图像 {img_path}: {e}")
    
    if not images:
        raise RuntimeError("未成功加载任何有效图像")
    
    # 加载中文字体
    font = find_chinese_font(label_font_size)
    
    # 统一图像高度（保持宽高比）
    target_height = min(img.height for img in images)
    resized_images = [
        img.resize((int(img.width * target_height / img.height), target_height), Image.LANCZOS)
        for img in images
    ]
    
    # 创建画布（含标签区域）
    total_width = sum(img.width for img in resized_images) + padding * (len(images) - 1)
    canvas_height = target_height + padding + label_height
    canvas = Image.new('RGB', (total_width, canvas_height), bg_color)
    draw = ImageDraw.Draw(canvas)
    
    # 拼接图像并绘制标签
    x_offset = 0
    for img, label_text in zip(resized_images, labels):
        # 粘贴图像
        canvas.paste(img, (x_offset, 0))
        
        # 计算文字位置（精准居中，补偿基线偏移）
        try:
            bbox = font.getbbox(label_text)
        except AttributeError:
            bbox = draw.textbbox((0, 0), label_text, font=font)
        
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        text_x = x_offset + (img.width - text_width) // 2 - bbox[0]
        text_y = target_height + padding + (label_height - text_height) // 2 - bbox[1]
        
        # 绘制无背景标签（直接渲染在画布上）
        draw.text((text_x, text_y), label_text, fill=(0, 0, 0), font=font)
        
        x_offset += img.width + padding
    
    print(f"\n✓ 拼接完成: {len(images)} 个组件 | 输出尺寸: {canvas.width}x{canvas.height}")
    print(f"  顺序: {' → '.join([LABEL_MAP.get(f, f) for _, _, f in valid_items])}")
    return canvas


# ============ 使用示例 ============
if __name__ == "__main__":
    # 配置参数
    ROOT_DIR = "/mnt/disk2/Shawalt/VOD/CASTFA/result_visualize"  # 根目录
    VIDEO_ID = "009"          # 视频号
    FRAME_IDX = 195           # 帧索引
    
    # 生成拼接图像（字号28，标签区域高度45）
    try:
        stitched_img = stitch_ablation_images(
            root_dir=ROOT_DIR,
            video_id=VIDEO_ID,
            frame_idx=FRAME_IDX,
            label_font_size=60,    # ← 直接修改此处调整字号
            label_height=75,       # 建议 = 字号 × 1.6
            padding=15,
            bg_color=(255, 255, 255)
        )
        
        # 保存结果（文件名包含视频号和帧索引）
        output_path = f"ablation_{VIDEO_ID}_{FRAME_IDX:06d}.jpg"
        stitched_img.save(output_path, quality=95, optimize=True)
        print(f"\n✓ 消融实验可视化结果已保存: {output_path}")
        
        # 可选：显示图像（需GUI环境）
        # stitched_img.show()
        
    except Exception as e:
        print(f"\n✗ 处理失败: {e}")
        import traceback
        traceback.print_exc()