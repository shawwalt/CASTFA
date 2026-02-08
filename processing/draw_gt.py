#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
COCO格式JSON标注可视化工具
功能：读取JSON文件，在图像上绘制红色边界框，按视频文件夹结构输出
"""

import os
import sys
import cv2
import json
import argparse
import time
from pathlib import Path
from collections import defaultdict


def print_progress(current, total, start_time, prefix='进度'):
    """简单的进度打印函数"""
    elapsed = time.time() - start_time
    percent = 100.0 * current / total
    avg_time = elapsed / current if current > 0 else 0
    eta = avg_time * (total - current)

    bar_length = 40
    filled = int(bar_length * current / total)
    bar = '█' * filled + '░' * (bar_length - filled)

    sys.stdout.write(f'\r{prefix}: [{bar}] {percent:.1f}% ({current}/{total}) '
                    f'耗时:{elapsed:.1f}s 预计剩余:{eta:.1f}s')
    sys.stdout.flush()


def draw_annotations_on_images(json_path, images_root, output_root, 
                                box_color=(0, 0, 255), box_thickness=2,
                                show_label=True, show_progress=True):
    """
    读取COCO格式JSON文件，在图像上绘制边界框，并按视频文件夹结构输出

    参数:
        json_path: JSON文件路径
        images_root: 原始图像根目录
        output_root: 输出目录路径
        box_color: 框颜色，默认红色(BGR: 0,0,255)
        box_thickness: 框线粗细，默认2
        show_label: 是否显示标签，默认True
        show_progress: 是否显示进度条，默认True
    """

    # 读取JSON文件
    print(f"正在读取JSON文件: {json_path}")
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 构建图像ID到标注的映射
    annotations_by_image = defaultdict(list)
    for ann in data['annotations']:
        annotations_by_image[ann['image_id']].append(ann)

    # 构建类别ID到类别名的映射
    categories = {cat['id']: cat['name'] for cat in data.get('categories', [])}

    # 创建输出根目录
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    # 设置绘制参数
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 0.5
    FONT_THICKNESS = 1

    # 处理统计
    success_count = 0
    error_count = 0
    error_list = []

    # 遍历所有图像
    images_list = list(data['images'])
    total = len(images_list)
    print(f"\n开始处理 {total} 张图像...")
    start_time = time.time()

    for idx, img_info in enumerate(images_list, 1):
        img_id = img_info['id']
        file_name = img_info['file_name']
        width = img_info['width']
        height = img_info['height']

        # 解析路径结构：images/test1024/002/img1/000001.jpg
        path_parts = file_name.split('/')
        if len(path_parts) >= 3:
            video_folder = path_parts[2]  # 002, 003等视频文件夹
        else:
            video_folder = "unknown"

        # 构建输入图像完整路径
        input_path = Path(images_root) / file_name

        # 构建输出路径：output_root/002/img1/000001.jpg
        # 保持原始文件夹结构：视频文件夹/img1/帧文件
        output_path = output_root / video_folder / path_parts[-2] / path_parts[-1]
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 显示进度
        if show_progress and idx % 10 == 0:
            print_progress(idx, total, start_time)

        # 检查输入图像是否存在
        if not input_path.exists():
            error_count += 1
            error_list.append(f"图像不存在: {input_path}")
            continue

        # 读取图像
        image = cv2.imread(str(input_path))
        if image is None:
            error_count += 1
            error_list.append(f"无法读取图像: {input_path}")
            continue

        # 获取该图像的所有标注
        anns = annotations_by_image.get(img_id, [])

        # 绘制每个标注框（红色）
        for ann in anns:
            bbox = ann['bbox']  # [x, y, width, height]
            x, y, w, h = [int(v) for v in bbox]

            # 确保坐标在图像范围内（防止越界）
            x = max(0, min(x, width - 1))
            y = max(0, min(y, height - 1))
            w = min(w, width - x)
            h = min(h, height - y)

            # 跳过无效框
            if w <= 0 or h <= 0:
                continue

            # 绘制红色矩形框
            cv2.rectangle(image, (x, y), (x + w, y + h), box_color, box_thickness)

            # 添加类别标签
            if show_label:
                category_id = ann.get('category_id', 0)
                label = categories.get(category_id, f"id:{category_id}")

                # 计算标签位置（框的上方，如果空间不够则放在下方）
                label_y = y - 5 if y > 20 else y + h + 15
                # cv2.putText(image, label, (x, label_y), FONT, FONT_SCALE, 
                #            box_color, FONT_THICKNESS)

        # 保存输出图像
        try:
            cv2.imwrite(str(output_path), image)
            success_count += 1
        except Exception as e:
            error_count += 1
            error_list.append(f"保存失败 {output_path}: {e}")

    if show_progress:
        print()  # 换行

    # 打印统计信息
    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"处理完成！")
    print(f"  成功: {success_count} 张")
    print(f"  失败: {error_count} 张")
    print(f"  总耗时: {total_time:.2f} 秒")
    print(f"  平均速度: {success_count/total_time:.2f} 张/秒")
    print(f"  输出目录: {output_root.absolute()}")

    if error_list:
        print(f"\n错误详情（共{len(error_list)}条）:")
        for err in error_list[:10]:
            print(f"  - {err}")
        if len(error_list) > 10:
            print(f"  ... 还有 {len(error_list)-10} 条错误")

    return success_count, error_count


def main():
    parser = argparse.ArgumentParser(
        description='在图像上绘制COCO格式的标注框（默认红色）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
╔════════════════════════════════════════════════════════════════╗
║  使用示例                                                      ║
╠════════════════════════════════════════════════════════════════╣
║                                                                ║
║  1. 基本用法（红色框）：                                       ║
║     python draw_coco_annotations.py                            ║
║       --json instances_test2017_1024.json                      ║
║       --images-root /path/to/dataset                           ║
║       --output ./output_annotated                              ║
║                                                                ║
║  2. 使用绿色框且不显示标签：                                   ║
║     python draw_coco_annotations.py                            ║
║       --json instances.json                                    ║
║       --images-root ./images                                   ║
║       --output ./output                                        ║
║       --color 0 255 0                                          ║
║       --no-label                                               ║
║                                                                ║
║  注：                                                          ║
║    - --images-root 应该包含 images/test1024/ 目录结构         ║
║    - 输出将自动按视频文件夹组织（002/, 003/等）               ║
║    - 颜色格式为BGR：蓝色(255,0,0) 绿色(0,255,0) 红色(0,0,255) ║
║                                                                ║
╚════════════════════════════════════════════════════════════════╝
        """)

    parser.add_argument('--json', '-j', required=True,
                       help='COCO格式的JSON文件路径')
    parser.add_argument('--images-root', '-i', required=True,
                       help='原始图像根目录')
    parser.add_argument('--output', '-o', required=True,
                       help='输出目录路径')
    parser.add_argument('--color', nargs=3, type=int, default=[0, 0, 255],
                       metavar=('B', 'G', 'R'),
                       help='边界框颜色，BGR格式，默认红色 0 0 255')
    parser.add_argument('--thickness', '-t', type=int, default=2,
                       help='边界框线粗细，默认2像素')
    parser.add_argument('--no-label', action='store_true',
                       help='不显示类别标签')
    parser.add_argument('--no-progress', action='store_true',
                       help='不显示进度条')

    args = parser.parse_args()

    # 验证输入文件
    if not os.path.exists(args.json):
        print(f"错误：JSON文件不存在: {args.json}")
        sys.exit(1)

    if not os.path.exists(args.images_root):
        print(f"错误：图像根目录不存在: {args.images_root}")
        sys.exit(1)

    # 转换颜色为元组 (B, G, R)
    box_color = tuple(args.color)

    # 执行处理
    draw_annotations_on_images(
        json_path=args.json,
        images_root=args.images_root,
        output_root=args.output,
        box_color=box_color,
        box_thickness=args.thickness,
        show_label=not args.no_label,
        show_progress=not args.no_progress
    )


if __name__ == '__main__':
    main()