#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
StarDist推理识别脚本
用于对TIF格式图像进行细胞核分割预测
"""

import numpy as np
from skimage import io
from skimage.segmentation import find_boundaries
from skimage.transform import resize
import matplotlib.pyplot as plt
from stardist.models import StarDist2D
from csbdeep.utils import normalize
import os
import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def load_image(image_path):
    """
    加载TIF格式图像
    
    Args:
        image_path (str): 图像文件路径
        
    Returns:
        numpy.ndarray: 加载的图像数组
    """
    try:
        image = io.imread(image_path)
        print(f"成功加载图像: {image_path}")
        print(f"图像形状: {image.shape}")
        print(f"图像数据类型: {image.dtype}")
        return image
    except Exception as e:
        print(f"加载图像失败: {e}")
        return None


def load_stardist_model(model_path):
    """
    加载StarDist模型
    
    Args:
        model_path (str): 模型文件路径
        
    Returns:
        StarDist2D: 加载的模型对象
    """
    try:
        # 如果是预训练模型名称
        if not os.path.exists(model_path):
            print(f"使用预训练模型: {model_path}")
            model = StarDist2D.from_pretrained(model_path)
        else:
            # 如果是本地模型路径
            print(f"加载本地模型: {model_path}")
            model = StarDist2D(None, name=os.path.basename(model_path), basedir=os.path.dirname(model_path))  # type: ignore
        
        print("模型加载成功!")
        return model
    except Exception as e:
        print(f"模型加载失败: {e}")
        return None


def preprocess_image(image):
    """
    图像预处理
    
    Args:
        image (numpy.ndarray): 输入图像
        
    Returns:
        numpy.ndarray: 预处理后的图像
    """
    print(f"原始图像形状: {image.shape}")
    
    # 处理多维度图像，确保最终得到2D或3D图像
    while len(image.shape) > 3:
        # 如果有多余的维度且大小为1，则压缩掉
        if image.shape[0] == 1:
            image = image.squeeze(axis=0)
            print(f"压缩第一个维度后: {image.shape}")
        else:
            # 如果第一个维度不是1，取第一个切片
            image = image[0]
            print(f"取第一个切片后: {image.shape}")
    
    # 如果是3D图像，处理通道
    if len(image.shape) == 3:
        if image.shape[0] == 1:  # 形状为 (1, H, W)
            image = image.squeeze(axis=0)
            print(f"压缩通道维度后: {image.shape}")
        elif image.shape[2] == 1:  # 形状为 (H, W, 1)
            image = image.squeeze(axis=2)
            print(f"压缩最后维度后: {image.shape}")
        elif image.shape[2] == 3:  # RGB图像 (H, W, 3)
            image = np.mean(image, axis=2)
            print(f"转换为灰度图后: {image.shape}")
        elif image.shape[0] == 3:  # 可能是 (3, H, W) 格式
            image = np.mean(image, axis=0)
            print(f"从(C,H,W)转换为灰度图后: {image.shape}")
    
    # 确保最终是2D图像
    if len(image.shape) != 2:
        raise ValueError(f"无法将图像转换为2D格式，当前形状: {image.shape}")
    
    # 数据类型转换和归一化
    if image.dtype != np.float32:
        image = image.astype(np.float32)
    
    # 使用StarDist推荐的归一化方法
    image_normalized = normalize(image, 1, 99.8)
    
    print(f"预处理后图像形状: {image_normalized.shape}")
    print(f"预处理后数据类型: {image_normalized.dtype}")
    print(f"像素值范围: [{image_normalized.min():.4f}, {image_normalized.max():.4f}]")
    
    return image_normalized


def perform_inference(model, image, prob_thresh=0.5, nms_thresh=0.4):
    """
    执行StarDist推理
    
    Args:
        model: StarDist模型
        image (numpy.ndarray): 预处理后的图像
        prob_thresh (float): 概率阈值
        nms_thresh (float): 非极大值抑制阈值
        
    Returns:
        tuple: (标签图像, 详细信息字典)
    """
    try:
        print("开始推理...")
        labels, details = model.predict_instances(
            image, 
            prob_thresh=prob_thresh,
            nms_thresh=nms_thresh
        )
        
        num_objects = len(details['points'])
        print(f"推理完成! 检测到 {num_objects} 个对象")
        print(f"标签图像形状: {labels.shape}")
        
        return labels, details
    except Exception as e:
        print(f"推理失败: {e}")
        return None, None


def _ensure_uint8(img: np.ndarray) -> np.ndarray:
    """Convert image to uint8 [0,255]. Keeps 2D or 3D shape."""
    if img.dtype == np.uint8:
        return img
    arr = img.astype(np.float32)
    # If already in [0,1], scale. Else normalize min-max robustly
    if arr.max() <= 1.0:
        arr = arr * 255.0
    else:
        vmin, vmax = np.percentile(arr, (1, 99.9))
        if vmax <= vmin:
            vmax = arr.max() if arr.max() > vmin else (vmin + 1.0)
        arr = np.clip((arr - vmin) / (vmax - vmin), 0, 1) * 255.0
    return np.clip(arr + 0.5, 0, 255).astype(np.uint8)


def _to_2d_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert arbitrary-shaped image to 2D grayscale float32 for overlay.
    Rules:
    - Squeeze singleton dims.
    - If 3-channel (H,W,3) or (3,H,W), convert to grayscale by mean.
    - If still >2D, take first slice along axis 0 until 2D.
    """
    arr = img
    # iteratively reduce dimensions
    while arr.ndim > 2:
        if arr.shape[0] == 1:
            arr = arr.squeeze(axis=0)
            continue
        if arr.ndim >= 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
            continue
        # channel-first or channel-last RGB(A)
        if arr.ndim == 3 and arr.shape[0] in (3, 4):
            arr = arr.mean(axis=0)
            break
        if arr.ndim == 3 and arr.shape[-1] in (3, 4):
            arr = arr.mean(axis=2)
            break
        # fallback: take first slice
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"无法将图像转换为2D格式，当前形状: {arr.shape}")
    return arr.astype(np.float32)


def _make_overlay_with_contours(original_2d: np.ndarray, labels: np.ndarray,
                                prob_thresh: float, cell_count: int) -> np.ndarray:
    """Create RGB overlay: grayscale background + red contours; add top-right text."""
    h, w = original_2d.shape
    # background grayscale to RGB
    bg = _ensure_uint8(original_2d)
    rgb = np.stack([bg, bg, bg], axis=-1)

    # red contours
    boundaries = find_boundaries(labels, mode='inner')
    rgb[boundaries] = np.array([255, 0, 0], dtype=np.uint8)

    # draw text (top-right)
    img_pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("arial.ttf", size=max(14, h // 40))
    except Exception:
        font = ImageFont.load_default()

    text_lines = [f"Threshold: {prob_thresh:.2f}", f"Cell Count: {cell_count}"]
    # compute text block size
    padding = 6
    line_sizes = [draw.textbbox((0, 0), t, font=font) for t in text_lines]
    line_heights = [b[3] - b[1] for b in line_sizes]
    line_widths = [b[2] - b[0] for b in line_sizes]
    text_w = max(line_widths) + 2 * padding
    text_h = sum(line_heights) + (len(text_lines) - 1) * 2 + 2 * padding
    # top-right box position
    box_x1 = w - text_w - 10
    box_y1 = 10
    box_x2 = w - 10
    box_y2 = box_y1 + text_h
    # semi-transparent black box
    box_color = (0, 0, 0, 180)
    overlay = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    overlay_draw.rectangle([box_x1, box_y1, box_x2, box_y2], fill=box_color)
    img_pil = Image.alpha_composite(img_pil.convert('RGBA'), overlay)
    draw = ImageDraw.Draw(img_pil)
    # draw lines in green
    y = box_y1 + padding
    for i, t in enumerate(text_lines):
        draw.text((box_x1 + padding, y), t, font=font, fill=(0, 255, 0, 255))
        y += line_heights[i] + 2

    return np.array(img_pil.convert('RGB'))


def _load_denoised_image(denoised_path: str, target_hw: tuple[int, int]) -> np.ndarray:
    """Load denoised tif and resize to match target height/width if needed."""
    if not os.path.exists(denoised_path):
        raise FileNotFoundError(f"去噪图像不存在: {denoised_path}")
    dn = io.imread(denoised_path)
    # squeeze and ensure 2D
    while dn.ndim > 2:
        dn = dn[0]
    if dn.ndim != 2:
        raise ValueError(f"去噪图像维度不支持: {dn.shape}")
    # resize if different size
    th, tw = target_hw
    if dn.shape != (th, tw):
        dn = resize(dn.astype(np.float32), (th, tw), order=1, preserve_range=True, anti_aliasing=True)
    return dn.astype(np.float32)


def _save_tiff(path: str, img: np.ndarray):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    io.imsave(path, img)


def save_results(original_image, labels, details, output_dir, image_name,
                 prob_thresh: float = 0.5,
                 denoised_path: str | None = None,
                 overlay_base: str | None = None):
    """
    保存推理结果
    
    Args:
        original_image (numpy.ndarray): 原始图像
        labels (numpy.ndarray): 标签图像
        details (dict): 推理详细信息
        output_dir (str): 输出目录
        image_name (str): 图像名称
    """
    os.makedirs(output_dir, exist_ok=True)

    # 保存标签图像（便于后处理）
    label_path = os.path.join(output_dir, f"{image_name}_labels.tif")
    _save_tiff(label_path, labels.astype(np.uint16))
    print(f"标签图像已保存: {label_path}")

    # 左侧：指定底片 original.tif（若提供）或用输入原图，统一压到2D灰度
    if overlay_base is not None and os.path.exists(overlay_base):
        try:
            base_img = io.imread(overlay_base)
            base_2d = _to_2d_grayscale(base_img)
            print(f"使用指定底片进行叠加: {overlay_base}，尺寸: {base_2d.shape}")
        except Exception as e:
            print(f"加载底片失败，改用输入原图：{e}")
            base_2d = _to_2d_grayscale(original_image)
    else:
        base_2d = _to_2d_grayscale(original_image)

    # 若标签与底片尺寸不同，按最近邻重采样到底片尺寸
    labels_for_overlay = labels
    if labels.shape != base_2d.shape:
        labels_resized = resize(labels.astype(np.float32), base_2d.shape,
                                order=0, preserve_range=True, anti_aliasing=False)
        labels_for_overlay = np.rint(labels_resized).astype(np.int32)
        print(f"已将标签由{labels.shape}重采样到底片尺寸{base_2d.shape}")

    cell_count = len(details["points"]) if details is not None and "points" in details else int(labels_for_overlay.max())
    overlay_rgb = _make_overlay_with_contours(base_2d, labels_for_overlay, prob_thresh, cell_count)
    overlay_tif = os.path.join(output_dir, f"{image_name}_overlay_with_count.tif")
    _save_tiff(overlay_tif, overlay_rgb)
    print(f"覆盖轮廓与计数的tiff已保存: {overlay_tif}")

    # 右侧：去噪图 tiff（直接复制/重采样后另存）
    denoised_tif_path = None
    if denoised_path is not None:
        try:
            dn = _load_denoised_image(
                denoised_path,
                target_hw=(int(base_2d.shape[0]), int(base_2d.shape[1]))
            )
            dn_u8 = _ensure_uint8(dn)
            denoised_tif_path = os.path.join(output_dir, f"{image_name}_denoised_aligned.tif")
            _save_tiff(denoised_tif_path, dn_u8)
            print(f"已保存对齐的去噪tiff: {denoised_tif_path}")
        except Exception as e:
            print(f"去噪图像加载失败（将跳过右图）：{e}")

    # 合成左右对比的tiff（左：overlay，右：去噪；若去噪缺失，仅保存左图）
    composite_tif_path = os.path.join(output_dir, f"{image_name}_overlay_and_denoised.tif")
    if denoised_path is not None and denoised_tif_path is not None:
        dn = io.imread(denoised_tif_path)
        # 确保右图为RGB三通道以便拼接
        if dn.ndim == 2:
            dn_rgb = np.stack([dn, dn, dn], axis=-1)
        else:
            dn_rgb = dn
        # 拼接
        left = overlay_rgb
        right = _ensure_uint8(dn_rgb)
        comp = np.concatenate([left, right], axis=1)
        _save_tiff(composite_tif_path, comp)
        print(f"已保存左右对比tiff: {composite_tif_path}")
    else:
        # 仅保存左图副本为对比图
        _save_tiff(composite_tif_path, overlay_rgb)
        print(f"仅保存左图（无去噪）：{composite_tif_path}")
    
    # 实时展示：左侧为叠加轮廓，右侧为去噪（如提供）
    try:
        if denoised_path is not None and denoised_tif_path is not None:
            dn_vis = io.imread(denoised_tif_path)

            plt.figure(figsize=(14, 6))
            plt.subplot(1, 2, 1)
            plt.imshow(overlay_rgb)
            plt.title('Overlay (Contours + Count)')
            plt.axis('off')

            plt.subplot(1, 2, 2)
            if dn_vis.ndim == 3 and dn_vis.shape[2] == 3:
                plt.imshow(dn_vis)
            else:
                plt.imshow(dn_vis, cmap='gray')
            plt.title('Denoised')
            plt.axis('off')
            plt.tight_layout()
            plt.show()
        else:
            plt.figure(figsize=(7, 6))
            plt.imshow(overlay_rgb)
            plt.title('Overlay (Contours + Count)')
            plt.axis('off')
            plt.tight_layout()
            plt.show()
    except Exception as e:
        print(f"显示图像时出现问题：{e}")

    # 保存检测统计信息
    stats_path = os.path.join(output_dir, f"{image_name}_stats.txt")
    with open(stats_path, 'w', encoding='utf-8') as f:
        f.write("StarDist推理结果统计\n")
        f.write(f"图像文件: {image_name}\n")
        f.write(f"图像尺寸: {original_image.shape}\n")
        f.write(f"检测对象数量: {len(details['points'])}\n")
        f.write(f"概率分数范围: {details['prob'].min():.4f} - {details['prob'].max():.4f}\n")
        f.write(f"平均概率分数: {details['prob'].mean():.4f}\n")
    
    print(f"统计信息已保存: {stats_path}")


def stardist_inference(image_path, model_path, output_dir="./output", prob_thresh=0.5, nms_thresh=0.4,
                      denoised_path: str | None = None,
                      overlay_base: str | None = None):
    """
    完整的StarDist推理流程
    
    Args:
        image_path (str): 输入图像路径
        model_path (str): 模型路径
        output_dir (str): 输出目录
        prob_thresh (float): 概率阈值
        nms_thresh (float): 非极大值抑制阈值
    """
    print("="*50)
    print("StarDist推理识别开始")
    print("="*50)
    
    # 1. 加载图像
    image = load_image(image_path)
    if image is None:
        return False
    
    # 2. 加载模型
    model = load_stardist_model(model_path)
    if model is None:
        return False
    
    # 3. 图像预处理
    processed_image = preprocess_image(image)
    
    # 4. 执行推理
    labels, details = perform_inference(model, processed_image, prob_thresh, nms_thresh)
    if labels is None:
        return False
    
    # 5. 保存结果
    image_name = Path(image_path).stem
    # 使用原始图像作为左图背景，保证外观更贴近输入
    save_results(image if isinstance(image, np.ndarray) else processed_image,
                 labels, details, output_dir, image_name,
                 prob_thresh=prob_thresh, denoised_path=denoised_path,
                 overlay_base=overlay_base)
    
    print("="*50)
    print("StarDist推理识别完成!")
    print("="*50)
    
    return True


if __name__ == "__main__":
    # 自定义参数设置
    # 请根据您的实际情况修改以下路径
    
    # 输入图像路径 (TIF格式)
    IMAGE_PATH = r"D:\Desktop\西浦SURF\project\深度学习智能降噪算法研究\output\threshold_denoised.tif"  # 请修改为您的图像路径
    
    # 模型路径 (可以是预训练模型名称或本地模型路径)
    # 预训练模型选项: '2D_versatile_fluo', '2D_versatile_he', '2D_paper_dsb2018'
    MODEL_PATH = "2D_versatile_fluo"  # 请修改为您的模型路径
    
    # 输出目录
    OUTPUT_DIR = "./stardist_results"
    
    # 推理参数
    PROB_THRESH = 0.479071463157368  # 概率阈值，范围0-1，越高检测越严格
    NMS_THRESH = 0.3    # 非极大值抑制阈值，范围0-1，用于去除重叠检测
    
    # 也可以使用命令行参数
    parser = argparse.ArgumentParser(description='StarDist推理识别脚本')
    parser.add_argument('--image', type=str, default=IMAGE_PATH, help='输入图像路径')
    parser.add_argument('--model', type=str, default=MODEL_PATH, help='模型路径')
    parser.add_argument('--output', type=str, default=OUTPUT_DIR, help='输出目录')
    parser.add_argument('--prob_thresh', type=float, default=PROB_THRESH, help='概率阈值')
    parser.add_argument('--nms_thresh', type=float, default=NMS_THRESH, help='NMS阈值')
    parser.add_argument('--denoised', type=str, default=None, help='去噪tiff路径（可选，用于右图显示）')
    parser.add_argument('--overlay_base', type=str,
                        default=r"D:\Desktop\西浦SURF\project\深度学习智能降噪算法研究\input\original.tif",
                        help='叠加轮廓所用的底片tiff路径（默认original.tif）')
    
    args = parser.parse_args()
    
    # 检查输入文件是否存在
    if not os.path.exists(args.image):
        print(f"错误: 图像文件不存在: {args.image}")
        print("请检查IMAGE_PATH变量设置是否正确")
        exit(1)
    
    # 执行推理
    success = stardist_inference(
        image_path=args.image,
        model_path=args.model,
        output_dir=args.output,
        prob_thresh=args.prob_thresh,
        nms_thresh=args.nms_thresh,
        denoised_path=args.denoised,
        overlay_base=args.overlay_base
    )
    
    if success:
        print(f"推理成功完成！结果保存在: {args.output}")
    else:
        print("推理失败，请检查错误信息")