# 面向细胞识别的深度学习降噪算法

[English](README.md) · **简体中文**

用深度学习给荧光显微图像降噪，提高自动细胞计数的准确性。先用自监督的 **Noise2Void** 模型去噪（不需要干净的真值图像），再用 **StarDist** 分割并统计细胞核。

本项目是西交利物浦大学暑期本科生科研项目（SURF）的研究成果。

## 处理流程

```text
含噪声的 DAPI 图像（.tif）
        │
        ▼
 1. 降噪   Noise2Void U-Net（CAREamics），256×256 分块，重叠 32 像素
        │
        ▼
 2. 分割   StarDist 2D_versatile_fluo，为每个细胞核生成星凸多边形
        │
        ▼
 标签图 + 带计数的叠加图 + 统计结果
```

## 示例图像结果

仓库自带的 640 × 640 示例图（`input/threshold.tif`）经过降噪和分割后的结果：

| 指标 | 数值 |
| --- | --- |
| 检测到的细胞核 | **316** |
| 平均置信度 | 0.815 |
| 置信度范围 | 0.483 – 0.927 |

输出保存在 `stardist_results/`：标签图、带计数的叠加图和统计文件。

## 模型

降噪模型用 CAREamics 训练（`denoised-model/config/n2v_histology_dapi_full.yml`）：

| 参数 | 取值 |
| --- | --- |
| 算法 | Noise2Void（N2V） |
| 网络结构 | 2D U-Net，深度 2，初始通道 32，带 BatchNorm |
| 图块 / 批大小 | 256 × 256 / 128 |
| 掩码策略 | 遮盖 20% 像素，ROI 11，均匀采样 |
| 数据增强 | XY 翻转、随机 90° 旋转 |
| 训练 | 30 个 epoch，Adam，ReduceLROnPlateau |

## 项目结构

```text
.
├─ run_infer.py            # Noise2Void 降噪 + 前后对比图
├─ stardist_infer.py       # StarDist 分割、叠加图和统计
├─ denoised-model/         # N2V 权重 + 训练配置
├─ stardist-model/         # StarDist 2D_versatile_fluo 权重
├─ input/                  # 示例图像（original.tif、threshold.tif）
├─ output/                 # 降噪结果
└─ stardist_results/       # 标签图、叠加图、统计结果
```

## 快速开始

```bash
pip install careamics stardist tensorflow csbdeep tifffile scikit-image matplotlib pillow
```

**1. 降噪。** 把 `run_infer.py` 开头的 `input_path` 和 `model_path` 改成你自己的路径，然后运行：

```bash
python run_infer.py
```

降噪结果保存为 `output/<文件名>_denoised.tif`，同时会弹出原图和降噪图的对比窗口。

**2. 分割并计数。**

```bash
python stardist_infer.py \
  --image output/threshold_denoised.tif \
  --model stardist-model/2D_versatile_fluo \
  --output stardist_results \
  --prob_thresh 0.5 --nms_thresh 0.4
```

如果 `--model` 不是本地文件夹，StarDist 会自动下载同名的预训练模型。
