
# LiteWaveRep-MedSAM: 基于小波门控下采样与混合重参数化半卷积的轻量化医学图像分割模型

本仓库实现了一种高效的医学图像分割模型 **LiteWaveRep-MedSAM**。该项目通过将改进的 **RepViT** 骨干网与自定义的 **MSR-RevConv**（多尺度正则化逆卷积）结合，并利用知识蒸馏技术，在极低的计算开销下实现了接近全量级 MedSAM 的分割精度。

## 🌟 核心创新点

1.  **轻量化编码器**: LiteWaveRepViT
2.  **MSR-RevConv 模块**: 在 Mask Decoder 中引入了多尺度正则化逆卷积，适配医学图像中的细节恢复与全局模糊建模。
3.  **两阶段训练策略**:
    * **阶段 I (蒸馏)**: 将预训练的 `Lite-MedSAM` (TinyViT) 作为教师模型，引导学生模型 (`LiteWaveRepViT`) 学习鲁棒的医学图像嵌入。
    * **阶段 II (微调)**: 合并蒸馏后的权重，在多模态医学数据集上进行端到端的有监督微调。
4.  **多模态适配**: 原生支持 CT, MRI, PET, 超声, X光等 13 种影像模态。

---

## 🛠 环境要求

* **硬件**: 建议 NVIDIA GPU (如 Tesla V100 / RTX 3090)
* **软件**:
    * Python 3.9+
    * PyTorch 2.0+
    * MONAI
    * `surface-distance` (用于计算 NSD 指标，需从源码安装)

---

## 📂 数据准备

项目使用 `.npz` 格式存储医学图像及其掩码（Mask）。

### 1. 数据集结构
建议将不同来源的数据放置在 `DATA_ROOTS` 定义的目录下，脚本会自动递归搜索。

### 2. 自动数据集划分
运行以下脚本，按照 **9:1** 的比例生成训练集和验证集的索引文件：
```bash
python split_dataset.py
```
该脚本会生成 `datasplit/train.csv` 和 `datasplit/val.csv`，并确保各子文件夹中的样本分布均匀。

---

## 🚀 训练指南

### 步骤 1: 知识蒸馏 (Feature Distillation)
使用教师模型（TinyViT）的特征图指导学生模型（RepViT）。
```bash
python train_distill.py \
    -work_dir ./workdir_distill \
    -batch_size 12 \
    -lr 0.00005 \
    -pretrained_checkpoint ./pretrained/lite_medsam.pth \
    -device cuda:0
```

### 步骤 2: 权重合并与转换
蒸馏完成后，需要提取学生模型的编码器权重，并与预训练的 Prompt Encoder 及 Mask Decoder 权重合并。
```bash
python merge_weights.py \
    --checkpoint ./workdir_distill/medsam_lite_latest_en.pth \
    --weights ./pretrained/model_distilled_init.pth
```

### 步骤 3: 最终微调 (Final Fine-tuning)
在全量数据集上进行带 Prompt（BBox/Points）的有监督训练。
```bash
python train_final.py \
    -work_dir ./workdir_final \
    -lr 0.00001 \
    -batch_size 8 \
    -pretrained_checkpoint ./pretrained/model_distilled_init.pth
```

---

## 📊 评价指标
本项目使用以下指标进行综合评估：
* **Dice**: 衡量分割掩码重叠度。
* **NSD (Normalized Surface Distance)**: 衡量表面匹配精度（医学影像金标准）。
* **mIoU**: 平均交并比。

---

## 🔍 可视化
代码内置了可视化工具，可实时监控训练过程中的 BBox 扰动与分割效果：
* **Input Image**: 原始医学图像。
* **BBox Visual**: 带有随机 `bbox_shift` 扰动的提示框。
* **Predicted Mask**: 模型生成的实时预测。

---

## 💡 引用
本项目基于以下工作开发，请在引用时考虑：
* **MedSAM**: Segment Anything in Medical Images.
* **RepViT**: Revisiting Mobile Real-Time General Purpose Vision Transformer.
* **Lite-MedSAM**: CVPR 2024 Segment Anything in Medical Images on Laptop Challenge.

---
