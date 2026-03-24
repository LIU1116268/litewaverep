import random
import monai
from os import makedirs
from os.path import join, isfile
from tqdm import tqdm
from time import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from modelmy.mask_decoder import MaskDecoder
from modelmy.mask_decoder_MS import MaskDecoder_MS
from modelmy.prompt_encoder import PromptEncoder
from modelmy.transformer import TwoWayTransformer
from modelmy.GSRepvit import LiteWaveRepViT
import torch.nn.functional as F
import argparse
import sys
from datetime import datetime
import cv2
from datasets.Npzdata import NpzDataset
import os
import numpy as np
def set_seed(seed=2026):
    """完全确定性的随机种子设置（支持单卡/多卡训练）"""
    # 基础随机性
    random.seed(seed)
    np.random.seed(seed)
    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # 环境变量
    os.environ['PYTHONHASHSEED'] = str(seed)
    cv2.setRNGSeed(seed)  # OpenCV
    # 多进程数据加载的辅助函数
    def _init_worker(worker_id):
        worker_seed = seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
    return _init_worker  # 返回用于DataLoader的worker_init_fnprint
# 使用示例
seed = 2026
init_worker = set_seed(seed)
def save_final_output():
    # 获取当前控制台输出的全部内容（适用于PyCharm终端）
    if hasattr(sys.stdout, 'getvalue'):
        final_output = sys.stdout.getvalue()  # 适用于StringIO重定向
    else:
        try:
            # 尝试读取PyCharm控制台缓冲区（需启用终端日志记录）
            from io import StringIO
            final_output = sys.__stdout__.getvalue()
        except:
            final_output = "无法捕获完整输出，请启用日志重定向"
    # 保存到文件
    log_dir = os.path.join("./workdir_litesam","final_logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"final_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    with open(log_path, 'w') as f:
        f.write(final_output)
    print(f"\n最终输出已保存至: {log_path}")
# %%数据，预训练参数

taskname='LiteWaveRepViT '
parser = argparse.ArgumentParser()
parser.add_argument(
    "-data_roots", type=str, nargs='+', default=[

"/home/xyycyc/student/llqcuda0/XSingleAll/CT-Spleen"
    ],
    help="Paths to the npy data roots."
)
parser.add_argument(
    "-pretrained_checkpoint", type=str, default="",
    help="Path to the pretrained Lite-MedSAM checkpoint (optional)."
)
parser.add_argument(
    "-resume", type=str, default="",
    help="Path to the checkpoint to continue training."
)
# f"./workdir_{taskname}/medsam_lite_latest.pth" 添加机会从中断处训练 None
#%%data_
parser.add_argument(
    "-work_dir", type=str, default=f"./workdir_{taskname}",
    help="Path to the working directory where checkpoints and logs will be saved."
)
parser.add_argument(
    "-num_epochs", type=int, default=40,
    help="Number of epochs to train."
)
parser.add_argument(
    "-batch_size", type=int, default=12,
    help="Batch size."
)
parser.add_argument(
    "-patience", type=int, default=100,
    help="Early stopping patience"
)
# %%
parser.add_argument(
    "-num_workers", type=int, default=4,  # 数据加载的并行程度，值越大，数据加载速度越快，但会占用更多的系统资源  16
    help="Number of workers for dataloader."
)
parser.add_argument(
    "-device", type=str, default=("cuda:3" if torch.cuda.is_available() else "cpu"),
    help="Device to train on."
)

parser.add_argument(
    "-bbox_shift", type=int, default=5,  # 在训练过程中对边界框（bounding box）坐标进行随机扰动，以增加数据的多样性。
    help="Perturbation to bounding box coordinates during training."
)
parser.add_argument(
    "-lr", type=float, default=0.00005,
    help="Learning rate."
)
parser.add_argument(
    "-weight_decay", type=float, default=0.01,  # 优化器  设置权重衰减（weight decay）的值。
    help="Weight decay."
)

# %%每种损失的贡献值都为1——所以都相等
parser.add_argument(
    "-iou_loss_weight", type=float, default=1.0,
    # IoU 损失用于衡量预测掩码和真实掩码之间的重叠程度。权重越大，模型在训练时越注重优化 IoU 指标。points
    help="Weight of IoU loss."
)
parser.add_argument(
    "-seg_loss_weight", type=float, default=1.0,
    # 分割损失通常用于衡量预测掩码和真实掩码之间的差异。权重越大，模型越注重优化分割精度
    help="Weight of segmentation loss."
)
parser.add_argument(
    "-ce_loss_weight", type=float, default=1.0,
    # 交叉熵损失用于衡量预测概率分布和真实分布之间的差异。权重越大，模型越注重优化分类精度cuda0
    help="Weight of cross entropy loss."
)
args = parser.parse_args()
# %%data
patience = args.patience
work_dir = args.work_dir
data_roots = args.data_roots
medsam_lite_checkpoint = args.pretrained_checkpoint
num_epochs = args.num_epochs
batch_size = args.batch_size
num_workers = args.num_workers
device = args.device
bbox_shift = args.bbox_shift
lr = args.lr
weight_decay = args.weight_decay
iou_loss_weight = args.iou_loss_weight
seg_loss_weight = args.seg_loss_weight
ce_loss_weight = args.ce_loss_weight
checkpoint = args.resume
makedirs(work_dir, exist_ok=True)
# %%
torch.cuda.empty_cache()  # 使用GPU时取消注释。清除缓存的 box
os.environ["OMP_NUM_THREADS"] = "4"  # export OMP_NUM_THREADS=4
os.environ["OPENBLAS_NUM_THREADS"] = "4"  # export OPENBLAS_NUM_THREADS=4
os.environ["MKL_NUM_THREADS"] = "6"  # export MKL_NUM_THREADS=6
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"  # export VECLIB_MAXIMUM_THREADS=4
os.environ["NUMEXPR_NUM_THREADS"] = "6"  # export NUMEXPR_NUM_THREADS=6
def cal_iou(result, reference):
    '''
    result: 预测的二值分割掩码（通常是 0 和 1）。
    reference: 真实的二值分割掩码（Ground Truth
    '''
    intersection = torch.count_nonzero(torch.logical_and(result, reference), dim=[i for i in range(1, result.ndim)])
    union = torch.count_nonzero(torch.logical_or(result, reference), dim=[i for i in range(1, result.ndim)])
    iou = intersection.float() / union.float()
    return iou.unsqueeze(1)
def _get_grad_norm(model):
    total_norm = 0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** (1. / 2)
    return total_norm

def draw_features(width,height,x,savename):
    fig = plt.figure(figsize=(16, 16))
    fig.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.95, wspace=0.05, hspace=0.05)
    for i in range(width*height):
        plt.subplot(height,width, i + 1)
        plt.axis('off')
        # plt.tight_layout()
        img = x[0, i, :, :]#绘制第一个batch!!!!!!!!!!!!!!!!!!!!!!!
        pmin = np.min(img)
        pmax = np.max(img)
        img = (img - pmin) / (pmax - pmin + 0.000001)
        plt.imshow(img, cmap='gray')
    fig.savefig(savename, dpi=100)
    fig.clf()
    plt.close()
class MedSAM_Lite(nn.Module):
    def __init__(self,
                 image_encoder,
                 mask_decoder,
                 prompt_encoder
                 ):
        super().__init__()
        self.image_encoder = image_encoder
        self.mask_decoder = mask_decoder
        self.prompt_encoder = prompt_encoder
        '''
        low_res_masks：低分辨率分割掩码，形状为 (B, 1, 256, 256)。
        iou_predictions：IoU 预测值，用于评估掩码的质量。
        '''
    def forward(self, image, boxes=None, points=None, masks=None):
        image_embedding= self.image_encoder(image)  # (B, 256, 64, 64)#或者引入fs(Swin Lite)
        if points is not None:  # 这里的9要根据box划分成几乘几来设置
            num = 10
            point_labels = torch.ones(points.shape[0], num + 2, device=points.device)
            point_labels[:, -2:] = 0  # 后两个点标签为 0
            points = (points, point_labels)  # 转换为(points, labels)元组

        sparse_embeddings, dense_embeddings = self.prompt_encoder(
            points=points,
            boxes=boxes,
            masks=masks,
        )

        low_res_masks, iou_predictions = self.mask_decoder(
            image_embeddings=image_embedding,  # (B, 256, 64, 64)
            image_pe=self.prompt_encoder.get_dense_pe(),  # (1, 256, 64, 64)
            sparse_prompt_embeddings=sparse_embeddings,  # (B, 2, 256)
            dense_prompt_embeddings=dense_embeddings,  # (B, 256, 64, 64)
            multimask_output=False,

        )
        return low_res_masks, iou_predictions  # 输出低分辨率掩码和IOU，medsam只有高分辨率

    #处理后还原尺寸
    @torch.no_grad()
    def postprocess_masks(self, masks, new_size, original_size):
        """
        Do cropping and resizing
        """
        # Crop
        masks = masks[:, :, :new_size[0], :new_size[1]]
        # Resize
        masks = F.interpolate(
            masks,
            size=(original_size[0], original_size[1]),
            mode="bilinear",
            align_corners=False,
        )
        return masks
medsam_lite_image_encoder = LiteWaveRepViT()

medsam_lite_prompt_encoder = PromptEncoder(
    embed_dim=256,
    image_embedding_size=(64, 64),
    input_image_size=(256, 256),
    mask_in_chans=16
)
medsam_lite_mask_decoder = MaskDecoder_MS(
    num_multimask_outputs=3,
    transformer=TwoWayTransformer(
        depth=2,
        embedding_dim=256,
        mlp_dim=2048,
        num_heads=8,
    ),
    transformer_dim=256,
    iou_head_depth=3,
)
medsam_lite_model = MedSAM_Lite(
    image_encoder=medsam_lite_image_encoder,
    mask_decoder=medsam_lite_mask_decoder,
    prompt_encoder=medsam_lite_prompt_encoder
)
if medsam_lite_checkpoint is not None:
    if isfile(medsam_lite_checkpoint):
        print(f"Finetuning with pretrained weights {medsam_lite_checkpoint}")
        medsam_lite_ckpt = torch.load(
            medsam_lite_checkpoint,
            map_location="cpu"
        )
#加载原始代码
        # medsam_lite_model.load_state_dict(medsam_lite_ckpt, strict=True)
#加载自己训练出来的
        # 移除权重键名中的 'module.' 前缀     有module和目录键
        model_weights = {k.replace('module.', ''): v for k, v in medsam_lite_ckpt["modelmy"].items()}
        medsam_lite_model.load_state_dict(model_weights, strict=True)
    else:
        print(f"Pretrained weights {medsam_lite_checkpoint} not found, training from scratch.")
else:
    print("No pretrained weights provided, training from scratch.teacher_model.train()")
medsam_lite_model = medsam_lite_model.to(device)
# %%print
print(f"MedSAM Lite size: {sum(p.numel() for p in medsam_lite_model.parameters())}")
#%%
from torch.utils.flop_counter import FlopCounterMode
def calculate_flops(model, input_size=(1, 3, 256, 256)):
    model.eval()
    inputs = torch.randn(input_size).to(device)

    flop_counter = FlopCounterMode(model, depth=1)
    with flop_counter:
        _ = model(inputs)

    total_flops = flop_counter.get_total_flops()
    return total_flops / 1e9  # 转换为GigaFLOPs
# 示例调用
flops = calculate_flops(medsam_lite_model)#编码器的浮点运算次数.image_encoder
print(f"FLOPs: {flops:.2f}G")
#%%最初
optimizer = optim.AdamW(
    medsam_lite_model.parameters(),
    lr=lr,
    betas=(0.9, 0.999),
    eps=1e-08,  # 防止分母为零
    weight_decay=weight_decay,
)

lr_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.9,  # 动量参数
    patience=5,  # 数值稳定性参数
    cooldown=0
)
seg_loss = monai.losses.DiceLoss(sigmoid=True, squared_pred=True, reduction='mean')  # 衡量分割结果与真实标签的相似度。默认为 1.0
ce_loss = nn.BCEWithLogitsLoss(reduction='mean')  # 衡量模型输出的概率分布与真实标签的差异。
iou_loss = nn.MSELoss(reduction='mean')  # 衡量分割结果的 IoU（交并比）与目标值的差异

from surface_distance import metrics as surface_metrics
def compute_nsd(gt_np, pred_np, spacing_mm=(1.0, 1.0), tolerance_mm=3.0):
    """
    计算2D归一化表面距离（NSD）
    增强版本：处理空掩码情况
    """
    # 确保输入为布尔类型
    mask_gt = gt_np.astype(bool)
    mask_pred = pred_np.astype(bool)

    # 处理空掩码情况
    gt_empty = not np.any(mask_gt)
    pred_empty = not np.any(mask_pred)

    if gt_empty and pred_empty:
        # 两者都为空：完美匹配
        return 1.0
    elif gt_empty or pred_empty:
        # 只有一个为空：完全不匹配
        return 0.0

    try:
        # 计算表面距离
        surface_distances = surface_metrics.compute_surface_distances(
            mask_gt, mask_pred, spacing_mm
        )

        # 计算表面重叠率
        overlap_gt, overlap_pred = surface_metrics.compute_surface_overlap_at_tolerance(
            surface_distances, tolerance_mm
        )

        # NSD = 平均重叠率
        nsd_score = (overlap_gt + overlap_pred) / 2
        return nsd_score

    except Exception as e:
        print(f"NSD计算错误: {e}")
        return 0.0  # 出错时返回0

from sklearn.metrics import confusion_matrix
def evaluate_model(model, dataloader, device, metrics=('nsd', 'dice', 'miou', 'accuracy', 'sensitivity', 'specificity'), return_std=False):
    model.eval()
    results = {metric: [] for metric in metrics}
    # 用于收集所有预测和真实标签
    all_preds = []
    all_gts = []

    with torch.no_grad():
        for batch in tqdm(dataloader):
            # 数据加载与预测
            image = batch["image"].to(device)
            gt2D = batch["gt2D"].to(device)
            boxes = batch["bboxes"].to(device)

            # 模型预测
            pred_mask, _ = model(image, boxes)
            pred_mask = (torch.sigmoid(pred_mask) > 0.5).float()

            # 转换为CPU numpy数组
            gt_np = gt2D.cpu().numpy().astype(np.uint8)
            pred_np = pred_mask.cpu().numpy().astype(np.uint8)

            # 收集所有预测和真实标签
            all_preds.extend(pred_np.flatten())
            all_gts.extend(gt_np.flatten())

            # NSD计算（保持原有逻辑）
            if 'nsd' in metrics:
                gt_np_squeezed = np.squeeze(gt_np)
                pred_np_squeezed = np.squeeze(pred_np)
                nsd = compute_nsd(gt_np_squeezed, pred_np_squeezed, spacing_mm=(1, 1), tolerance_mm=3.0)
                results['nsd'].append(nsd)

    # 转换为numpy数组并reshape
    all_preds = np.array(all_preds).reshape(-1)
    all_gts = np.array(all_gts).reshape(-1)

    # 应用阈值
    y_pre = np.where(all_preds >= 0.5, 1, 0)  # 使用0.5作为阈值
    y_true = np.where(all_gts >= 0.5, 1, 0)

    # 计算混淆矩阵
    confusion = confusion_matrix(y_true, y_pre)
    TN, FP, FN, TP = confusion[0, 0], confusion[0, 1], confusion[1, 0], confusion[1, 1]

    # 根据选择的指标计算结果
    if 'dice' in metrics:
        dice = float(2 * TP) / float(2 * TP + FP + FN) if float(2 * TP + FP + FN) != 0 else 0
        results['dice'] = [dice]  # 转换为列表形式以保持一致性

    if 'miou' in metrics:
        miou = float(TP) / float(TP + FP + FN) if float(TP + FP + FN) != 0 else 0
        results['miou'] = [miou]  # 转换为列表形式以保持一致性

    if 'accuracy' in metrics:
        accuracy = float(TN + TP) / float(np.sum(confusion)) if float(np.sum(confusion)) != 0 else 0
        results['accuracy'] = [accuracy]  # 转换为列表形式以保持一致性

    # 添加 sensitivity 和 specificity 计算
    if 'sensitivity' in metrics:
        sensitivity = float(TP) / float(TP + FN) if float(TP + FN) != 0 else 0
        results['sensitivity'] = [sensitivity]  # 转换为列表形式以保持一致性

    if 'specificity' in metrics:
        specificity = float(TN) / float(TN + FP) if float(TN + FP) != 0 else 0
        results['specificity'] = [specificity]  # 转换为列表形式以保持一致性

    # 结果统计
    output = {}
    for metric in metrics:
        if metric in results and len(results[metric]) > 0:
            mean_val = np.mean(results[metric])
            if return_std:
                std_val = np.std(results[metric])
                output[metric] = f"{mean_val:.4f} ± {std_val:.4f}"
            else:
                output[metric] = mean_val
        else:
            output[metric] = 0.0  # 如果没有计算该指标，返回0

    return output

def visualize_predictions(model, dataloader, device, num_samples=5, fixed_indices=None):
    """可视化模型预测结果（仅展示不保存）
    参数:
        modelmy: 训练好的模型
        dataloader: 验证集数据加载器
        device: 计算设备 (如 'cuda:0')
        num_samples: 要显示的样本数
        fixed_indices: 指定固定样本的索引列表
    """
    model.eval()
    plt.ion()  # 启用交互模式
    with torch.no_grad():
        # 确定要显示的样本索引
        target_indices = fixed_indices[:num_samples] if fixed_indices else range(num_samples)

        for i, batch in enumerate(dataloader):
            if i not in target_indices:
                continue
            # 获取数据
            image = batch["image"].to(device)
            gt2D = batch["gt2D"].to(device)
            boxes = batch["bboxes"].to(device)

            # 预测
            pred_mask, _ = model(image, boxes)
            pred_mask = (torch.sigmoid(pred_mask) > 0.5).float()

            # 创建可视化窗口
            fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 12))

            # 显示输入图像
            ax1.imshow(image[0].cpu().permute(1, 2, 0))
            ax1.set_title(f"Input Image (Index: {i})")
            ax1.axis('off')

            # 显示真实掩码
            ax2.imshow(gt2D[0].cpu().squeeze(), cmap='gray')
            ax2.set_title("Ground Truth Mask")
            ax2.axis('off')

            # 显示预测掩码
            ax3.imshow(pred_mask[0].cpu().squeeze(), cmap='gray')
            ax3.set_title("Predicted Mask")
            ax3.axis('off')

            plt.tight_layout()
            plt.show()
            plt.pause(1)  # 暂停1秒确保图像显示

    plt.ioff()  # 关闭交互模式
# %%均匀划分比例
from typing import List, Dict, Tuple
from collections import defaultdict
def load_pre_split_datasets(data_roots: List[str]) -> Tuple[List[str], List[str], List[str]]:
    """
    加载预划分的数据集文件夹路径（自动识别包含train/val/test的目录）

    参数:
        data_roots: 可能包含数据集目录的根路径列表

    返回:
        (train_dirs, val_dirs, test_dirs) 三个文件夹路径列表

    异常:
        如果目录结构不符合要求会抛出ValueError
    """
    REQUIRED_SUBDIRS = {'train', 'val', 'test'}
    split_dirs = defaultdict(list)

    for root in data_roots:
        root = os.path.normpath(root)
        if not os.path.isdir(root):
            continue  # 跳过无效路径但不报错

        # 情况1：当前目录就是数据集根目录（包含train/val/test子目录）
        subdirs = set(os.listdir(root))
        if REQUIRED_SUBDIRS.issubset(subdirs):
            for split in REQUIRED_SUBDIRS:
                split_dirs[split].append(os.path.join(root, split))
            continue

        # 情况2：递归查找子目录中的数据集目录
        for dirpath, dirnames, _ in os.walk(root):
            for dirname in dirnames:
                full_path = os.path.join(dirpath, dirname)
                if set(os.listdir(full_path)) >= REQUIRED_SUBDIRS:
                    for split in REQUIRED_SUBDIRS:
                        split_dirs[split].append(os.path.join(full_path, split))

    # 验证是否找到有效路径
    if not all(split_dirs.values()):
        raise ValueError(
            f"未找到有效的预划分数据集目录\n"
            f"要求结构: 包含 {REQUIRED_SUBDIRS} 子目录的文件夹"
        )

    return split_dirs['train'], split_dirs['val'], split_dirs['test']
# 使用示例
try:
    train_dirs, val_dirs, test_dirs = load_pre_split_datasets(args.data_roots)
    # 初始化Dataset（直接传递文件夹路径）
    state = False
    train_dataset = NpzDataset(train_dirs, data_aug=True, limit_samples=state, max_samples_per_path=150)
    val_dataset = NpzDataset(val_dirs, data_aug=False, limit_samples=state, max_samples_per_path=50)
    test_dataset = NpzDataset(test_dirs, data_aug=False, limit_samples=state, max_samples_per_path=50)
except ValueError as e:
    print(f"数据加载失败: {str(e)}")

#%%
print("Number of training samples: ", len(train_dataset))  # 打印训练样本数量
train_loader = DataLoader(  # 创建训练数据加载器
    train_dataset,
    batch_size=args.batch_size,
    shuffle=True,
    num_workers=args.num_workers,
    pin_memory=True,
    worker_init_fn=init_worker,  # 注入子进程随机控制
)
# 创建数据加载器
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False,sampler=torch.utils.data.SequentialSampler(test_dataset))
#%%
# 从中断处训练
if checkpoint and isfile(checkpoint):
    print(f"Resuming from checkpoint {checkpoint}")
    checkpoint = torch.load(checkpoint)
    medsam_lite_model.load_state_dict(checkpoint["modelmy"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    start_epoch = checkpoint["epoch"]
    best_loss = checkpoint["best_loss_val"]
    epochs_since_improvement = checkpoint["epochs_since_improvement"]
    print(f"Loaded checkpoint from epoch {start_epoch}")
else:
    start_epoch = 0
    best_loss = 1e10
    epochs_since_improvement = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
# %%
train_losses= []  # 记录损失用于绘图
grad_history = []
#%%
import matplotlib.patches as patches
import matplotlib.pyplot as plt
def visualize_sample_with_bbox(image, gt_mask, bbox, title="Sample Visualization"):
    """
    可视化图像、掩码和边界框

    参数:
        image: 输入图像 tensor (C, H, W)
        gt_mask: 真实掩码 tensor (1, H, W)
        bbox: 边界框 tensor (1, 4) 格式为 [x_min, y_min, x_max, y_max]
        title: 图像标题
    """
    # 转换为numpy并调整维度
    image_np = image.cpu().permute(1, 2, 0).numpy()
    if image_np.shape[2] == 1:  # 灰度图
        image_np = np.repeat(image_np, 3, axis=2)

    mask_np = gt_mask.cpu().squeeze().numpy()
    bbox_np = bbox.cpu().squeeze().numpy()

    # 创建画布
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 显示原始图像
    axes[0].imshow(image_np)
    axes[0].set_title("Input Image")
    axes[0].axis('off')

    # 显示图像+边界框
    axes[1].imshow(image_np)
    # 绘制边界框
    rect = patches.Rectangle(
        (bbox_np[0], bbox_np[1]),
        bbox_np[2] - bbox_np[0],
        bbox_np[3] - bbox_np[1],
        linewidth=2, edgecolor='r', facecolor='none'
    )
    axes[1].add_patch(rect)
    axes[1].set_title("Image with BBox")
    axes[1].axis('off')

    # 显示掩码
    axes[2].imshow(mask_np, cmap='gray')
    axes[2].set_title("Ground Truth Mask")
    axes[2].axis('off')

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()
#%%
for epoch in range(start_epoch + 1, num_epochs+1):
    if epochs_since_improvement > patience:
        print("Early Stopped")
        break
    epoch_loss = [1e10 for _ in range(len(train_loader))]
    epoch_start_time = time()
    pbar = tqdm(train_loader)
    medsam_lite_model.train()
    epoch_losses = []  # 用于记录每个epoch的平均损失
    visualize = True
    for step, batch in enumerate(pbar):
        image = batch["image"]
        gt2D = batch["gt2D"]
        boxes = batch["bboxes"]#box torch.Size([4, 1, 1, 4])    bboxes  coords
        points = batch["coords"]

        optimizer.zero_grad()
        image, gt2D, boxes,points = image.to(device), gt2D.to(device), boxes.to(device), points.to(device)
        logits_pred, iou_pred = medsam_lite_model(image=image, boxes=boxes,points=None,masks=None)  # prompt
        """
            image = image,
            boxes = None,
            points = points,#可为Noneponts
            masks = None,
        """
        l_seg = seg_loss(logits_pred, gt2D)  # 分割损失
        l_ce = ce_loss(logits_pred, gt2D.float())  # 计算交叉熵损失
        mask_loss = seg_loss_weight * l_seg + ce_loss_weight * l_ce  # 将分割损失和交叉熵损失加权求和，得到最终的 mask 损失

        iou_gt = cal_iou(torch.sigmoid(logits_pred) > 0.5, gt2D.bool())  # 计算预测的 mask 和 ground truth 之间的 IoU 值
        l_iou = iou_loss(iou_pred, iou_gt)  # IOU损失
        loss = mask_loss + iou_loss_weight * l_iou  # 将 mask 损失和 IoU 损失加权求和，得到最终的总损失

        epoch_loss[step] = loss.item()
        loss.backward()
        #%%新增梯度裁剪
        obs_grad_norm = _get_grad_norm(medsam_lite_model)
        grad_history.append(obs_grad_norm)
        clip_value = np.percentile(grad_history, 90)
        torch.nn.utils.clip_grad_norm_(medsam_lite_model.parameters(), clip_value)
        #%%
        optimizer.step()
        optimizer.zero_grad()
        pbar.set_description(f"Epoch {epoch} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}, loss: {loss.item():.4f}")
#%%
    # validation loop deterministic to improve reproducibility
    rng_state = random.getstate()
    np_rng_state = np.random.get_state()
    torch_rng_state = torch.get_rng_state()
    if torch.cuda.is_available():
        torch_cuda_rng_state = torch.cuda.get_rng_state()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
#%%
    medsam_lite_model.eval()
    val_loss = []
    with torch.no_grad():
        for val_batch in val_loader:  # 需确保val_loader已定义
            image, gt2D, boxes,points = val_batch["image"].to(device), val_batch["gt2D"].to(device), val_batch["bboxes"].to(device),val_batch["coords"].to(device)
            logits_pred, iou_pred = medsam_lite_model(image=image, boxes=boxes,points=None,masks=None)
            # 使用与训练相同的损失计算方式
            loss = (seg_loss_weight * seg_loss(logits_pred, gt2D) +
                    ce_loss_weight * ce_loss(logits_pred, gt2D.float()) +
                    iou_loss_weight * iou_loss(iou_pred, cal_iou(torch.sigmoid(logits_pred) > 0.5, gt2D.bool())))
            val_loss.append(loss.item())
#%% continue with old random states for training, to make sure that different boxes and slices of the same datapoint get selected
    random.setstate(rng_state)
    np.random.set_state(np_rng_state)
    torch.set_rng_state(torch_rng_state)
    if torch.cuda.is_available():
        torch.cuda.set_rng_state(torch_cuda_rng_state)

    epoch_end_time = time()
    val_loss_avg = sum(val_loss) / len(val_loss)
    epoch_loss_reduced = sum(epoch_loss) / len(epoch_loss)  # 计算当前 epoch 的平均损失
    train_losses.append(epoch_loss_reduced)  # 存储 epoch 的平均损失
    lr_scheduler.step(epoch_loss_reduced)  # 调整学习率
    model_weights = medsam_lite_model.state_dict()
    epochs_since_improvement = 0 if val_loss_avg < best_loss else epochs_since_improvement + 1

    checkpoint = {
        "modelmy": model_weights,
        "epoch": epoch,
        "optimizer": optimizer.state_dict(),
        "loss": epoch_loss_reduced,
        "best_loss_val": val_loss_avg if val_loss_avg < best_loss else best_loss,
        "epochs_since_improvement": epochs_since_improvement,
        "rng_state": random.getstate(),
        "np_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        checkpoint["torch_cuda_rng_state"] = torch.cuda.get_rng_state()
    torch.save(checkpoint, join(work_dir, "medsam_lite_latest.pth"))
    if val_loss_avg < best_loss:
        print(f"New best val loss in epoch {epoch}: before:{best_loss:.4f} now:{val_loss_avg:.4f}->->train:{epoch_loss_reduced:.4f}")
        best_loss = val_loss_avg
        checkpoint["best_loss_val"] = best_loss
        torch.save(checkpoint, join(work_dir, "medsam_lite_best_val.pth"))

    # %% plot loss
plt.plot(train_losses)
plt.title("Dice + Binary Cross Entropy + IoU Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.savefig(join(work_dir, "train_loss.png"))
plt.close()
#%%  加载验证最好模型
final_model_path = join(work_dir, "medsam_lite_best_val.pth")  # 早停生成的最终模型medsam_lite_best_val.pth
if os.path.exists(final_model_path):
    checkpoint = torch.load(final_model_path, map_location=device)
    medsam_lite_model.load_state_dict(checkpoint["modelmy"])
    print(f"Loaded early-stopped modelmy from epoch {checkpoint['epoch']}, "
          f"best_loss_val={checkpoint['best_loss_val']:.4f}")  # 显示早停关键指标
else:
    raise FileNotFoundError("Early-stopped modelmy not found. Check training logs.")

metrics = evaluate_model(
    model=medsam_lite_model,
    dataloader=test_loader,
    device=device,
    metrics=['nsd', 'dice', 'miou','accuracy','sensitivity', 'specificity'],
    return_std=True
)
print("Test for Val Best Metrics (Early-stopped):", metrics)
#%%   加载最近模型
final_model_path = join(work_dir, "medsam_lite_latest.pth")
if os.path.exists(final_model_path):
    checkpoint = torch.load(final_model_path, map_location=device)
    medsam_lite_model.load_state_dict(checkpoint["modelmy"])
    print(f"Loaded latest modelmy from epoch {checkpoint['epoch']}, "
          f"best_loss_val={checkpoint['best_loss_val']:.4f}")  # 显示早停关键指标
else:
    raise FileNotFoundError("Early-stopped modelmy not found. Check training logs.")
metrics = evaluate_model(
    model=medsam_lite_model,
    dataloader=test_loader,
    device=device,
    metrics=['nsd', 'dice', 'miou','accuracy','sensitivity', 'specificity'],
    return_std=True
)
print("Test for Latest Metrics (Early-stopped):", metrics)

