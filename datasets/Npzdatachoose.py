import numpy as np
import torch
import random
from torch.utils.data import Dataset
from pathlib import Path
from tqdm import tqdm
import cv2
import zipfile
import os
from os.path import basename

from torchvision.transforms import v2
from torchvision import transforms

def build_shape_sampler(cfg=None):
    """用于随机生成几何形状掩码的占位符函数，替换为你的实际实现。"""

    class ShapeSamplerMock:
        def __call__(self, instance):
            return torch.zeros((1, instance.shape[0], instance.shape[1])).float()

    return ShapeSamplerMock()


def generate_otsu_mask(img_tensor):
    """
    基于Otsu阈值法生成二值掩码的占位符函数。
    """
    if img_tensor.dim() == 4:
        img_tensor = img_tensor.squeeze(0)
    np_img = img_tensor.mean(dim=0).mul(255).byte().numpy()
    _, thresh = cv2.threshold(np_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask_tensor = torch.from_numpy(thresh).float().div(255.0).unsqueeze(0)
    return mask_tensor

# 可以指定只加载某几个标签（比如只加载标签 1、3），精准控制数据集。
# =========================================================================
class NpzDataset(Dataset):
    def __init__(self,
                 data_roots,
                 target_labels=None,  # <<<<<<<<<<<<<<< 新增：目标像素值列表
                 points=False,
                 crop_image=False,
                 mask=False,
                 randommask=False,
                 image_size=256,
                 bbox_shift=5,
                 data_aug=True,
                 limit_samples=False,
                 max_samples_per_path=200,
                 color_aug=False,
                 color_jitter_params={'brightness': 0.4, 'contrast': 0.5, 'saturation': 0.4, 'hue': 0.2},
                 sample_ratio=1.0,
                 ratio_seed=2026
                 ):

        # 参数验证
        if limit_samples and max_samples_per_path <= 0:
            raise ValueError("当启用limit_samples时，max_samples_per_path必须为正整数")
        if not 0 < sample_ratio <= 1.0:
            raise ValueError("sample_ratio 必须是(0,1]区间内的浮点数")

        # 目标标签处理
        if target_labels is None:
            self.target_labels = None  # 加载所有非零标签
        elif isinstance(target_labels, (list, tuple, set)) and all(isinstance(x, int) for x in target_labels):
            # 将列表转换为集合，以便快速查找
            self.target_labels = set(target_labels)
        else:
            raise TypeError("target_labels 必须是整数的列表、元组或集合，或者为 None")

        # 统一处理 data_roots
        if isinstance(data_roots, str):
            data_roots = [Path(data_roots)]
        elif isinstance(data_roots, (list, tuple)):
            data_roots = [Path(root) for root in data_roots]
        else:
            raise TypeError("data_roots 必须是字符串或路径列表")

        # 初始化数据集属性
        self.sample_ratio = sample_ratio
        self.ratio_seed = ratio_seed
        self.rng = random.Random(ratio_seed)
        self.data_roots = data_roots
        self.max_samples = max_samples_per_path
        self.color_aug = color_aug
        self.limit_samples = limit_samples

        if color_aug:
            self.color_jitter = v2.ColorJitter(**color_jitter_params)

        # ------------------ 1. 收集原始文件路径 ------------------
        original_file_paths = []
        for root in self.data_roots:
            root = root.resolve()
            if root.is_file() and root.suffix == '.npz':
                original_file_paths.append(str(root))
            elif root.is_dir():
                npz_dirs = set()
                for p in root.rglob('*.npz'):
                    npz_dirs.add(str(p.parent))

                for npz_dir in sorted(npz_dirs):
                    current_files = sorted(Path(npz_dir).glob('*.npz'), key=lambda x: x.name)

                    if sample_ratio < 1.0:
                        num_samples = int(len(current_files) * sample_ratio)
                        current_files = self.rng.sample(current_files, num_samples)

                    if self.limit_samples:
                        original_file_paths.extend([str(p) for p in current_files[:max_samples_per_path]])
                    else:
                        original_file_paths.extend([str(p) for p in current_files])

        # ------------------ 2. 构建多类别样本索引列表 (包含过滤逻辑) ------------------
        print("Starting to parse categories from NPZ files...")
        self.samples = []

        for npz_path in tqdm(original_file_paths, desc="Parsing Categories"):
            try:
                npz = np.load(npz_path, 'r', allow_pickle=True)
                gts = npz['gts']

                if len(gts.shape) > 2:
                    gts_check = gts[0, :, :]
                else:
                    gts_check = gts

                label_ids = np.unique(gts_check).tolist()

                # 排除背景标签 0
                if 0 in label_ids:
                    label_ids.remove(0)

                # <<<<<<<<<<<<<<< 核心过滤逻辑 >>>>>>>>>>>>>>>
                filtered_labels = label_ids
                if self.target_labels is not None:
                    # 仅保留在 target_labels 列表中的标签
                    filtered_labels = [lid for lid in label_ids if lid in self.target_labels]
                # <<<<<<<<<<<<<<< 核心过滤逻辑 >>>>>>>>>>>>>>>

                if not filtered_labels:
                    continue

                # 为每个筛选后的非零类别创建一个样本索引 (npz_path, label_id)
                for label_id in filtered_labels:
                    self.samples.append((npz_path, int(label_id)))

            except (zipfile.BadZipFile, FileNotFoundError, KeyError, IndexError) as e:
                print(f"Skipping damaged or missing file: {npz_path}. Error: {e}")
                continue

        # 检查最终样本列表
        assert len(self.samples) > 0, "数据集不能为空，没有找到有效的带标签样本"

        print("#" * 20)
        print("Total number of image-category samples: {0:.2f}K".format(
            len(self.samples) / 1e3))
        if self.target_labels is not None:
            print(f"Filtered by target labels: {self.target_labels}")
        print("#" * 20)

        # 初始化其他参数 (保持不变)
        self.image_size = image_size
        self.target_length = image_size
        self.bbox_shift = bbox_shift
        self.data_aug = data_aug
        self.points = points
        self.crop_image = crop_image
        self.mask = mask
        self.randommask = randommask
        self.num = 5

        self.categories_map = {
            "CT": 0, "MR": 1, "Endoscopy": 2, "XRay": 3, "X-Ray": 3,
            "PET": 4, "Dermoscopy": 5, "Mammography": 6, "Mammo": 6,
            "US": 7, "OCT": 8, "Fundus": 9, "Microscopy": 10, "Microscope": 10
        }

        self.crop_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize([64, 64],
                              interpolation=transforms.InterpolationMode.BILINEAR,
                              antialias=True)
        ])
        self.shape_sampler = build_shape_sampler(cfg=None)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        # 从样本索引中获取路径和目标标签 ID
        npz_file_path, label_id = self.samples[index]

        try:
            npz = np.load(npz_file_path, 'r', allow_pickle=True)
        except (zipfile.BadZipFile, FileNotFoundError) as e:
            print(f"Error loading file: {npz_file_path}. Error: {e}")
            return self.__getitem__(random.randint(0, len(self) - 1))

        img_name = basename(npz_file_path).split(".")[0]
        gts = npz['gts']
        img = npz['imgs']

        # 1. 3D/4D 图像切片处理
        if len(gts.shape) > 2:
            i = random.randint(0, gts.shape[0] - 1)
            img = img[i, :, :]
            gts = gts[i, :, :]
            img_3c = np.repeat(img[:, :, None], 3, axis=-1)
            img_resize = self.resize_longest_side(img_3c)
        else:
            if len(img.shape) < 3:
                img_3c = np.repeat(img[:, :, None], 3, axis=-1)
            else:
                img_3c = img
            img_resize = self.resize_longest_side(img_3c)

        gts = np.uint16(gts)

        # 2. 图像预处理 (归一化, 填充)
        img_resize = (img_resize - img_resize.min()) / np.clip(
            img_resize.max() - img_resize.min(), a_min=1e-8,
            a_max=None)
        img_padded = self.pad_image(img_resize)
        img_padded = np.transpose(img_padded, (2, 0, 1))

        # 3. 色彩增强
        if self.color_aug:
            img_tensor = torch.from_numpy(img_padded).float()
            img_tensor = self.color_jitter(img_tensor)
            img_padded = img_tensor.numpy()

        assert np.max(img_padded) <= 1.0 and np.min(
            img_padded) >= 0.0, 'image should be normalized to [0, 1]'

        # 4. 掩码生成（使用索引中确定的 label_id）
        # 这一步保持不变，因为 self.samples 已经保证了 label_id 是目标类别之一
        try:
            gt2D_original = np.uint8(gts == label_id)
            gt2D = cv2.resize(
                gt2D_original,
                (img_resize.shape[1], img_resize.shape[0]),
                interpolation=cv2.INTER_NEAREST
            ).astype(np.uint8)
            gt2D = self.pad_image(gt2D)
        except Exception as e:
            return self.__getitem__(random.randint(0, len(self) - 1))

        # 5. 数据增强 (翻转) (保持不变)
        if self.data_aug:
            if random.random() > 0.5:
                img_padded = np.ascontiguousarray(np.flip(img_padded, axis=-1))
                gt2D = np.ascontiguousarray(np.flip(gt2D, axis=-1))
            if random.random() > 0.5:
                img_padded = np.ascontiguousarray(np.flip(img_padded, axis=-2))
                gt2D = np.ascontiguousarray(np.flip(gt2D, axis=-2))

        # 6. 边界框 (BBox) 生成和点采样 (保持不变)
        try:
            gt2D = np.uint8(gt2D > 0)
            y_indices, x_indices = np.where(gt2D > 0)

            if y_indices.size == 0:
                raise ValueError("Mask is empty after processing.")

            x_min, x_max = np.min(x_indices), np.max(x_indices)
            y_min, y_max = np.min(y_indices), np.max(y_indices)
            H, W = gt2D.shape

            x_min = max(0, x_min - random.randint(0, self.bbox_shift))
            x_max = min(W, x_max + random.randint(0, self.bbox_shift))
            y_min = max(0, y_min - random.randint(0, self.bbox_shift))
            y_max = min(H, y_max + random.randint(0, self.bbox_shift))
            bboxes = np.array([x_min, y_min, x_max, y_max])
            instance = np.zeros_like(gt2D)
            instance[y_min:y_max, x_min:x_max] = 1

            # 点采样逻辑 (保持不变)
            if self.points:
                y_mask, x_mask = np.where(gt2D > 0)
                y_non_mask, x_non_mask = np.where(gt2D == 0)
                num = self.num

                if len(y_mask) < num:
                    pos_points = np.array([[x_mask[i % len(x_mask)], y_mask[i % len(y_mask)]] for i in range(num)])
                else:
                    pos_indices = np.random.choice(len(y_mask), num, replace=False)
                    pos_points = np.array([[x_mask[i], y_mask[i]] for i in pos_indices])

                if len(y_non_mask) < 2:
                    neg_points = np.array(
                        [[x_non_mask[i % len(x_non_mask)], y_non_mask[i % len(y_non_mask)]] for i in range(2)])
                else:
                    neg_indices = np.random.choice(len(y_non_mask), 2, replace=False)
                    neg_points = np.array([[x_non_mask[i], y_non_mask[i]] for i in neg_indices])

                points = np.vstack([pos_points, neg_points])
                points = torch.tensor(points).float()
            else:
                points = torch.zeros((self.num + 2, 2)).float()

        except Exception as e:
            return self.__getitem__(random.randint(0, len(self) - 1))

        # 7. Crop Image 和 Category Index (保持不变)
        if self.crop_image:
            mt = img_name.split("_")[0]
            if mt == "2D" or mt == "3D":
                mt = img_name.split("_")[1]
            category_idx = self.categories_map.get(mt, 0)

            try:
                y_indices_o, x_indices_o = np.where(gt2D_original > 0)
                x_mino, x_maxo = np.min(x_indices_o), np.max(x_indices_o)
                y_mino, y_maxo = np.min(y_indices_o), np.max(y_indices_o)

                h, w = img_3c.shape[:2]
                x_mino, x_maxo = max(0, x_mino), min(w, x_maxo)
                y_mino, y_maxo = max(0, y_mino), min(h, y_maxo)

                crop_img = img_3c[y_mino:y_maxo, x_mino:x_maxo, :]
                crops_64 = self.crop_transform(crop_img).float()
            except:
                crops_64 = torch.zeros((3, 64, 64)).float()
        else:
            crops_64 = torch.zeros((3, 64, 64)).float()
            category_idx = 0

        # 8. Otsu Mask (阈值) (保持不变)
        if self.mask:
            img_tensor = torch.tensor(img_padded).float().unsqueeze(0)
            otsu_mask = generate_otsu_mask(img_tensor.cpu()).squeeze(0)
        else:
            otsu_mask = torch.zeros((1, 256, 256)).float()

        # 9. Random Mask (二值化) (保持不变)
        if self.randommask:
            random_mask = self.shape_sampler(instance).squeeze().unsqueeze(0).numpy()
        else:
            random_mask = torch.zeros((1, 256, 256)).float()

        # 10. 返回最终字典 (保持不变)
        return {
            "image":
                torch.tensor(img_padded).float(),
            "gt2D":
                torch.tensor(gt2D[None, :, :]).long(),
            "coords":
                points,
            "bboxes":
                torch.tensor(bboxes[None, None, ...]).float(),
            "image_name":
                img_name,
            "new_size":
                torch.tensor(np.array([img_resize.shape[0],
                                       img_resize.shape[1]])).long(),
            "original_size":
                torch.tensor(np.array([img.shape[0], img.shape[1]])).long(),
            "image_crop": crops_64,
            "category_idx": category_idx,
            "masks": otsu_mask,
            "rmasks": torch.tensor(random_mask).float()
        }

    # 辅助函数 (保持不变)
    def resize_longest_side(self, image):
        long_side_length = self.target_length
        oldh, oldw = image.shape[0], image.shape[1]
        scale = long_side_length * 1.0 / max(oldh, oldw)
        newh, neww = oldh * scale, oldw * scale
        neww, newh = int(neww + 0.5), int(newh + 0.5)
        target_size = (neww, newh)
        return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)

    def pad_image(self, image):
        h, w = image.shape[0], image.shape[1]
        padh = self.image_size - h
        padw = self.image_size - w
        if len(image.shape) == 3:
            image_padded = np.pad(image, ((0, padh), (0, padw), (0, 0)), mode='constant')
        else:
            image_padded = np.pad(image, ((0, padh), (0, padw)), mode='constant')
        return image_padded