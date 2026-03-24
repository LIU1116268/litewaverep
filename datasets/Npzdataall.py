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

# 假设你已经导入了 torchvision 的 transform
from torchvision.transforms import v2
from torchvision import transforms


# =========================================================================
# 警告：外部依赖占位符
# -------------------------------------------------------------------------
# 由于缺少以下函数的定义，你需要在实际运行环境中提供它们。
# 这里仅提供一个空的函数/类定义，以防IDE报错。

def build_shape_sampler(cfg=None):
    """用于随机生成几何形状掩码的占位符函数，替换为你的实际实现。"""

    class ShapeSamplerMock:
        def __call__(self, instance):
            # 返回一个形状正确的零张量作为占位符
            return torch.zeros((1, instance.shape[0], instance.shape[1])).float()

    return ShapeSamplerMock()


def generate_otsu_mask(img_tensor):
    """
    基于Otsu阈值法生成二值掩码的占位符函数。
    输入 img_tensor: (B, C, H, W) 或 (C, H, W) 的张量。
    输出 otsu_mask: (1, H, W) 的浮点张量，值为 0.0 或 1.0。

    一个基于 OpenCV 的简单实现可能如下（需要在 CPU 上运行）：
    """
    # 假设输入是 (1, 3, 256, 256)
    if img_tensor.dim() == 4:
        img_tensor = img_tensor.squeeze(0)

    # 转换为灰度（取平均）并转为 NumPy uint8 格式
    np_img = img_tensor.mean(dim=0).mul(255).byte().numpy()

    # 使用 OpenCV 的 Otsu 阈值法
    _, thresh = cv2.threshold(np_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 转换回 PyTorch 张量，归一化到 [0, 1]，并增加通道维度
    mask_tensor = torch.from_numpy(thresh).float().div(255.0).unsqueeze(0)
    return mask_tensor


# =========================================================================


class NpzDataset(Dataset):
    def __init__(self,
                 data_roots,
                 points=False,
                 crop_image=False,
                 mask=False,
                 randommask=False,
                 image_size=256,
                 bbox_shift=5,
                 data_aug=True,  # 图像增强
                 limit_samples=False,  # 数量限制
                 max_samples_per_path=200,
                 color_aug=False,  # 新增色彩增强开关
                 color_jitter_params={'brightness': 0.4, 'contrast': 0.5, 'saturation': 0.4, 'hue': 0.2},
                 sample_ratio=1.0,  # 默认加载全部数据
                 ratio_seed=2026
                 ):

        # 参数验证
        if limit_samples and max_samples_per_path <= 0:
            raise ValueError("当启用limit_samples时，max_samples_per_path必须为正整数")
        if not 0 < sample_ratio <= 1.0:
            raise ValueError("sample_ratio 必须是(0,1]区间内的浮点数")

        # 统一处理为列表形式并转换为Path对象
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

                    # 应用比例控制
                    if sample_ratio < 1.0:
                        num_samples = int(len(current_files) * sample_ratio)
                        current_files = self.rng.sample(current_files, num_samples)

                    # 应用目录级限制
                    if self.limit_samples:
                        original_file_paths.extend([str(p) for p in current_files[:max_samples_per_path]])
                    else:
                        original_file_paths.extend([str(p) for p in current_files])

        # ------------------ 2. 构建多类别样本索引列表 ------------------
        print("Starting to parse categories from NPZ files...")
        self.samples = []

        for npz_path in tqdm(original_file_paths, desc="Parsing Categories"):
            try:
                npz = np.load(npz_path, 'r', allow_pickle=True)
                gts = npz['gts']

                # 为了提取标签 ID，处理 3D/4D 数据，只取第一个切片
                if len(gts.shape) > 2:
                    gts_check = gts[0, :, :]
                else:
                    gts_check = gts

                label_ids = np.unique(gts_check).tolist()

                # 排除背景标签 0
                if 0 in label_ids:
                    label_ids.remove(0)

                if not label_ids:
                    # 如果 npz 文件中没有非零标签，可以忽略，或者添加一个占位符
                    # 这里选择忽略，因为我们只关心有前景的样本
                    continue

                # 为每个非零类别创建一个样本索引 (npz_path, label_id)
                for label_id in label_ids:
                    self.samples.append((npz_path, int(label_id)))

            except (zipfile.BadZipFile, FileNotFoundError, KeyError, IndexError) as e:
                print(f"Skipping damaged or missing file: {npz_path}. Error: {e}")
                continue

        # 检查最终样本列表
        assert len(self.samples) > 0, "数据集不能为空，没有找到有效的带标签样本"

        print("#" * 20)
        print("Total number of image-category samples: {0:.2f}K".format(
            len(self.samples) / 1e3))
        print("#" * 20)

        # 初始化其他参数
        self.image_size = image_size
        self.target_length = image_size
        self.bbox_shift = bbox_shift
        self.data_aug = data_aug

        self.points = points
        self.crop_image = crop_image
        self.mask = mask
        self.randommask = randommask
        self.num = 5  # 用于点采样的正样本数

        self.categories_map = {
            "CT": 0, "MR": 1, "Endoscopy": 2, "XRay": 3, "X-Ray": 3,
            "PET": 4, "Dermoscopy": 5, "Mammography": 6, "Mammo": 6,
            "US": 7, "OCT": 8, "Fundus": 9, "Microscopy": 10, "Microscope": 10
        }

        # 图像预处理 transform
        self.crop_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize([64, 64],
                              interpolation=transforms.InterpolationMode.BILINEAR,
                              antialias=True)
        ])

        # 外部依赖
        self.shape_sampler = build_shape_sampler(cfg=None)  # cfg 需要根据实际情况传入或调整

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        # 从样本索引中获取路径和目标标签 ID
        npz_file_path, label_id = self.samples[index]

        try:
            # 尝试加载文件
            npz = np.load(npz_file_path, 'r', allow_pickle=True)
        except (zipfile.BadZipFile, FileNotFoundError) as e:
            print(f"Error loading file: {npz_file_path}. Error: {e}")
            # 递归调用，尝试获取下一个有效的样本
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
            # 保持 img_padded 在 [0, 1] 范围
            img_tensor = torch.from_numpy(img_padded).float()
            img_tensor = self.color_jitter(img_tensor)
            img_padded = img_tensor.numpy()

        assert np.max(img_padded) <= 1.0 and np.min(
            img_padded) >= 0.0, 'image should be normalized to [0, 1]'

        # 4. 掩码生成（使用索引中确定的 label_id）
        try:
            # 使用目标 label_id 生成掩码
            gt2D_original = np.uint8(gts == label_id)
            gt2D = cv2.resize(
                gt2D_original,
                (img_resize.shape[1], img_resize.shape[0]),
                interpolation=cv2.INTER_NEAREST
            ).astype(np.uint8)
            gt2D = self.pad_image(gt2D)
        except Exception as e:
            # 如果处理此标签出错（不应该发生，但作为防御性编程）
            return self.__getitem__(random.randint(0, len(self) - 1))

        # 5. 数据增强 (翻转)
        if self.data_aug:
            if random.random() > 0.5:
                # C, H, W -> C, H, W (水平翻转)
                img_padded = np.ascontiguousarray(np.flip(img_padded, axis=-1))
                gt2D = np.ascontiguousarray(np.flip(gt2D, axis=-1))
            if random.random() > 0.5:
                # C, H, W -> C, H, W (垂直翻转)
                img_padded = np.ascontiguousarray(np.flip(img_padded, axis=-2))
                gt2D = np.ascontiguousarray(np.flip(gt2D, axis=-2))

        # 6. 边界框 (BBox) 生成和点采样
        try:
            gt2D = np.uint8(gt2D > 0)
            y_indices, x_indices = np.where(gt2D > 0)

            if y_indices.size == 0:
                # 如果掩码为空，跳过此样本
                raise ValueError("Mask is empty after processing.")

            x_min, x_max = np.min(x_indices), np.max(x_indices)
            y_min, y_max = np.min(y_indices), np.max(y_indices)
            H, W = gt2D.shape

            # 边界框扰动
            x_min = max(0, x_min - random.randint(0, self.bbox_shift))
            x_max = min(W, x_max + random.randint(0, self.bbox_shift))
            y_min = max(0, y_min - random.randint(0, self.bbox_shift))
            y_max = min(H, y_max + random.randint(0, self.bbox_shift))
            bboxes = np.array([x_min, y_min, x_max, y_max])
            instance = np.zeros_like(gt2D)
            instance[y_min:y_max, x_min:x_max] = 1  # 用于 randommask 的实例掩码

            # 点采样
            if self.points:
                y_mask, x_mask = np.where(gt2D > 0)
                y_non_mask, x_non_mask = np.where(gt2D == 0)
                num = self.num  # 正点数

                # 正点采样
                if len(y_mask) < num:
                    pos_points = np.array([[x_mask[i % len(x_mask)], y_mask[i % len(y_mask)]] for i in range(num)])
                else:
                    pos_indices = np.random.choice(len(y_mask), num, replace=False)
                    pos_points = np.array([[x_mask[i], y_mask[i]] for i in pos_indices])

                # 负点采样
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
            # 捕获 bbox 或点采样中的错误
            return self.__getitem__(random.randint(0, len(self) - 1))

        # 7. Crop Image 和 Category Index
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

        # 8. Otsu Mask (阈值)
        if self.mask:
            img_tensor = torch.tensor(img_padded).float().unsqueeze(0)
            # generate_otsu_mask 依赖于你的实现
            otsu_mask = generate_otsu_mask(img_tensor.cpu()).squeeze(0)
        else:
            otsu_mask = torch.zeros((1, 256, 256)).float()

        # 9. Random Mask (二值化)
        if self.randommask:
            # self.shape_sampler 依赖于你的实现
            random_mask = self.shape_sampler(instance).squeeze().unsqueeze(0).numpy()
        else:
            random_mask = torch.zeros((1, 256, 256)).float()

        # 10. 返回最终字典
        return {
            "image":
                torch.tensor(img_padded).float(),  # (3, 256, 256)
            "gt2D":
                torch.tensor(gt2D[None, :, :]).long(),  # (1, 256, 256)
            "coords":
                points,  # (num+2, 2)
            "bboxes":
                torch.tensor(bboxes[None, None, ...]).float(),  # (1, 1, 4)
            "image_name":
                img_name,
            "new_size":
                torch.tensor(np.array([img_resize.shape[0],
                                       img_resize.shape[1]])).long(),
            "original_size":
                torch.tensor(np.array([img.shape[0], img.shape[1]])).long(),
            "image_crop": crops_64,  # (3, 64, 64)
            "category_idx": category_idx,  # int
            "masks": otsu_mask,  # (1, 256, 256)
            "rmasks": torch.tensor(random_mask).float()  # (1, 256, 256)
        }

    # 辅助函数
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
        if len(image.shape) == 3:  ## Pad image
            # 使用 0 填充
            image_padded = np.pad(image, ((0, padh), (0, padw), (0, 0)), mode='constant')
        else:  ## Pad gt mask
            # 使用 0 填充
            image_padded = np.pad(image, ((0, padh), (0, padw)), mode='constant')
        return image_padded