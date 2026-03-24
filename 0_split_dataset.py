
import os
import random
import pandas as pd
from pathlib import Path
from collections import defaultdict

# 配置参数
random.seed(2026)  # 全局随机种子
TRAIN_RATIO =0.9  # 训练集比例
DATA_ROOTS = [
    "/home/xyycyc/student/llqcuda0/autodl-tmp/MedSAM_data/CT",
    "/home/xyycyc/student/llqcuda0/autodl-tmp/MedSAM_data/CVPR24-PostChallenge-Train",
    "/home/xyycyc/student/llqcuda0/autodl-tmp/MedSAM_data/Dermoscopy",
    "/home/xyycyc/student/llqcuda0/autodl-tmp/MedSAM_data/Endoscopy",
    "/home/xyycyc/student/llqcuda0/autodl-tmp/MedSAM_data/Fundus",
    "/home/xyycyc/student/llqcuda0/autodl-tmp/MedSAM_data/Mammography",
    "/home/xyycyc/student/llqcuda0/autodl-tmp/MedSAM_data/Microscopy",
    "/home/xyycyc/student/llqcuda0/autodl-tmp/MedSAM_data/MR-3D",
    "/home/xyycyc/student/llqcuda0/autodl-tmp/MedSAM_data/MR_totalseg_mr",
    "/home/xyycyc/student/llqcuda0/autodl-tmp/MedSAM_data/OCT",
    "/home/xyycyc/student/llqcuda0/autodl-tmp/MedSAM_data/PET-3D",
    "/home/xyycyc/student/llqcuda0/autodl-tmp/MedSAM_data/US",
    "/home/xyycyc/student/llqcuda0/autodl-tmp/MedSAM_data/XRay",
]
def count_total_npz_files():
    """统计所有DATA_ROOTS路径下的npz文件总数"""
    total_count = 0
    for root in DATA_ROOTS:
        root_path = Path(root).absolute()
        count = len(list(root_path.rglob("*.npz")))
        print(f"[Count] {root_path.name}: {count} NPZ files")
        total_count += count
    print(f"\n[Total] All datasets: {total_count} NPZ files")
    return total_count
def split_dataset():
    # 创建输出目录
    os.makedirs("datasplit", exist_ok=True)

    # 0. 先统计总文件数
    total_files = count_total_npz_files()
    # 1. 构建子文件夹到文件的映射字典
    subfolder_map = defaultdict(list)
    for root in DATA_ROOTS:
        root_path = Path(root).absolute()
        # 递归查找所有.npz文件
        for npz_file in root_path.rglob("*.npz"):
            # 获取相对于当前root的子文件夹名（作为分组键）
            rel_path = npz_file.relative_to(root_path)
            subfolder = rel_path.parts[0] if len(rel_path.parts) > 1 else "root"
            subfolder_map[(root_path.name, subfolder)].append(str(npz_file))
    # 2. 对每个子文件夹独立划分
    train_files, val_files = [], []
    for (dataset_name, subfolder), files in subfolder_map.items():
        # 固定子文件夹内的随机性（种子+子文件夹名哈希）
        random.Random(f"{2026}_{subfolder}").shuffle(files)
        split_idx = int(len(files) * TRAIN_RATIO)

        train_files.extend(files[:split_idx])
        val_files.extend(files[split_idx:])
        # 打印划分日志（可选）
        print(f"[Split] {dataset_name}/{subfolder}: "
              f"train={len(files[:split_idx])}, val={len(files[split_idx:])}")

    # 3. 验证总数是否匹配
    assert len(train_files) + len(val_files) == total_files, "文件总数不匹配!"

    # 4. 保存结果
    pd.DataFrame(train_files, columns=['file']).to_csv('datasplit/train.csv', index=False)
    pd.DataFrame(val_files, columns=['file']).to_csv('datasplit/val.csv', index=False)
    pd.DataFrame(train_files + val_files, columns=['file']).to_csv('datasplit/fulldataset.csv', index=False)

if __name__ == "__main__":
    split_dataset()
