import os
import torch
import numpy as np
from torch.utils.data import Dataset, random_split
from skimage.draw import disk, bezier_curve
from scipy.ndimage import gaussian_filter
import torchvision.transforms.functional as TF
import random


class NoisyMNISTDatasetBinary(Dataset):
    """手写数字图像去噪数据集

    对于训练集，返回噪声图像、原始图像对；
    对于测试集，只返回噪声图像
    """

    def __init__(self, root_dir, train=True, validation_split=0.2):
        """
        Args:
            root_dir (str): 数据根目录
            train (bool): 是否为训练集
            validation_split (float): 验证集比例
        """
        if train:
            npz_file = os.path.join(root_dir, "train.npz")
        else:
            npz_file = os.path.join(root_dir, "test.npz")

        data = np.load(npz_file)
        self.noise = data['noise']  # shape: (N, H, W)
        self.train = train
        self.validation_split = validation_split

        if self.train:
            self.origin = data['origin']

    def __len__(self):
        return self.noise.shape[0]

    def __getitem__(self, idx):
        # 直接取出后归一化并转 Tensor
        noise = torch.from_numpy(self.noise[idx]).float().unsqueeze(0) / 255.0

        if not self.train:
            return noise

        origin = torch.from_numpy(
            self.origin[idx]).float().unsqueeze(0) / 255.0
        return noise, origin

    def get_train_val_split(self):
        """获取训练集和验证集的划分"""
        if not self.train:
            raise ValueError("只有训练集可以进行划分")

        total_size = len(self)
        val_size = int(total_size * self.validation_split)
        train_size = total_size - val_size

        # 添加固定种子的生成器
        generator = torch.Generator().manual_seed(42)
        train_dataset, val_dataset = random_split(
            self, [train_size, val_size], generator=generator)

        # 对训练集应用数据增强
        augmented_train_dataset = AugmentedTrainDataset(train_dataset)

        return augmented_train_dataset, val_dataset
        # return train_dataset, val_dataset


class AugmentedTrainDataset(Dataset):
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset
        self.augmented_data = []  # 存储所有增强样本的元数据
        self.original_indices = []  # 存储原始样本索引
        
        # 存储原始样本（无增强）
        for i in range(len(base_dataset)):
            self.augmented_data.append(('original', i))
            self.original_indices.append(i)
        
        # 生成几何变换样本（翻转/旋转）
        for i in range(len(base_dataset)):
            transforms = ['flip_lr', 'flip_ud', 'rot90', 'rot180', 'rot270']
            random.shuffle(transforms)
            
            for transform in transforms[:3]:
                self.augmented_data.append((transform, i))
        
        # 生成笔画补丁噪声样本（作为独立增强类型）
        for i in range(len(base_dataset)):
            self.augmented_data.append(('stroke_patch', i))
            
        for i in range(len(base_dataset)):
            self.augmented_data.append(('darken', i))

    def __len__(self):
        return len(self.augmented_data)

    def __getitem__(self, idx):
        transform_type, original_idx = self.augmented_data[idx]
        noise, origin = self.base_dataset[original_idx]
        
        # 转换为numpy进行变换
        noise_np = (noise.squeeze(0) * 255.0).numpy().astype(np.uint8)
        origin_np = (origin.squeeze(0) * 255.0).numpy().astype(np.uint8)
        
        # 应用指定类型的变换
        if transform_type == 'flip_lr':
            noise_np = np.fliplr(noise_np)
            origin_np = np.fliplr(origin_np)
        elif transform_type == 'flip_ud':
            noise_np = np.flipud(noise_np)
            origin_np = np.flipud(origin_np)
        elif transform_type in ['rot90', 'rot180', 'rot270']:
            k = 1 if transform_type == 'rot90' else (2 if transform_type == 'rot180' else 3)
            noise_np = np.rot90(noise_np, k=k)
            origin_np = np.rot90(origin_np, k=k)
        elif transform_type == 'stroke_patch':
            # 仅对噪声图像应用笔画补丁
            noise_np = self._add_stroke_patches(noise_np.copy())
        elif transform_type == 'darken':
            noise_np = noise_np.copy() * (np.random.rand() * 0.6 + 0.1)
        
        # 确保数组是连续的
        noise_np = noise_np.copy()
        origin_np = origin_np.copy()
        
        # 转换回tensor
        noise = torch.from_numpy(noise_np).float().unsqueeze(0) / 255.0
        origin = torch.from_numpy(origin_np).float().unsqueeze(0) / 255.0
        
        return noise, origin

    # 保持_add_stroke_patches方法不变
    def _add_stroke_patches(self, image_array):
        """在图像笔画上添加随机大小的黑色补丁（独立增强）"""
        patch_params = {
            'num_patches': 2,
            'min_patch_size': 4,
            'max_patch_size': 6,
            'stroke_threshold': 90
        }

        num_patches = patch_params['num_patches']
        min_patch_size = patch_params['min_patch_size']
        max_patch_size = patch_params['max_patch_size']
        stroke_threshold = patch_params['stroke_threshold']

        # 函数的核心逻辑
        modified_image = image_array.copy()
        stroke_coords = np.argwhere(image_array > stroke_threshold)
        if stroke_coords.shape[0] == 0:
            return modified_image
        num_stroke_pixels = stroke_coords.shape[0]
        if num_stroke_pixels < num_patches:
            num_patches = num_stroke_pixels
        patch_center_indices = np.random.choice(num_stroke_pixels, size=num_patches, replace=False)
        patch_centers = stroke_coords[patch_center_indices]
        height, width = image_array.shape
        for r_center, c_center in patch_centers:
            current_patch_size = random.randint(min_patch_size, max_patch_size)
            patch_radius = current_patch_size // 2
            r_start = max(0, r_center - patch_radius)
            r_end = min(height, r_center + patch_radius + 1)
            c_start = max(0, c_center - patch_radius)
            c_end = min(width, c_center + patch_radius + 1)
            modified_image[r_start:r_end, c_start:c_end] = np.random.rand(r_end - r_start, c_end - c_start)
        return modified_image