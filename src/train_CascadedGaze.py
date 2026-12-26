import os
import random
import glob
import re
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from tqdm import tqdm
import scipy.io as sio

from config import *
from dataset import NoisyMNISTDatasetBinary
from metrics import batch_psnr, batch_ssim, batch_score
from utils import save_model
from visualize import plot_training_curves, visualize_dataset_examples, visualize_results
from early_stopping import EarlyStopping

# 导入UNet网络结构
import sys
from CascadeGaze.CGNet_arch import CascadedGaze


# 设置随机种子
random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    
class SSIMLoss(nn.Module):
    def __init__(self, window_size=11, size_average=True, channel=1):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = channel
        self.window = self.create_window(window_size, channel)

    def gaussian(self, window_size, sigma):
        gauss = torch.exp(torch.tensor([-(x - window_size//2)**2/float(2*sigma**2) for x in range(window_size)]))
        return gauss/gauss.sum()

    def create_window(self, window_size, channel):
        _1D_window = self.gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window

    def forward(self, img1, img2):
        # 确保输入在[0,1]范围
        img1 = torch.clamp(img1, 0, 1)
        img2 = torch.clamp(img2, 0, 1)
        
        if self.window.type() != img1.type():
            self.window = self.window.to(img1.device).type_as(img1)
        
        mu1 = F.conv2d(img1, self.window, padding=self.window_size//2, groups=self.channel)
        mu2 = F.conv2d(img2, self.window, padding=self.window_size//2, groups=self.channel)
        
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = F.conv2d(img1*img1, self.window, padding=self.window_size//2, groups=self.channel) - mu1_sq
        sigma2_sq = F.conv2d(img2*img2, self.window, padding=self.window_size//2, groups=self.channel) - mu2_sq
        sigma12 = F.conv2d(img1*img2, self.window, padding=self.window_size//2, groups=self.channel) - mu1_mu2
        
        C1 = 0.01**2
        C2 = 0.03**2
        
        ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2)) / ((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))
        
        if self.size_average:
            return 1 - ssim_map.mean()  # 返回损失值(1 - SSIM)
        else:
            return 1 - ssim_map.mean(1).mean(1).mean(1)

class L1_Charbonnier_loss(torch.nn.Module):
    """L1 Charbonnierloss."""
    def __init__(self):
        super(L1_Charbonnier_loss, self).__init__()
        self.eps = 1e-6

    def forward(self, X, Y):
        diff = torch.add(X, -Y)
        error = torch.sqrt(diff * diff + self.eps)
        loss = torch.mean(error)
        return loss

# 组合损失函数 - 使用混合损失
l1_Charbonnier_loss = L1_Charbonnier_loss()
ssim_loss = SSIMLoss()
def mixed_loss(pred, target):
    charbonnier = l1_Charbonnier_loss(pred, target)
    ssim = ssim_loss(pred, target)
    # mse = F.mse_loss(pred, target)
    return ssim * 0.5 + charbonnier * 0.5
    # return charbonnier


def validate_model(model, val_loader, criterion):
    """验证模型"""
    model.eval()
    val_loss = 0
    val_psnr = 0
    val_ssim = 0
    val_score = 0
    
    with torch.no_grad():
        for noisy, clean in val_loader:
            noisy = noisy.to(device)
            clean = clean.to(device)
            
            outputs = model(noisy)
            loss = criterion(outputs, clean)
            val_loss += loss.item()
            val_psnr += batch_psnr(outputs, clean)
            val_ssim += batch_ssim(outputs, clean)
            val_score += batch_score(outputs, clean)  # 计算重要score指标
    
    return (val_loss / len(val_loader), 
            val_psnr / len(val_loader),
            val_ssim / len(val_loader), 
            val_score / len(val_loader))


def train_model():
    """训练去噪模型 - 使用优化的训练逻辑"""
    # 创建保存目录
    save_dir = "./checkpoints/"
    save_prefix = "small3d_"
    save_every_epochs = 2  # 保存更频繁以捕获最佳模型
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    last_ckpt = ""
    
    if initial_epoch > 0:
        print(f'resuming by loading epoch {initial_epoch:03d}')
        resume_mode = "continue"
        last_ckpt = os.path.join(save_dir, save_prefix + str(initial_epoch) + '.pth')
    else:
        print(f'intializing model {initial_epoch:03d}')
        resume_mode = "new"
    
    
    
    # 创建数据集并划分训练集和验证集
    full_dataset = NoisyMNISTDatasetBinary(DATA_DIR, train=True)
    train_dataset, val_dataset = full_dataset.get_train_val_split()
    # full_dataset.train_indices = set(train_dataset.indices)
    
    g_train = torch.Generator()
    g_train.manual_seed(int(time.time() * 1000))  # 动态种子
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                              num_workers=4, pin_memory=True, drop_last=False, generator=g_train)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=4, pin_memory=True, drop_last=False)

    # 可视化部分数据集
    # visualize_dataset_examples(train_loader)
    
    # 使用原始网络结构
    
    dn_model = CascadedGaze(
        img_channel=img_channel, 
        width=width, 
        middle_blk_num=middle_blk_num,
        dec_blk_nums=dec_blk_nums,
        GCE_CONVS_nums=GCE_CONVS_nums
    ).to(device)
    
    # 使用混合损失函数
    criterion = mixed_loss
   
    # 优化器
    
    if resume_mode == "continue":
        tmp_ckpt = torch.load(last_ckpt, map_location=device)
        start_epoch = initial_epoch + 1
        
        # 加载模型状态
        pretrained_dict = tmp_ckpt['state_dict']
        model_dict = dn_model.state_dict()
        pretrained_dict_update = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        assert len(pretrained_dict) == len(pretrained_dict_update)
        assert len(pretrained_dict_update) == len(model_dict)
        model_dict.update(pretrained_dict_update)
        dn_model.load_state_dict(model_dict)
        
        # optimizer_dn = optim.SGD(dn_model.parameters(), lr=LEARNING_RATE)
        optimizer_dn = optim.AdamW(dn_model.parameters(), lr=LEARNING_RATE, weight_decay=1e-8, betas=[0.9, 0.9])
        scheduler = ReduceLROnPlateau(
            optimizer_dn,
            mode='max',          # 监控指标越大越好 (因为我们用 val_score)
            factor=0.5,          # 当指标不提升时，学习率乘以 0.5
            patience=15,          # 5 个 epoch 内 val_score 没有提升，就降低学习率
            verbose=True,        # 降低学习率时会在控制台打印信息
            min_lr=1e-4,
            threshold=EARLY_STOPPING_MIN_DELTA
        )
        
    elif resume_mode == "new":
        start_epoch = 1
        optimizer_dn = optim.AdamW(dn_model.parameters(), lr=LEARNING_RATE, weight_decay=1e-8, betas=[0.9, 0.9])
        scheduler = ReduceLROnPlateau(
            optimizer_dn,
            mode='max',          # 监控指标越大越好 (因为我们用 val_score)
            factor=0.5,          # 当指标不提升时，学习率乘以 0.5
            patience=15,          # 5 个 epoch 内 val_score 没有提升，就降低学习率
            verbose=True,        # 降低学习率时会在控制台打印信息
            threshold=EARLY_STOPPING_MIN_DELTA
        )
    
    # 初始化早停机制
    early_stopping = EarlyStopping(patience=EARLY_STOPPING_PATIENCE, min_delta=EARLY_STOPPING_MIN_DELTA)
    
    print(f"Training dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(val_dataset)}")
    print(f"Training with batch size: {BATCH_SIZE}")
    print(f"Total batches per epoch: {len(train_loader)}")
    print(f"开始训练，设备: {device}")
    print(f"初始学习率: {LEARNING_RATE}")
    
    # 训练记录
    losses = []
    val_losses = []
    train_psnrs = []
    val_psnrs = []
    train_ssims = []
    val_ssims = []
    train_scores = []  # 添加训练score记录
    val_scores = []    # 添加验证score记录
    learning_rates = []  # 记录学习率变化
    
    time_start = time.time()
    
    # 训练循环
    best_val_score = 0.0  # 使用score作为最佳模型指标
    best_epoch = 0
    
    for epoch in range(start_epoch, NUM_EPOCHS + 1):
        dn_model.train()
        
        # 记录当前学习率
        current_lr = optimizer_dn.param_groups[0]['lr']
        learning_rates.append(current_lr)
        
        # 训练阶段
        epoch_loss = 0
        epoch_psnr = 0
        epoch_ssim = 0
        epoch_score = 0  # 添加训练score记录
        processed_batches = 0
        
        # 使用tqdm显示进度条
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{NUM_EPOCHS}", leave=False)
        for i, (noisy, clean) in enumerate(progress_bar):  # 直接使用数据集中的噪声图像
            noisy = noisy.to(device)
            clean = clean.to(device)
            
            optimizer_dn.zero_grad()
            
            outputs = dn_model(noisy)
            loss = criterion(outputs, clean)
            loss.backward()
            
            # 梯度裁剪防止爆炸
            torch.nn.utils.clip_grad_norm_(dn_model.parameters(), 1.0)
            
            optimizer_dn.step()
            
            # 计算评价指标 - 包括score
            with torch.no_grad():
                psnr = batch_psnr(outputs, clean)
                ssim = batch_ssim(outputs, clean)
                score = batch_score(outputs, clean)  # 计算重要score指标
                
                epoch_loss += loss.item()
                epoch_psnr += psnr
                epoch_ssim += ssim
                epoch_score += score
                processed_batches += 1
            
            # 更新进度条 - 添加score显示
            progress_bar.set_postfix({
                'Loss': f"{loss.item():.4f}",
                'PSNR': f"{psnr:.2f}",
                'Score': f"{score:.4f}",
                'LR': f"{current_lr:.6f}"
            })
        
        # 计算平均训练指标
        if processed_batches > 0:
            avg_loss = epoch_loss / processed_batches
            avg_psnr = epoch_psnr / processed_batches
            avg_ssim = epoch_ssim / processed_batches
            avg_score = epoch_score / processed_batches
        else:
            avg_loss = avg_psnr = avg_ssim = avg_score = 0
        
        # 验证阶段
        print('Validating...')
        val_loss, val_psnr, val_ssim, val_score = validate_model(dn_model, val_loader, criterion)
        
        # 记录指标 - 包括score
        losses.append(avg_loss)
        val_losses.append(val_loss)
        train_psnrs.append(avg_psnr)
        val_psnrs.append(val_psnr)
        train_ssims.append(avg_ssim)
        val_ssims.append(val_ssim)
        train_scores.append(avg_score)  # 记录训练score
        val_scores.append(val_score)    # 记录验证score
        
        # 输出epoch指标 - 包括score
        print(f"Epoch {epoch} - Train Loss: {avg_loss:.4f}, Train PSNR: {avg_psnr:.4f}, "
              f"Train SSIM: {avg_ssim:.4f}, Train Score: {avg_score:.4f}")
        print(f"Epoch {epoch} - Val Loss: {val_loss:.4f}, Val PSNR: {val_psnr:.4f}, "
              f"Val SSIM: {val_ssim:.4f}, Val Score: {val_score:.4f}, LR: {current_lr:.6f}")
        
        # 可视化验证集的一个批次结果
        with torch.no_grad():
            val_noisy, val_clean = next(iter(val_loader))
            val_noisy = val_noisy.to(device)
            denoised_outputs = dn_model(val_noisy)
            # if epoch % 10 == 0:
            #     visualize_results(val_noisy.cpu(), denoised_outputs.cpu(), val_clean.cpu())
        
        # 更新学习率调度器
        # scheduler.step()
        scheduler.step(val_score)
        
        # 检查是否是最佳模型 - 使用score作为标准
        if val_score > best_val_score:
            best_val_score = val_score
            best_epoch = epoch
            # 保存最佳模型
            save_dict = {
                'state_dict': dn_model.state_dict(),
                'optimizer_state': optimizer_dn.state_dict(),
                'scheduler_state': scheduler.state_dict(),
                'epoch': epoch,
                'val_score': val_score
            }
            best_model_path = os.path.join(save_dir, "best_s_model.pth")
            torch.save(save_dict, best_model_path)
            print(f"New best model saved to: {best_model_path} (Score: {val_score:.4f})")
        
        # 早停检查 - 使用验证损失（越小越好）
        if early_stopping(val_loss, dn_model):
            print(f"Early stopping at epoch {epoch}")
            break
        
        # 定期保存检查点
        if epoch % save_every_epochs == 0:
            save_dict = {
                'state_dict': dn_model.state_dict(),
                'optimizer_state': optimizer_dn.state_dict(),
                'scheduler_state': scheduler.state_dict(),
                'epoch': epoch,
                'val_score': val_score
            }
            checkpoint_path = os.path.join(save_dir, save_prefix + f'{epoch}.pth')
            torch.save(save_dict, checkpoint_path)
            print(f"Model saved to: {checkpoint_path}")
    
    time_end = time.time()
    print(f'训练完成！总用时: {(time_end - time_start)/60:.2f}分钟')
    print(f'最佳模型在epoch {best_epoch}, Val Score: {best_val_score:.4f}')
    
    # 保存最终模型
    save_model(dn_model, MODEL_SAVE_PATH)
    
    # 绘制训练曲线 - 包含score指标
    if losses:  # 确保有训练数据
        plot_training_curves(losses, val_losses, train_psnrs, val_psnrs, 
                             train_ssims, val_ssims, train_scores, val_scores,
                             learning_rates)
    
    # 打印学习率变化历史
    print("\n学习率变化历史:")
    for i, lr in enumerate(learning_rates, start_epoch):
        print(f"Epoch {i}: {lr:.6f}")
    
    return dn_model

if __name__ == "__main__":
    train_model()