import numpy as np
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim

def batch_psnr(preds, targets):
    """计算批次的平均PSNR
    
    Args:
        preds: 预测图像张量
        targets: 目标图像张量
        
    Returns:
        float: 平均PSNR值
    """
    psnr = []
    for p, t in zip(preds, targets):
        p_img = p.cpu().numpy().squeeze()
        t_img = t.cpu().numpy().squeeze()
        psnr.append(compare_psnr(t_img, p_img, data_range=1.0))
    return np.mean(psnr)

def batch_ssim(preds, targets):
    """计算批次的平均SSIM
    
    Args:
        preds: 预测图像张量
        targets: 目标图像张量
        
    Returns:
        float: 平均SSIM值
    """
    ssim = []
    for p, t in zip(preds, targets):
        p_img = p.cpu().numpy().squeeze()
        t_img = t.cpu().numpy().squeeze()
        ssim.append(compare_ssim(t_img, p_img, data_range=1.0))
    return np.mean(ssim)

def batch_score(preds, targets):
    """计算批次的综合评分
    
    计算公式: 0.4 * (PSNR - 15) / (30 - 15) + 0.6 * (SSIM - 0.6) / (1.0 - 0.6)
    其中PSNR在大于30时截断为30
    
    Args:
        preds: 预测图像张量
        targets: 目标图像张量
        
    Returns:
        float: 平均综合评分
    """
    scores = []
    for p, t in zip(preds, targets):
        p_img = p.cpu().numpy().squeeze()
        t_img = t.cpu().numpy().squeeze()
        
        # 计算PSNR并截断
        psnr = compare_psnr(t_img, p_img, data_range=1.0)
        psnr = min(psnr, 30.0)  # PSNR截断为30
        
        # 计算SSIM
        ssim = compare_ssim(t_img, p_img, data_range=1.0)
        
        # 计算综合评分
        score = 10 * (0.4 * (psnr - 15) / (30 - 15) + 0.6 * (ssim - 0.6) / (1.0 - 0.6))
        scores.append(score)
    
    return np.mean(scores)