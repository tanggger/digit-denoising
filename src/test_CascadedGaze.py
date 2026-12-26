import os
import torch
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import *
from dataset import NoisyMNISTDatasetBinary
from CascadeGaze.CGNet_arch import CascadedGaze
from utils import tensor_to_base64
from visualize import visualize_results


def load_model(model, checkpoint_path, device):
    """加载模型检查点"""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"找不到检查点文件: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    if 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)

    print(f"模型已从 {checkpoint_path} 加载")
    return model


def generate_submission(model_path=None):
    """在测试集上运行模型并生成提交文件"""
    # 创建测试数据集 (train=False)
    test_dataset = NoisyMNISTDatasetBinary(DATA_DIR, train=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=4, pin_memory=True)

    # 创建并加载模型
    model = CascadedGaze(
        img_channel=img_channel,
        width=width,
        middle_blk_num=middle_blk_num,
        dec_blk_nums=dec_blk_nums,
        GCE_CONVS_nums=GCE_CONVS_nums
    ).to(device)

    if model_path is None:
        # 默认加载训练脚本保存的最佳模型
        model_path = os.path.join("./checkpoints/", "best_s_model.pth")

    model = load_model(model, model_path, device)
    model.eval()

    print(f"开始在测试集上推理，样本数: {len(test_dataset)}")

    # 推理并收集结果
    submission_data = []
    example_noisy, example_output = None, None

    with torch.no_grad():
        for batch_idx, noisy in enumerate(tqdm(test_loader, desc="生成提交文件")):
            noisy = noisy.to(device)
            denoised = model(noisy)

            # 保存第一批用于可视化
            if batch_idx == 1:
                # if batch_idx == 0:
                example_noisy = noisy.cpu()
                example_output = denoised.cpu()

            # 将每个去噪后的图像转换为base64编码
            for i in range(denoised.shape[0]):
                sample_id = batch_idx * BATCH_SIZE + i
                denoised_base64 = tensor_to_base64(denoised[i])
                submission_data.append({
                    'id': sample_id,
                    'denoised_base64': denoised_base64
                })

    # 创建DataFrame并保存为CSV
    submission_df = pd.DataFrame(submission_data)
    submission_df.to_csv(SUBMISSION_FILE, index=False)
    print(f"提交文件已保存到: {SUBMISSION_FILE}")

    # 可视化部分测试结果
    if example_noisy is not None and example_output is not None:
        print("可视化部分测试集的去噪结果:")
        # 测试集没有clean标签，所以第三个参数为None
        visualize_results(example_noisy, example_output, None,
                          num_examples=8, interactive=True)

    return submission_df


if __name__ == "__main__":
    # 直接运行此脚本以生成提交文件
    generate_submission()
