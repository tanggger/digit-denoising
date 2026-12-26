import torch
import time

# 设备配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 42

# 训练配置
initial_epoch = 0                       # 设置为 0 代表从头开始训练, 设置为大于 0 的数表示读取某一个 epoch 的模型

# 随机种子
SEED = 42

# 数据配置
DATA_DIR = "../data/"
BATCH_SIZE = 256
VALIDATION_SPLIT = 0.2  # 验证集比例

LEARNING_RATE = 1e-3                    # 使用的学习率
NUM_EPOCHS = 200                        # 最大训练epoch数
EARLY_STOPPING_PATIENCE = 200           # 早停最大值 (此处设为 200 代表关闭早停)
EARLY_STOPPING_MIN_DELTA = 0.0001       # 早停最小改善量

# 可视化配置
VISUALIZATION_NUM = 8

# 输出配置
SUBMISSION_FILE = "submission.csv"
MODEL_SAVE_PATH = "model.pth"
FUSION_SUBMISSION_FILE = 'submission_fusion.csv'


'''Cascaded Gaze 配置'''
img_channel = 1
width = 60
enc_blk_nums = []
middle_blk_num = 10
dec_blk_nums = [2, 2, 2, 2]
GCE_CONVS_nums = [2, 2, 2, 2]

