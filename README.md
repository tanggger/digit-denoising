# 手写数字图像去噪（Digit Denoising）

> Machine-learning course project: denoising handwritten-digit images with a
> CascadedGaze network (adapted from NAFNet), evaluated by PSNR / SSIM.
> My contribution focused on data augmentation — geometric transforms,
> stroke-occlusion patches, and brightness darkening — which, together with a
> Charbonnier + SSIM mixed loss, reached a weighted score of **9.5001 / 10**
> on the course evaluation.

## 任务

给定带噪声的手写数字图像，恢复出干净的原始图像。训练数据为成对的
（噪声图， 原始图）样本，测试集只有噪声图，需要生成去噪结果提交评分。
评分由 PSNR 与 SSIM 加权组成（见 `src/metrics.py`：PSNR 截断到 30 后
与 SSIM 按 0.4 / 0.6 加权，满分 10）。

## 方法

- **模型**：CascadedGaze（`src/CascadeGaze/`），基于 NAFNet 结构改造的
  U 形去噪网络，含全局上下文提取模块（GlobalContextExtractor）和级联块；
  配置见 `src/config.py`（单通道输入、width=60、中间块 10 层、解码器
  [2, 2, 2, 2]）。
- **损失**：Charbonnier（平滑 L1）+ SSIM 混合损失（`mixed_loss`），
  直接对齐评分指标里的结构相似度。
- **训练**：Adam + 学习率调度（CosineAnnealing / ReduceLROnPlateau），
  以验证集加权得分选最优模型，支持早停与断点续训。

## 数据增强（个人工作）

在 `src/dataset.py` 的 `AugmentedTrainDataset` 中，对训练集做了四类增强，
把训练样本扩充为原来的约 6 倍：

1. **几何变换**：每张图随机抽 3 种（左右翻转、上下翻转、90°/180°/270° 旋转），
   噪声图与原图同步变换；
2. **笔画遮挡**：在笔画像素上随机放置黑色补丁（`stroke_patch`），
   只作用于噪声图，模拟笔画缺损；
3. **暗化**：噪声图整体乘以随机系数（0.1–0.7），模拟亮度变化；
4. 保留原始样本，保证分布不漂移。

## 结果

- 课程评测加权得分：**9.5001 / 10**（PSNR / SSIM 加权，公式见上）。
- 评估代码在 `src/metrics.py`，训练曲线与去噪可视化在 `src/visualize.py`。

## 如何运行

数据不随仓库分发。把课程数据放到 `data/` 下（`train.npz` 含 `noise` /
`origin` 两个数组，`test.npz` 含 `noise`），然后：

```bash
pip install -r requirements.txt
cd src
python train_CascadedGaze.py   # 训练，checkpoint 存到 src/checkpoints/
python test_CascadedGaze.py    # 用最优模型生成 submission.csv
```

路径与超参数在 `src/config.py` 中修改（`DATA_DIR` 默认 `../data/`）。

## 说明

- 这是北航机器学习课程的大作业项目，代码为课程学习用途公开。
- `src/CascadeGaze/` 的网络结构改造自
  [NAFNet](https://github.com/megvii-research/NAFNet)（文件头已注明），
  数据增强、训练与评估流程为本项目工作。
- 仓库不包含课程数据、模型权重和提交文件。
