import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from IPython.display import clear_output


def visualize_dataset_examples(train_loader, num_examples=8):
    """可视化数据集示例
    
    Args:
        train_loader: 训练数据加载器
        num_examples: 显示的样本数量
    """
    for i, (noisy, origin) in enumerate(train_loader):
        example_noisy = noisy
        example_origin = origin
        break  # 只显示第一个 batch

    plt.figure(figsize=(14, 4))
    for i in range(num_examples):
        plt.subplot(2, num_examples, i + 1)
        plt.imshow(example_origin[i][0], cmap='gray')
        plt.axis('off')
        plt.title('Original')
        
        plt.subplot(2, num_examples, num_examples + i + 1)
        plt.imshow(example_noisy[i][0], cmap='gray')
        plt.axis('off')
        plt.title('Noisy')
        
    plt.suptitle(f"Dataset Examples (Top {num_examples} Examples)")
    plt.tight_layout()
    plt.show()


def visualize_results_interactive(noisy, denoised, original=None, num_examples=8):
    """交互式可视化去噪结果
    
    Args:
        noisy: 噪声图像张量 (N, C, H, W)
        denoised: 去噪后图像张量 (N, C, H, W)
        original: 原始图像张量（可选） (N, C, H, W)
        num_examples: 每批显示的样本数量
    """
    total_samples = noisy.shape[0]
    total_batches = (total_samples + num_examples - 1) // num_examples
    current_batch = 0
    
    def show_batch(batch_idx):
        """显示指定批次的图像"""
        clear_output(wait=True)
        
        start_idx = batch_idx * num_examples
        end_idx = min(start_idx + num_examples, total_samples)
        actual_num = end_idx - start_idx
        
        rows = 3 if original is not None else 2
        plt.figure(figsize=(max(14, actual_num * 2), 4 * rows // 2))
        
        for i in range(actual_num):
            img_idx = start_idx + i
            
            # 噪声图像
            plt.subplot(rows, actual_num, i + 1)
            plt.imshow(noisy[img_idx][0].cpu().detach().numpy(), cmap='gray')
            plt.axis('off')
            plt.title(f'Noisy {img_idx + 1}')
            
            # 去噪图像
            plt.subplot(rows, actual_num, actual_num + i + 1)
            plt.imshow(denoised[img_idx][0].cpu().detach().numpy(), cmap='gray')
            plt.axis('off')
            plt.title(f'Denoised {img_idx + 1}')
            
            # 原始图像（如果提供）
            if original is not None:
                plt.subplot(rows, actual_num, 2 * actual_num + i + 1)
                plt.imshow(original[img_idx][0].cpu().detach().numpy(), cmap='gray')
                plt.axis('off')
                plt.title(f'Original {img_idx + 1}')
        
        plt.suptitle(f'批次 {batch_idx + 1}/{total_batches} (图像 {start_idx + 1}-{end_idx}/{total_samples})')
        plt.tight_layout()
        plt.show()
        
        print(f"\n当前批次: {batch_idx + 1}/{total_batches}")
        print(f"显示图像: {start_idx + 1}-{end_idx} (共 {total_samples} 张)")
    
    # 开始交互式查看
    while True:
        show_batch(current_batch)
        
        print("\n操作选项:")
        print("n - 下一批")
        print("p - 上一批")
        print("g - 跳转到指定批次")
        print("f - 跳转到第一批")
        print("l - 跳转到最后一批")
        print("q - 退出")
        
        choice = input("请选择操作: ").strip().lower()
        
        if choice == 'n':
            if current_batch < total_batches - 1:
                current_batch += 1
            else:
                print("已经是最后一批了")
                
        elif choice == 'p':
            if current_batch > 0:
                current_batch -= 1
            else:
                print("已经是第一批了")
                
        elif choice == 'g':
            try:
                batch_num = int(input(f"请输入批次编号 (1-{total_batches}): ")) - 1
                if 0 <= batch_num < total_batches:
                    current_batch = batch_num
                else:
                    print(f"批次编号超出范围，请输入 1-{total_batches} 之间的数字")
            except ValueError:
                print("请输入有效的数字")
                
        elif choice == 'f':
            current_batch = 0
            
        elif choice == 'l':
            current_batch = total_batches - 1
            
        elif choice == 'q':
            break
            
        else:
            print("无效选择，请重新输入")


def visualize_results(noisy, denoised, original=None, num_examples=8, interactive=False):
    """可视化去噪结果
    
    Args:
        noisy: 噪声图像
        denoised: 去噪后图像
        original: 原始图像（可选）
        num_examples: 显示的样本数量
        interactive: 是否使用交互式模式
    """
    if interactive:
        visualize_results_interactive(noisy, denoised, original, num_examples)
    else:
        # 原来的静态显示方式
        rows = 3 if original is not None else 2
        
        plt.figure(figsize=(14, 4 * rows // 2))
        
        for i in range(min(num_examples, noisy.shape[0])):
            # 噪声图像
            plt.subplot(rows, num_examples, i + 1)
            plt.imshow(noisy[i][0], cmap='gray')
            plt.axis('off')
            plt.title('Noisy')
            
            # 去噪图像
            plt.subplot(rows, num_examples, num_examples + i + 1)
            plt.imshow(denoised[i][0], cmap='gray')
            plt.axis('off')
            plt.title('Denoised')
            
            # 原始图像（如果提供）
            if original is not None:
                plt.subplot(rows, num_examples, 2 * num_examples + i + 1)
                plt.imshow(original[i][0], cmap='gray')
                plt.axis('off')
                plt.title('Original')
        
        plt.tight_layout()
        plt.show()


def plot_training_curves(losses, val_losses, train_psnrs, val_psnrs,
                         train_ssims, val_ssims, train_scores, val_scores,
                         learning_rates):
    """绘制训练和验证曲线

    Args:
        losses: 训练损失列表
        val_losses: 验证损失列表
        train_psnrs: 训练PSNR列表
        val_psnrs: 验证PSNR列表
        train_ssims: 训练SSIM列表
        val_ssims: 验证SSIM列表
        train_scores: 训练Score列表
        val_scores: 验证Score列表
        learning_rates: 学习率列表
    """
    epochs = range(1, len(losses) + 1)

    plt.figure(figsize=(20, 12))

    # 损失曲线
    plt.subplot(2, 3, 1)
    plt.plot(epochs, losses, 'b-', label='Train Loss')
    plt.plot(epochs, val_losses, 'r-', label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # PSNR曲线
    plt.subplot(2, 3, 2)
    plt.plot(epochs, train_psnrs, 'b-', label='Train PSNR')
    plt.plot(epochs, val_psnrs, 'r-', label='Val PSNR')
    plt.title('Training and Validation PSNR')
    plt.xlabel('Epoch')
    plt.ylabel('PSNR')
    plt.legend()
    plt.grid(True)

    # SSIM曲线
    plt.subplot(2, 3, 3)
    plt.plot(epochs, train_ssims, 'b-', label='Train SSIM')
    plt.plot(epochs, val_ssims, 'r-', label='Val SSIM')
    plt.title('Training and Validation SSIM')
    plt.xlabel('Epoch')
    plt.ylabel('SSIM')
    plt.legend()
    plt.grid(True)

    # Score曲线
    plt.subplot(2, 3, 4)
    plt.plot(epochs, train_scores, 'b-', label='Train Score')
    plt.plot(epochs, val_scores, 'r-', label='Val Score')
    plt.title('Training and Validation Score')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True)

    # 学习率曲线
    plt.subplot(2, 3, 5)
    plt.plot(epochs, learning_rates, 'g-')
    plt.title('Learning Rate Schedule')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.grid(True)

    plt.tight_layout()
    plt.show()
