import base64
from io import BytesIO
import torch
from PIL import Image

def tensor_to_base64(tensor):
    """将tensor转换为base64编码的PNG图像
    
    Args:
        tensor: 图像张量，shape: (1, 28, 28), 值范围 [0, 1]
        
    Returns:
        str: base64编码的图像字符串
    """
    # tensor shape: (1, 28, 28), 值范围 [0, 1]
    tensor = tensor.squeeze(0)  # 去掉通道维度，变成 (28, 28)
    tensor = (tensor * 255).clamp(0, 255).byte()  # 转换到 [0, 255] 并转为 uint8
    
    # 转换为 PIL 图像
    img = Image.fromarray(tensor.cpu().numpy(), mode='L')  # 'L' 表示灰度图
    
    # 转换为 base64
    buffer = BytesIO()
    img.save(buffer, format='PNG')
    img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
    
    return img_base64

def save_model(model, path):
    """保存模型
    
    Args:
        model: PyTorch模型
        path: 保存路径
    """
    torch.save(model.state_dict(), path)
    print(f"模型已保存到: {path}")

def load_model(model, path, device):
    """加载模型
    
    Args:
        model: PyTorch模型
        path: 模型文件路径
        device: 设备
        
    Returns:
        model: 加载权重后的模型
    """
    model.load_state_dict(torch.load(path, map_location=device))
    print(f"模型已从 {path} 加载")
    return model