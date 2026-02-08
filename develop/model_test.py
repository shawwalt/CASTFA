import os
import sys
from torchsummary import summary

# 获取当前脚本的绝对路径的上级目录（假设运行文件在子目录下，lib 在上级）
current_dir = os.path.dirname(os.path.abspath(__file__))  # 当前脚本目录
parent_dir = os.path.dirname(current_dir)  # 上级目录

# 将上级目录添加到 sys.path（模块搜索路径）
sys.path.append(parent_dir)

from lib.models.stNet import get_det_net,load_model, save_model
import torch


if __name__ == '__main__':
    net = get_det_net({'hm': 1, 'wh': 2, 'reg': 2}, "DSFNet_Ultra") # heads 用于定义输出预测的维度，分为目标中心点热图，宽高，以及偏移修正
    total = sum([param.nelement() for param in net.parameters()])
    print('   Number of params: %.2fM' % (total / 1e6))
    
    # 创建随机五维张量作为网络输入
    input_tensor = torch.rand(2, 3, 5, 1024, 1024)
    print(f"Input tensor shape: {input_tensor.shape}")
    
    # 如果需要运行模型前向传播（假设模型在 CUDA 上运行）
    with torch.no_grad():
        net = net.cuda()  # 如果使用 GPU
        input_tensor = input_tensor.cuda()
        output = net(input_tensor)  # 运行模型，输出将是 [z] 字典列表
        print(f"Model output: {output}")
    
    # 获取模型整体信息
    summary(net, (3, 5, 1024, 1024))