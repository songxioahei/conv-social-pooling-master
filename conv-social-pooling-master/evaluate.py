from __future__ import print_function  # 兼容 Python2/3 的 print 函数行为
import torch  # 导入 PyTorch 库
from model import CS_STG_LSTM  # 从自定义模型文件导入 CS_STG_LSTM 网络
from utils import ngsimDataset,maskedNLL,maskedMSETest,maskedNLLTest  # 导入数据集与评估函数
from torch.utils.data import DataLoader  # 导入数据加载器
import time  # 导入时间模块



## Network Arguments  # 网络超参数配置
args = {}  # 创建参数字典
args['use_cuda'] = True  # 是否使用 CUDA 加速
args['encoder_size'] = 64  # 编码器隐藏维度大小
args['decoder_size'] = 128  # 解码器隐藏维度大小
args['in_length'] = 16  # 输入历史序列长度（时间步）
args['out_length'] = 25  # 预测未来序列长度（时间步）
args['grid_size'] = (13,3)  # 社交池化网格尺寸（宽, 高）
args['soc_conv_depth'] = 64  # 社交卷积通道数
args['conv_3x1_depth'] = 16  # 3x1 卷积通道数
args['dyn_embedding_size'] = 32  # 动态嵌入维度
args['input_embedding_size'] = 32  # 输入嵌入维度
args['num_lat_classes'] = 3  # 横向机动类别数
args['num_lon_classes'] = 2  # 纵向机动类别数
args['use_maneuvers'] = True  # 是否使用机动动作分解
args['train_flag'] = False  # 评估脚本不训练，仅推理


# Initialize network
net = CS_STG_LSTM(args)  # 初始化网络
net.load_state_dict(torch.load('trained_models/cslstm_m.tar'))  # 加载已训练权重
if args['use_cuda']:
    net = net.cuda()  # 将模型移动到 GPU

tsSet = ngsimDataset('data/ValSet.mat')  # 构建测试集（使用ValSet作为测试集）
tsDataloader = DataLoader(tsSet,batch_size=128,shuffle=True,num_workers=8,collate_fn=tsSet.collate_fn)  # 构建测试数据加载器

# Initialize for both NLL and RMSE
lossVals_nll = torch.zeros(25).cuda()  # 存储每个时间步的NLL损失
counts_nll = torch.zeros(25).cuda()  # 存储每个时间步的有效样本计数
lossVals_mse = torch.zeros(25).cuda()  # 存储每个时间步的MSE损失
counts_mse = torch.zeros(25).cuda()  # 存储每个时间步的有效样本计数

print("开始评估...")

for i, data in enumerate(tsDataloader):  # 遍历测试数据批次
    hist, nbrs, mask, lat_enc, lon_enc, fut, op_mask = data  # 解包批次数据

    # Initialize Variables
    if args['use_cuda']:
        hist = hist.cuda()  # 历史轨迹移动到 GPU
        nbrs = nbrs.cuda()  # 邻居轨迹移动到 GPU
        mask = mask.cuda()  # 邻居可见性掩码移动到 GPU
        lat_enc = lat_enc.cuda()  # 横向机动 one-hot 编码移动到 GPU
        lon_enc = lon_enc.cuda()  # 纵向机动 one-hot 编码移动到 GPU
        fut = fut.cuda()  # 未来真实轨迹移动到 GPU
        op_mask = op_mask.cuda()  # 输出时间步有效性掩码移动到 GPU

    # Forward pass
    if args['use_maneuvers']:
        fut_pred, lat_pred, lon_pred = net(hist, nbrs, mask, lat_enc, lon_enc)  # 带机动分支的前向预测
        
        # Compute NLL
        l_nll, c_nll = maskedNLLTest(fut_pred, lat_pred, lon_pred, fut, op_mask)
        lossVals_nll += l_nll.detach()
        counts_nll += c_nll.detach()
        
        # Compute RMSE (select most likely maneuver)
        fut_pred_max = torch.zeros_like(fut_pred[0])
        for k in range(lat_pred.shape[0]):
            lat_man = torch.argmax(lat_pred[k, :]).detach()
            lon_man = torch.argmax(lon_pred[k, :]).detach()
            indx = lon_man*3 + lat_man
            fut_pred_max[:,k,:] = fut_pred[indx][:,k,:]
        l_mse, c_mse = maskedMSETest(fut_pred_max, fut, op_mask)
        lossVals_mse += l_mse.detach()
        counts_mse += c_mse.detach()
    else:
        fut_pred = net(hist, nbrs, mask, lat_enc, lon_enc)
        # Compute NLL
        l_nll, c_nll = maskedNLLTest(fut_pred, 0, 0, fut, op_mask, use_maneuvers=False)
        lossVals_nll += l_nll.detach()
        counts_nll += c_nll.detach()
        # Compute MSE
        l_mse, c_mse = maskedMSETest(fut_pred, fut, op_mask)
        lossVals_mse += l_mse.detach()
        counts_mse += c_mse.detach()

print("\n=== 评估结果 ===")
print("\nNLL (Negative Log-Likelihood):")
print(lossVals_nll / counts_nll)
print("\nRMSE (Root Mean Square Error in meters):")
rmse = torch.pow(lossVals_mse / counts_mse, 0.5) * 0.3048  # 从英尺转换为米
print(rmse)

print("\n=== 总结 ===")
print(f"短期(1秒) NLL: {(lossVals_nll / counts_nll)[0]:.4f}")
print(f"短期(1秒) RMSE: {rmse[0]:.4f} 米")
print(f"中期(5秒) NLL: {(lossVals_nll / counts_nll)[8]:.4f}")
print(f"中期(5秒) RMSE: {rmse[8]:.4f} 米")
print(f"长期(10秒) NLL: {(lossVals_nll / counts_nll)[16]:.4f}")
print(f"长期(10秒) RMSE: {rmse[16]:.4f} 米")


