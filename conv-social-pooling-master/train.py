from __future__ import print_function  # 兼容 Python2/3 的 print 函数
import torch  # 导入 PyTorch
from model import CS_STG_LSTM  # 导入自定义模型 CS_STG_LSTM
from utils import ngsimDataset,maskedNLL,maskedMSE,maskedNLLTest  # 导入数据集与损失函数
from torch.utils.data import DataLoader  # 导入数据加载器
import time  # 计时模块
import math  # 数学工具


## Network Arguments  # 网络超参数
args = {}  # 参数字典
args['use_cuda'] = True  # 是否使用 CUDA
args['encoder_size'] = 64  # 编码器隐藏维度
args['decoder_size'] = 128  # 解码器隐藏维度
args['in_length'] = 16  # 输入序列长度
args['out_length'] = 25  # 预测序列长度
args['grid_size'] = (13,3)  # 社交池化网格尺寸
args['soc_conv_depth'] = 64  # 社交卷积通道数
args['conv_3x1_depth'] = 16  # 3x1 卷积通道数
args['dyn_embedding_size'] = 32  # 动态嵌入维度
args['input_embedding_size'] = 32  # 输入嵌入维度
args['num_lat_classes'] = 3  # 横向机动类别数
args['num_lon_classes'] = 2  # 纵向机动类别数
args['use_maneuvers'] = True  # 是否使用机动动作分支
args['train_flag'] = True  # 训练模式标志



# Initialize network  # 初始化网络
net = CS_STG_LSTM(args)  # 构建模型
if args['use_cuda']:
    net = net.cuda()  # 将模型移至 GPU


## Initialize optimizer  # 初始化优化设置
pretrainEpochs = 5  # 预训练轮数（使用 MSE）
trainEpochs = 3  # 正式训练轮数（使用 NLL）
optimizer = torch.optim.Adam(net.parameters())  # Adam 优化器
batch_size = 128  # 批大小
crossEnt = torch.nn.BCELoss()  # 二元交叉熵用于机动分类


## Initialize data loaders  # 初始化数据加载器
trSet = ngsimDataset('data/TrainSet.mat')  # 训练集
valSet = ngsimDataset('data/ValSet.mat')  # 验证集
trDataloader = DataLoader(trSet,batch_size=batch_size,shuffle=True,num_workers=4,collate_fn=trSet.collate_fn)  # 训练数据加载器
valDataloader = DataLoader(valSet,batch_size=batch_size,shuffle=True,num_workers=4,collate_fn=valSet.collate_fn)  # 验证数据加载器


## Variables holding train and validation loss values:  # 记录损失
train_loss = []  # 训练损失轨迹
val_loss = []  # 验证损失轨迹
prev_val_loss = math.inf  # 上一轮验证损失（用于显示）

for epoch_num in range(pretrainEpochs+trainEpochs):  # 总训练轮次（预训练+训练）
    if epoch_num == 0:
        print('Pre-training with MSE loss')  # 首轮提示使用 MSE 预训练
    elif epoch_num == pretrainEpochs:
        print('Training with NLL loss')  # 进入 NLL 训练阶段


    ## Train:_________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________  # 训练阶段
    net.train_flag = True  # 设置模型为训练模式（影响机动输入）

    # Variables to track training performance:  # 跟踪训练统计
    avg_tr_loss = 0  # 累计训练损失
    avg_tr_time = 0  # 累计批次耗时
    avg_lat_acc = 0  # 横向机动平均准确率
    avg_lon_acc = 0  # 纵向机动平均准确率


    for i, data in enumerate(trDataloader):  # 遍历训练数据

        st_time = time.time()  # 记录批次开始时间
        hist, nbrs, mask, lat_enc, lon_enc, fut, op_mask = data  # 解包批次

        if args['use_cuda']:
            hist = hist.cuda()  # 自车历史到 GPU
            nbrs = nbrs.cuda()  # 邻车历史到 GPU
            mask = mask.cuda()  # 掩码到 GPU
            lat_enc = lat_enc.cuda()  # 横向机动 one-hot 到 GPU
            lon_enc = lon_enc.cuda()  # 纵向机动 one-hot 到 GPU
            fut = fut.cuda()  # 未来轨迹真值到 GPU
            op_mask = op_mask.cuda()  # 输出掩码到 GPU

        # Forward pass  # 前向传播
        if args['use_maneuvers']:
            fut_pred, lat_pred, lon_pred = net(hist, nbrs, mask, lat_enc, lon_enc)  # 带机动分支的输出
            # Pre-train with MSE loss to speed up training  # 预训练阶段使用 MSE 加速收敛
            if epoch_num < pretrainEpochs:
                l = maskedMSE(fut_pred, fut, op_mask)  # MSE 损失
            else:
            # Train with NLL loss  # 正式训练使用 NLL + 机动分类损失
                l = maskedNLL(fut_pred, fut, op_mask) + crossEnt(lat_pred, lat_enc) + crossEnt(lon_pred, lon_enc)  # 总损失
                avg_lat_acc += (torch.sum(torch.max(lat_pred.data, 1)[1] == torch.max(lat_enc.data, 1)[1])).item() / lat_enc.size()[0]  # 横向准确率累计
                avg_lon_acc += (torch.sum(torch.max(lon_pred.data, 1)[1] == torch.max(lon_enc.data, 1)[1])).item() / lon_enc.size()[0]  # 纵向准确率累计
        else:
            fut_pred = net(hist, nbrs, mask, lat_enc, lon_enc)  # 单模态输出
            if epoch_num < pretrainEpochs:
                l = maskedMSE(fut_pred, fut, op_mask)  # 预训练用 MSE
            else:
                l = maskedNLL(fut_pred, fut, op_mask)  # 训练用 NLL

        # Backprop and update weights  # 反向传播与更新
        optimizer.zero_grad()  # 清空梯度
        l.backward()  # 反向传播
        a = torch.nn.utils.clip_grad_norm_(net.parameters(), 10)  # 梯度裁剪防止梯度爆炸
        optimizer.step()  # 更新参数

        # Track average train loss and average train time:  # 统计训练表现
        batch_time = time.time()-st_time  # 批次耗时
        avg_tr_loss += l.item()  # 累计损失
        avg_tr_time += batch_time  # 累计时间

        if i%100 == 99:  # 每 100 个批次打印一次进度
            eta = avg_tr_time/100*(len(trSet)/batch_size-i)  # 估计剩余时间
            print("Epoch no:",epoch_num+1,"| Epoch progress(%):",format(i/(len(trSet)/batch_size)*100,'0.2f'), "| Avg train loss:",format(avg_tr_loss/100,'0.4f'),"| Acc:",format(avg_lat_acc,'0.4f'),format(avg_lon_acc,'0.4f'), "| Validation loss prev epoch",format(prev_val_loss,'0.4f'), "| ETA(s):",int(eta))  # 打印训练状态
            train_loss.append(avg_tr_loss/100)  # 记录训练损失
            avg_tr_loss = 0  # 清零统计
            avg_lat_acc = 0  # 清零统计
            avg_lon_acc = 0  # 清零统计
            avg_tr_time = 0  # 清零统计
    # _________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________



    ## Validate:______________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________  # 验证阶段
    net.train_flag = False  # 设置为测试模式（影响机动输入）

    print("Epoch",epoch_num+1,'complete. Calculating validation loss...')  # 提示开始计算验证损失
    avg_val_loss = 0  # 验证损失累计
    avg_val_lat_acc = 0  # 验证横向准确率累计
    avg_val_lon_acc = 0  # 验证纵向准确率累计
    val_batch_count = 0  # 验证批次数
    total_points = 0  # 保留字段（未使用）

    for i, data  in enumerate(valDataloader):  # 遍历验证数据
        st_time = time.time()  # 记录时间（可选）
        hist, nbrs, mask, lat_enc, lon_enc, fut, op_mask = data  # 解包批次


        if args['use_cuda']:
            hist = hist.cuda()  # 移至 GPU
            nbrs = nbrs.cuda()  # 移至 GPU
            mask = mask.cuda()  # 移至 GPU
            lat_enc = lat_enc.cuda()  # 移至 GPU
            lon_enc = lon_enc.cuda()  # 移至 GPU
            fut = fut.cuda()  # 移至 GPU
            op_mask = op_mask.cuda()  # 移至 GPU

        # Forward pass  # 前向传播（验证）
        if args['use_maneuvers']:
            if epoch_num < pretrainEpochs:
                # During pre-training with MSE loss, validate with MSE for true maneuver class trajectory  # 预训练阶段使用真实机动的 MSE 验证
                net.train_flag = True  # 设置为 True 以使用提供的机动 one-hot
                fut_pred, _ , _ = net(hist, nbrs, mask, lat_enc, lon_enc)  # 前向
                l = maskedMSE(fut_pred, fut, op_mask)  # 计算 MSE
            else:
                # During training with NLL loss, validate with NLL over multi-modal distribution  # 训练阶段用多模态 NLL 验证
                fut_pred, lat_pred, lon_pred = net(hist, nbrs, mask, lat_enc, lon_enc)  # 前向
                l = maskedNLLTest(fut_pred, lat_pred, lon_pred, fut, op_mask,avg_along_time = True)  # 计算时间平均 NLL
                avg_val_lat_acc += (torch.sum(torch.max(lat_pred.data, 1)[1] == torch.max(lat_enc.data, 1)[1])).item() / lat_enc.size()[0]  # 横向准确率
                avg_val_lon_acc += (torch.sum(torch.max(lon_pred.data, 1)[1] == torch.max(lon_enc.data, 1)[1])).item() / lon_enc.size()[0]  # 纵向准确率
        else:
            fut_pred = net(hist, nbrs, mask, lat_enc, lon_enc)  # 单模态
            if epoch_num < pretrainEpochs:
                l = maskedMSE(fut_pred, fut, op_mask)  # MSE 验证
            else:
                l = maskedNLL(fut_pred, fut, op_mask)  # NLL 验证

        avg_val_loss += l.item()  # 累计验证损失
        val_batch_count += 1  # 验证批次数 +1

    print(avg_val_loss/val_batch_count)  # 打印平均验证损失（数值）

    # Print validation loss and update display variables  # 打印验证结果并更新记录
    print('Validation loss :',format(avg_val_loss/val_batch_count,'0.4f'),"| Val Acc:",format(avg_val_lat_acc/val_batch_count*100,'0.4f'),format(avg_val_lon_acc/val_batch_count*100,'0.4f'))  # 打印格式化信息
    val_loss.append(avg_val_loss/val_batch_count)  # 记录验证损失
    prev_val_loss = avg_val_loss/val_batch_count  # 更新上一轮验证损失




#__________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________  # 训练/验证循环结束分隔线

torch.save(net.state_dict(), 'trained_models/cslstm_m.tar')  # 保存模型权重



