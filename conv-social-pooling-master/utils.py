from __future__ import print_function, division  # 兼容 Python2/3 的打印与真除法
from torch.utils.data import Dataset, DataLoader  # 导入 PyTorch 数据集与数据加载器
import scipy.io as scp  # 导入 SciPy 的 .mat 文件读写
import numpy as np  # 导入 NumPy
import torch  # 导入 PyTorch

#___________________________________________________________________________________________________________________________  # 分隔线（仅用于视觉分组）

### Dataset class for the NGSIM dataset  # NGSIM 数据集类
class ngsimDataset(Dataset):  # 继承自 PyTorch 的 Dataset


    def __init__(self, mat_file, t_h=30, t_f=50, d_s=2, enc_size = 64, grid_size = (13,3)):
        self.D = scp.loadmat(mat_file)['traj']  # 读取样本索引表
        self.T = scp.loadmat(mat_file)['tracks']  # 读取轨迹字典/数组
        self.t_h = t_h  # length of track history  # 历史长度
        self.t_f = t_f  # length of predicted trajectory  # 未来长度
        self.d_s = d_s  # down sampling rate of all sequences  # 采样步长
        self.enc_size = enc_size # size of encoder LSTM  # 编码器隐藏维度
        self.grid_size = grid_size # size of social context grid  # 社交网格尺寸 (W,H)



    def __len__(self):  # 数据集大小
        return len(self.D)  # 返回样本数量



    def __getitem__(self, idx):  # 按索引取单个样本

        dsId = self.D[idx, 0].astype(int)  # 数据集 ID（场景）
        vehId = self.D[idx, 1].astype(int)  # 目标车辆 ID
        t = self.D[idx, 2]  # 当前时间戳
        grid = self.D[idx,8:]  # 邻居车辆 ID 网格
        neighbors = []  # 邻居历史列表

        # Get track history 'hist' = ndarray, and future track 'fut' = ndarray  # 获取自车历史与未来
        hist = self.getHistory(vehId,t,vehId,dsId)  # 自车历史（相对自车）
        fut = self.getFuture(vehId,t,dsId)  # 自车未来（相对当前时刻位置）

        # Get track histories of all neighbours 'neighbors' = [ndarray,[],ndarray,ndarray]  # 获取所有邻居历史
        for i in grid:
            neighbors.append(self.getHistory(i.astype(int), t,vehId,dsId))  # 对每个邻居取历史轨迹

        # Maneuvers 'lon_enc' = one-hot vector, 'lat_enc = one-hot vector  # 机动 one-hot 编码
        lon_enc = np.zeros([2])  # 纵向机动 one-hot
        lon_enc[int(self.D[idx, 7] - 1)] = 1  # 设置纵向机动类别
        lat_enc = np.zeros([3])  # 横向机动 one-hot
        lat_enc[int(self.D[idx, 6] - 1)] = 1  # 设置横向机动类别

        return hist,fut,neighbors,lat_enc,lon_enc  # 返回样本组成



    ## Helper function to get track history  # 获取历史轨迹（相对 ref 车辆）
    def getHistory(self,vehId,t,refVehId,dsId):
        if vehId == 0:  # ID 为 0 表示无车辆
            return np.empty([0,2])  # 返回空
        else:
            if self.T.shape[1]<=vehId-1:  # 索引越界检查
                return np.empty([0,2])  # 返回空
            refTrack = self.T[dsId-1][refVehId-1].transpose()  # 参考车辆轨迹 (T,x,y,...)
            vehTrack = self.T[dsId-1][vehId-1].transpose()  # 目标车辆轨迹
            refPos = refTrack[np.where(refTrack[:,0]==t)][0,1:3]  # 参考车在时刻 t 的位置

            # 查找与时刻 t 对应的索引；可能有多个匹配，选择最后一个以确保时间连续性
            if vehTrack.size == 0:
                return np.empty([0,2])
            t_indices = np.where(vehTrack[:, 0] == t)[0]
            if t_indices.size == 0:
                return np.empty([0,2])
            t_idx = int(t_indices[-1])
            stpt = max(0, t_idx - self.t_h)  # 历史起点
            enpt = t_idx + 1                 # 历史终点（含 t）
            hist = vehTrack[stpt:enpt:self.d_s,1:3] - refPos  # 采样并相对化

            if len(hist) < self.t_h//self.d_s + 1:  # 历史长度不足
                return np.empty([0,2])  # 返回空
            return hist  # 返回历史相对位移



    ## Helper function to get track future  # 获取未来轨迹（相对 t 时刻）
    def getFuture(self, vehId, t,dsId):
        vehTrack = self.T[dsId-1][vehId-1].transpose()  # 目标车辆轨迹
        # 定位时刻 t 的所有匹配索引并选择一个稳定索引
        t_indices = np.where(vehTrack[:, 0] == t)[0]
        if t_indices.size == 0:
            return np.empty([0,2])
        t_idx = int(t_indices[-1])
        refPos = vehTrack[t_idx, 1:3]  # t 时刻位置
        stpt = t_idx + self.d_s  # 未来起点（跳过当前）
        enpt = min(len(vehTrack), t_idx + self.t_f + 1)  # 未来终点
        fut = vehTrack[stpt:enpt:self.d_s,1:3] - refPos  # 相对位移序列
        return fut  # 返回未来



    ## Collate function for dataloader  # 自定义 DataLoader 的拼接函数
    def collate_fn(self, samples):

        # Initialize neighbors and neighbors length batches:  # 统计邻居总数量并初始化批量张量
        nbr_batch_size = 0  # 邻居序列总数
        for _,_,nbrs,_,_ in samples:
            nbr_batch_size += sum([len(nbrs[i])!=0 for i in range(len(nbrs))])  # 对每个样本计数非空邻居
        maxlen = self.t_h//self.d_s + 1  # 历史最大长度
        nbrs_batch = torch.zeros(maxlen,nbr_batch_size,2)  # 邻居批量张量 (T, Nnbr, 2)


        # Initialize social mask batch:  # 初始化社交掩码 (B, H, W, C)
        pos = [0, 0]  # 网格索引 (x,y)
        mask_batch = torch.zeros(len(samples), self.grid_size[1],self.grid_size[0],self.enc_size)  # 全零掩码
        mask_batch = mask_batch.bool()  # 转为布尔类型


        # Initialize history, history lengths, future, output mask, lateral maneuver and longitudinal maneuver batches:  # 初始化批量数据
        hist_batch = torch.zeros(maxlen,len(samples),2)  # 历史批量 (T,B,2)
        fut_batch = torch.zeros(self.t_f//self.d_s,len(samples),2)  # 未来批量 (T,B,2)
        op_mask_batch = torch.zeros(self.t_f//self.d_s,len(samples),2)  # 输出掩码 (T,B,2)
        lat_enc_batch = torch.zeros(len(samples),3)  # 横向机动 one-hot 批量
        lon_enc_batch = torch.zeros(len(samples), 2)  # 纵向机动 one-hot 批量


        count = 0  # 邻居序列写入计数
        for sampleId,(hist, fut, nbrs, lat_enc, lon_enc) in enumerate(samples):  # 遍历样本

            # Set up history, future, lateral maneuver and longitudinal maneuver batches:  # 写入自车历史/未来与机动编码
            hist_batch[0:len(hist),sampleId,0] = torch.from_numpy(hist[:, 0])  # 历史 x
            hist_batch[0:len(hist), sampleId, 1] = torch.from_numpy(hist[:, 1])  # 历史 y
            fut_batch[0:len(fut), sampleId, 0] = torch.from_numpy(fut[:, 0])  # 未来 x
            fut_batch[0:len(fut), sampleId, 1] = torch.from_numpy(fut[:, 1])  # 未来 y
            op_mask_batch[0:len(fut),sampleId,:] = 1  # 对应未来步有效
            lat_enc_batch[sampleId,:] = torch.from_numpy(lat_enc)  # 横向 one-hot
            lon_enc_batch[sampleId, :] = torch.from_numpy(lon_enc)  # 纵向 one-hot

            # Set up neighbor, neighbor sequence length, and mask batches:  # 写入邻居序列与掩码
            for id,nbr in enumerate(nbrs):  # 遍历网格位置
                if len(nbr)!=0:  # 若此处有邻居
                    nbrs_batch[0:len(nbr),count,0] = torch.from_numpy(nbr[:, 0])  # 邻居 x
                    nbrs_batch[0:len(nbr), count, 1] = torch.from_numpy(nbr[:, 1])  # 邻居 y
                    pos[0] = id % self.grid_size[0]  # 计算网格 x 索引
                    pos[1] = id // self.grid_size[0]  # 计算网格 y 索引
                    mask_batch[sampleId,pos[1],pos[0],:] = torch.ones(self.enc_size).bool()  # 该位置通道置 1
                    count+=1  # 邻居序列计数 +1

        return hist_batch, nbrs_batch, mask_batch, lat_enc_batch, lon_enc_batch, fut_batch, op_mask_batch  # 返回批量张量

#________________________________________________________________________________________________________________________________________  # 分隔线





## Custom activation for output layer (Graves, 2015)  # 输出层自定义激活（确保参数合法）
def outputActivation(x):
    muX = x[:,:,0:1]  # 均值 x
    muY = x[:,:,1:2]  # 均值 y
    sigX = x[:,:,2:3]  # 对数标准差 x
    sigY = x[:,:,3:4]  # 对数标准差 y
    rho = x[:,:,4:5]  # 相关系数的未激活值
    sigX = torch.exp(sigX)  # 标准差为正
    sigY = torch.exp(sigY)  # 标准差为正
    rho = torch.tanh(rho)  # 相关系数约束到 (-1,1)
    out = torch.cat([muX, muY, sigX, sigY, rho],dim=2)  # 拼接输出
    return out  # 返回激活后的参数

## Batchwise NLL loss, uses mask for variable output lengths  # 批量 NLL 损失（使用掩码处理变长）
def maskedNLL(y_pred, y_gt, mask):
    acc = torch.zeros_like(mask)  # 累积张量 (T,B,2)
    muX = y_pred[:,:,0]  # 预测均值 x
    muY = y_pred[:,:,1]  # 预测均值 y
    sigX = y_pred[:,:,2]  # 预测标准差 x
    sigY = y_pred[:,:,3]  # 预测标准差 y
    rho = y_pred[:,:,4]  # 预测相关系数
    ohr = torch.pow(1-torch.pow(rho,2),-0.5)  # 1/sqrt(1-rho^2)
    x = y_gt[:,:, 0]  # 真实 x
    y = y_gt[:,:, 1]  # 真实 y
    # If we represent likelihood in feet^(-1):  # 以英尺单位的似然
    out = 0.5*torch.pow(ohr, 2)*(torch.pow(sigX, 2)*torch.pow(x-muX, 2) + torch.pow(sigY, 2)*torch.pow(y-muY, 2) - 2*rho*torch.pow(sigX, 1)*torch.pow(sigY, 1)*(x-muX)*(y-muY)) - torch.log(sigX*sigY*ohr) + 1.8379  # NLL 表达式
    # If we represent likelihood in m^(-1):  # 以米单位的似然（常数不同）
    # out = 0.5 * torch.pow(ohr, 2) * (torch.pow(sigX, 2) * torch.pow(x - muX, 2) + torch.pow(sigY, 2) * torch.pow(y - muY, 2) - 2 * rho * torch.pow(sigX, 1) * torch.pow(sigY, 1) * (x - muX) * (y - muY)) - torch.log(sigX * sigY * ohr) + 1.8379 - 0.5160
    acc[:,:,0] = out  # 写入两个通道，便于与 mask 对齐
    acc[:,:,1] = out
    acc = acc*mask  # 应用掩码
    lossVal = torch.sum(acc)/torch.sum(mask)  # 求平均 NLL
    return lossVal  # 返回损失

## NLL for sequence, outputs sequence of NLL values for each time-step, uses mask for variable output lengths, used for evaluation  # 评估用 NLL（可多模态）
def maskedNLLTest(fut_pred, lat_pred, lon_pred, fut, op_mask, num_lat_classes=3, num_lon_classes = 2,use_maneuvers = True, avg_along_time = False):
    if use_maneuvers:  # 多模态情况
        acc = torch.zeros(op_mask.shape[0],op_mask.shape[1],num_lon_classes*num_lat_classes).cuda()  # 累积张量 (T,B,M)
        count = 0  # 模态计数
        for k in range(num_lon_classes):  # 遍历纵向
            for l in range(num_lat_classes):  # 遍历横向
                wts = lat_pred[:,l]*lon_pred[:,k]  # 该模态权重 = P(lat)*P(lon)
                wts = wts.repeat(len(fut_pred[0]),1)  # 重复到时间维度
                y_pred = fut_pred[k*num_lat_classes + l]  # 取对应模态预测
                y_gt = fut  # 真实未来
                muX = y_pred[:, :, 0]  # 均值 x
                muY = y_pred[:, :, 1]  # 均值 y
                sigX = y_pred[:, :, 2]  # 标准差 x
                sigY = y_pred[:, :, 3]  # 标准差 y
                rho = y_pred[:, :, 4]  # 相关系数
                ohr = torch.pow(1 - torch.pow(rho, 2), -0.5)  # 1/sqrt(1-rho^2)
                x = y_gt[:, :, 0]  # 真值 x
                y = y_gt[:, :, 1]  # 真值 y
                # If we represent likelihood in feet^(-1):  # 以英尺单位
                out = -(0.5*torch.pow(ohr, 2)*(torch.pow(sigX, 2)*torch.pow(x-muX, 2) + 0.5*torch.pow(sigY, 2)*torch.pow(y-muY, 2) - rho*torch.pow(sigX, 1)*torch.pow(sigY, 1)*(x-muX)*(y-muY)) - torch.log(sigX*sigY*ohr) + 1.8379)  # 对数似然
                # If we represent likelihood in m^(-1):  # 以米单位（常数不同）
                # out = -(0.5 * torch.pow(ohr, 2) * (torch.pow(sigX, 2) * torch.pow(x - muX, 2) + torch.pow(sigY, 2) * torch.pow(y - muY, 2) - 2 * rho * torch.pow(sigX, 1) * torch.pow(sigY, 1) * (x - muX) * (y - muY)) - torch.log(sigX * sigY * ohr) + 1.8379 - 0.5160)
                acc[:, :, count] =  out + torch.log(wts)  # 加权模态对数似然
                count+=1  # 模态索引 +1
        acc = -logsumexp(acc, dim = 2)  # 对所有模态做 log-sum-exp 并取负号得到 NLL
        acc = acc * op_mask[:,:,0]  # 应用时间步掩码
        if avg_along_time:  # 返回时间平均
            lossVal = torch.sum(acc) / torch.sum(op_mask[:, :, 0])
            return lossVal
        else:  # 返回每个样本的总 NLL 与有效步数
            lossVal = torch.sum(acc,dim=1)
            counts = torch.sum(op_mask[:,:,0],dim=1)
            return lossVal,counts
    else:  # 单模态情况
        acc = torch.zeros(op_mask.shape[0], op_mask.shape[1], 1).cuda()  # 累积张量
        y_pred = fut_pred  # 预测
        y_gt = fut  # 真值
        muX = y_pred[:, :, 0]  # 均值 x
        muY = y_pred[:, :, 1]  # 均值 y
        sigX = y_pred[:, :, 2]  # 标准差 x
        sigY = y_pred[:, :, 3]  # 标准差 y
        rho = y_pred[:, :, 4]  # 相关系数
        ohr = torch.pow(1 - torch.pow(rho, 2), -0.5)  # 1/sqrt(1-rho^2)
        x = y_gt[:, :, 0]  # 真值 x
        y = y_gt[:, :, 1]  # 真值 y
        # If we represent likelihood in feet^(-1):  # 英尺单位 NLL
        out = 0.5*torch.pow(ohr, 2)*(torch.pow(sigX, 2)*torch.pow(x-muX, 2) + torch.pow(sigY, 2)*torch.pow(y-muY, 2) - 2 * rho*torch.pow(sigX, 1)*torch.pow(sigY, 1)*(x-muX)*(y-muY)) - torch.log(sigX*sigY*ohr) + 1.8379  # NLL 表达式
        # If we represent likelihood in m^(-1):  # 米单位（常数不同）
        # out = 0.5 * torch.pow(ohr, 2) * (torch.pow(sigX, 2) * torch.pow(x - muX, 2) + torch.pow(sigY, 2) * torch.pow(y - muY, 2) - 2 * rho * torch.pow(sigX, 1) * torch.pow(sigY, 1) * (x - muX) * (y - muY)) - torch.log(sigX * sigY * ohr) + 1.8379 - 0.5160
        acc[:, :, 0] = out  # 写入
        acc = acc * op_mask[:, :, 0:1]  # 掩码
        if avg_along_time:  # 时间平均
            lossVal = torch.sum(acc[:, :, 0]) / torch.sum(op_mask[:, :, 0])
            return lossVal
        else:  # 返回每个样本
            lossVal = torch.sum(acc[:,:,0], dim=1)
            counts = torch.sum(op_mask[:, :, 0], dim=1)
            return lossVal,counts

## Batchwise MSE loss, uses mask for variable output lengths  # 批量 MSE（变长掩码）
def maskedMSE(y_pred, y_gt, mask):
    acc = torch.zeros_like(mask)  # 累积张量 (T,B,2)
    muX = y_pred[:,:,0]  # 预测 x
    muY = y_pred[:,:,1]  # 预测 y
    x = y_gt[:,:, 0]  # 真值 x
    y = y_gt[:,:, 1]  # 真值 y
    out = torch.pow(x-muX, 2) + torch.pow(y-muY, 2)  # 平方误差
    acc[:,:,0] = out  # 写入两个通道
    acc[:,:,1] = out
    acc = acc*mask  # 掩码
    lossVal = torch.sum(acc)/torch.sum(mask)  # 平均 MSE
    return lossVal  # 返回损失

## MSE loss for complete sequence, outputs a sequence of MSE values, uses mask for variable output lengths, used for evaluation  # 评估用 MSE（逐样本返回）
def maskedMSETest(y_pred, y_gt, mask):
    acc = torch.zeros_like(mask)  # 累积张量
    muX = y_pred[:, :, 0]  # 预测 x
    muY = y_pred[:, :, 1]  # 预测 y
    x = y_gt[:, :, 0]  # 真值 x
    y = y_gt[:, :, 1]  # 真值 y
    out = torch.pow(x - muX, 2) + torch.pow(y - muY, 2)  # 平方误差
    acc[:, :, 0] = out  # 写入
    acc[:, :, 1] = out
    acc = acc * mask  # 掩码
    lossVal = torch.sum(acc[:,:,0],dim=1)  # 每个样本的总误差
    counts = torch.sum(mask[:,:,0],dim=1)  # 每个样本的有效步数
    return lossVal, counts  # 返回误差与计数

## Helper function for log sum exp calculation:  # 数值稳定的 log-sum-exp
def logsumexp(inputs, dim=None, keepdim=False):
    if dim is None:  # 若未指定维度
        inputs = inputs.view(-1)  # 拉平
        dim = 0  # 在维度 0 上操作
    s, _ = torch.max(inputs, dim=dim, keepdim=True)  # 取稳定偏置 s
    outputs = s + (inputs - s).exp().sum(dim=dim, keepdim=True).log()  # s + log(sum(exp(x-s)))
    if not keepdim:  # 若不保留维度
        outputs = outputs.squeeze(dim)  # 压缩维度
    return outputs  # 返回结果
