import torch
import matplotlib.pyplot as plt
import numpy as np
from model import CS_STG_LSTM
from utils import ngsimDataset
from torch.utils.data import DataLoader
import matplotlib.patches as mpatches

# 网络参数
args = {}
args['use_cuda'] = True
args['encoder_size'] = 64
args['decoder_size'] = 128
args['in_length'] = 16
args['out_length'] = 25
args['grid_size'] = (13, 3)
args['soc_conv_depth'] = 64
args['conv_3x1_depth'] = 16
args['dyn_embedding_size'] = 32
args['input_embedding_size'] = 32
args['num_lat_classes'] = 3
args['num_lon_classes'] = 2
args['use_maneuvers'] = True
args['train_flag'] = False

# 加载模型
net = CS_STG_LSTM(args)
net.load_state_dict(torch.load('trained_models/cslstm_m.tar'))
if args['use_cuda']:
    net = net.cuda()

# 加载测试数据
tsSet = ngsimDataset('data/ValSet.mat')
tsDataloader = DataLoader(tsSet, batch_size=1, shuffle=True, num_workers=0, collate_fn=tsSet.collate_fn)

def visualize_predictions(num_samples=5):
    """可视化几个样本的预测结果"""
    # 设置长宽比为9:16（竖屏比例）
    fig_width = 9
    fig_height = 16
    fig, axes = plt.subplots(num_samples, 1, figsize=(fig_width, fig_height))
    if num_samples == 1:
        axes = [axes]
    
    data_iter = iter(tsDataloader)
    for idx in range(num_samples):
        try:
            data = next(data_iter)
        except StopIteration:
            break
        
        try:
            hist, nbrs, mask, lat_enc, lon_enc, fut, op_mask = data
            
            if args['use_cuda']:
                hist = hist.cuda()
                nbrs = nbrs.cuda()
                mask = mask.cuda()
                lat_enc = lat_enc.cuda()
                lon_enc = lon_enc.cuda()
            
            # 预测
            net.eval()
            with torch.no_grad():
                if args['use_maneuvers']:
                    fut_pred, lat_pred, lon_pred = net(hist, nbrs, mask, lat_enc, lon_enc)
                    
                    # 选择最可能的机动
                    lat_man = torch.argmax(lat_pred[0, :]).item()
                    lon_man = torch.argmax(lon_pred[0, :]).item()
                    indx = lon_man * 3 + lat_man
                    fut_pred_selected = fut_pred[indx][:, 0, :].cpu().numpy()
                else:
                    fut_pred = net(hist, nbrs, mask, lat_enc, lon_enc)
                    fut_pred_selected = fut_pred[:, 0, :].cpu().numpy()
                
                # 获取历史轨迹（相对坐标转换为绝对坐标）
                # hist shape: (time, batch, xy) -> hist_np: (time, xy)
                hist_np = hist[:, 0, :].cpu().numpy()  # shape: (16, 2)
                # fut_true shape: (time, batch, xy) -> fut_true: (time, xy)
                fut_true = fut[:, 0, :].cpu().numpy()  # shape: (25, 2)
                
                # 转换为绝对坐标（以历史最后一个点为原点）
                hist_abs = np.zeros_like(hist_np)
                for t in range(len(hist_np)):
                    if t == 0:
                        hist_abs[t] = hist_np[t]
                    else:
                        hist_abs[t] = hist_abs[t-1] + hist_np[t]
                
                fut_true_abs = np.zeros_like(fut_true)
                for t in range(len(fut_true)):
                    if t == 0:
                        fut_true_abs[t] = hist_abs[-1] + fut_true[t]
                    else:
                        fut_true_abs[t] = fut_true_abs[t-1] + fut_true[t]
                
                fut_pred_abs = np.zeros((len(fut_pred_selected), 2))  # 使用固定shape
                for t in range(len(fut_pred_selected)):
                    if t == 0:
                        fut_pred_abs[t] = hist_abs[-1] + fut_pred_selected[t, :2]  # 只取均值
                    else:
                        fut_pred_abs[t] = fut_pred_abs[t-1] + fut_pred_selected[t, :2]
                
                # 绘图
                ax = axes[idx]
                
                # Historical trajectory
                ax.plot(hist_abs[:, 0], hist_abs[:, 1], 'b-', linewidth=2, label='Historical')
                ax.plot(hist_abs[-1, 0], hist_abs[-1, 1], 'bo', markersize=8, label='Current')
                
                # Ground truth future trajectory (marker every 5 frames = 1 second at 5Hz)
                ax.plot(fut_true_abs[:, 0], fut_true_abs[:, 1], 'g-', linewidth=2, label='Ground Truth')
                # 每5帧标记一个点（0.2秒一帧，5帧=1秒）
                for i in range(0, len(fut_true_abs), 5):
                    ax.plot(fut_true_abs[i, 0], fut_true_abs[i, 1], 'go', markersize=6)
                
                # Predicted trajectory (marker every 5 frames = 1 second at 5Hz)
                ax.plot(fut_pred_abs[:, 0], fut_pred_abs[:, 1], 'r--', linewidth=2, label='Predicted')
                # 每5帧标记一个点（0.2秒一帧，5帧=1秒）
                for i in range(0, len(fut_pred_abs), 5):
                    ax.plot(fut_pred_abs[i, 0], fut_pred_abs[i, 1], 'rs', markersize=6)
                
                # 添加箭头表示方向
                if len(hist_abs) > 1:
                    dx, dy = hist_abs[-1, 0] - hist_abs[-2, 0], hist_abs[-1, 1] - hist_abs[-2, 1]
                    ax.arrow(hist_abs[-1, 0], hist_abs[-1, 1], dx*2, dy*2, 
                            head_width=0.3, head_length=0.2, fc='blue', ec='blue')
                
                # 设置坐标轴范围，留一些边距
                all_x = np.concatenate([hist_abs[:, 0], fut_true_abs[:, 0], fut_pred_abs[:, 0]])
                all_y = np.concatenate([hist_abs[:, 1], fut_true_abs[:, 1], fut_pred_abs[:, 1]])
                x_margin = (all_x.max() - all_x.min()) * 0.1
                y_margin = (all_y.max() - all_y.min()) * 0.1
                ax.set_xlim(all_x.min() - x_margin, all_x.max() + x_margin)
                ax.set_ylim(all_y.min() - y_margin, all_y.max() + y_margin)
                
                ax.set_xlabel('X (meters)')
                ax.set_ylabel('Y (meters)')
                ax.set_title(f'Sample {idx+1}')
                ax.legend()
                ax.grid(True, alpha=0.3)
                ax.set_aspect('equal')
                
        except Exception as e:
            print(f"样本 {idx+1} 处理失败: {e}")
            continue
    
    plt.tight_layout()
    plt.savefig('trajectory_predictions.png', dpi=150, bbox_inches='tight')
    print("可视化结果已保存到 trajectory_predictions.png")
    plt.show()

if __name__ == '__main__':
    print("开始可视化轨迹预测...")
    visualize_predictions(num_samples=5)
