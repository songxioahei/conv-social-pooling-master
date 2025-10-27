#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据预处理脚本：将NGSIM轨迹数据划分为训练集和测试集
- 测试集由3个子集各1/4的轨迹组成
- 轨迹切分为8秒片段（3秒历史+5秒预测）
- 10Hz采样率，LSTM输入前进行2倍降采样
- 输出mat格式文件供train.py使用
"""

import pandas as pd
import numpy as np
import scipy.io as sio
import os
from collections import defaultdict
import random

class TrajectoryProcessor:
    def __init__(self, data_dir='data', output_dir='data'):
        """
        初始化轨迹处理器
        
        Args:
            data_dir: 原始数据目录
            output_dir: 输出数据目录
        """
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.original_freq = 10  # 原始采样率 10Hz
        self.target_freq = 5     # 降采样后 5Hz
        self.history_seconds = 3  # 历史轨迹长度（秒）
        self.future_seconds = 5   # 预测轨迹长度（秒）
        self.segment_seconds = 8  # 总片段长度（秒）
        
        # 计算采样点数
        self.history_frames = int(self.history_seconds * self.original_freq)  # 30帧
        self.future_frames = int(self.future_seconds * self.original_freq)    # 50帧
        self.segment_frames = int(self.segment_seconds * self.original_freq)  # 80帧
        
        # 降采样后的帧数
        self.history_frames_downsampled = int(self.history_frames / 2)  # 15帧
        self.future_frames_downsampled = int(self.future_frames / 2)    # 25帧
        
        print(f"轨迹处理参数:")
        print(f"  原始采样率: {self.original_freq}Hz")
        print(f"  降采样后: {self.target_freq}Hz")
        print(f"  历史轨迹: {self.history_seconds}秒 ({self.history_frames}帧 -> {self.history_frames_downsampled}帧)")
        print(f"  预测轨迹: {self.future_seconds}秒 ({self.future_frames}帧 -> {self.future_frames_downsampled}帧)")
        print(f"  总片段: {self.segment_seconds}秒 ({self.segment_frames}帧)")

    def load_trajectory_data(self, csv_file):
        """
        加载单个CSV文件的轨迹数据
        
        Args:
            csv_file: CSV文件路径
            
        Returns:
            DataFrame: 轨迹数据
        """
        print(f"正在加载: {csv_file}")
        df = pd.read_csv(csv_file)
        
        # 选择需要的列
        required_cols = ['Vehicle_ID', 'Frame_ID', 'Global_Time', 'Local_X', 'Local_Y', 'Lane_ID']
        df = df[required_cols].copy()
        
        # 按车辆ID和时间排序
        df = df.sort_values(['Vehicle_ID', 'Frame_ID'])
        
        # 确保数值列为正确的数据类型
        numeric_cols = ['Vehicle_ID', 'Frame_ID', 'Global_Time', 'Local_X', 'Local_Y', 'Lane_ID']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # 删除包含NaN的行
        df = df.dropna()
        
        print(f"  加载了 {len(df)} 条记录，涉及 {df['Vehicle_ID'].nunique()} 辆车")
        return df

    def detect_lateral_maneuver(self, veh_traj, current_idx):
        """
        检测横向机动动作
        
        Args:
            veh_traj: 车辆轨迹数据
            current_idx: 当前时刻索引
            
        Returns:
            int: 横向机动类别 (1=直行, 2=左变道, 3=右变道)
        """
        try:
            # 获取当前车道
            current_lane = int(veh_traj.iloc[current_idx]['Lane_ID'])
            
            # 检查前后40帧的车道变化
            ub = min(len(veh_traj) - 1, current_idx + 40)
            lb = max(0, current_idx - 40)
            
            if ub == current_idx or lb == current_idx:
                return 1  # 直行
            
            future_lane = int(veh_traj.iloc[ub]['Lane_ID'])
            past_lane = int(veh_traj.iloc[lb]['Lane_ID'])
            
            # 判断车道变化
            if future_lane > current_lane or current_lane > past_lane:
                return 3  # 右变道
            elif future_lane < current_lane or current_lane < past_lane:
                return 2  # 左变道
            else:
                return 1  # 直行
        except (ValueError, TypeError) as e:
            print(f"警告: 横向机动检测失败 - {e}")
            return 1  # 默认直行

    def detect_longitudinal_maneuver(self, veh_traj, current_idx):
        """
        检测纵向机动动作
        
        Args:
            veh_traj: 车辆轨迹数据
            current_idx: 当前时刻索引
            
        Returns:
            int: 纵向机动类别 (1=匀速/加速, 2=减速)
        """
        # 检查前后帧范围
        ub = min(len(veh_traj) - 1, current_idx + 50)
        lb = max(0, current_idx - 30)
        
        if ub == current_idx or lb == current_idx:
            return 1  # 匀速
        
        try:
            # 确保数据是数值类型
            current_y = float(veh_traj.iloc[current_idx]['Local_Y'])
            lb_y = float(veh_traj.iloc[lb]['Local_Y'])
            ub_y = float(veh_traj.iloc[ub]['Local_Y'])
            
            # 计算历史速度和未来速度
            hist_speed = (current_y - lb_y) / (current_idx - lb)
            fut_speed = (ub_y - current_y) / (ub - current_idx)
            
            # 判断速度变化
            if hist_speed == 0 or fut_speed / hist_speed < 0.8:
                return 2  # 减速
            else:
                return 1  # 匀速/加速
        except (ValueError, TypeError) as e:
            print(f"警告: 纵向机动检测失败 - {e}")
            return 1  # 默认匀速

    def build_social_grid(self, df, current_time, current_lane, current_y, current_x):
        """
        构建社交网格
        
        Args:
            df: 轨迹数据DataFrame
            current_time: 当前时间
            current_lane: 当前车道
            current_y: 当前Y坐标
            current_x: 当前X坐标
            
        Returns:
            list: 39个网格位置的车辆ID列表
        """
        grid = [0] * 39  # 13x3网格
        
        try:
            # 获取当前时刻的所有车辆
            current_frame = df[df['Global_Time'] == current_time].copy()
            
            # 处理左车道
            left_lane = current_frame[current_frame['Lane_ID'] == current_lane - 1]
            for _, vehicle in left_lane.iterrows():
                y_diff = float(vehicle['Local_Y']) - float(current_y)
                if abs(y_diff) < 90:  # 90米范围内
                    grid_idx = 1 + round((y_diff + 90) / 15)
                    if 0 <= grid_idx < 13:
                        grid[grid_idx] = int(vehicle['Vehicle_ID'])
            
            # 处理当前车道
            ego_lane = current_frame[current_frame['Lane_ID'] == current_lane]
            for _, vehicle in ego_lane.iterrows():
                y_diff = float(vehicle['Local_Y']) - float(current_y)
                if abs(y_diff) < 90 and y_diff != 0:  # 排除自己
                    grid_idx = 14 + round((y_diff + 90) / 15)
                    if 13 <= grid_idx < 26:
                        grid[grid_idx] = int(vehicle['Vehicle_ID'])
            
            # 处理右车道
            right_lane = current_frame[current_frame['Lane_ID'] == current_lane + 1]
            for _, vehicle in right_lane.iterrows():
                y_diff = float(vehicle['Local_Y']) - float(current_y)
                if abs(y_diff) < 90:
                    grid_idx = 27 + round((y_diff + 90) / 15)
                    if 26 <= grid_idx < 39:
                        grid[grid_idx] = int(vehicle['Vehicle_ID'])
        except (ValueError, TypeError) as e:
            print(f"警告: 社交网格构建失败 - {e}")
        
        return grid

    def extract_trajectory_segments(self, df):
        """
        从轨迹数据中提取8秒片段
        
        Args:
            df: 轨迹数据DataFrame
            
        Returns:
            list: 轨迹片段列表
        """
        segments = []
        vehicle_groups = df.groupby('Vehicle_ID')
        
        for veh_id, veh_data in vehicle_groups:
            veh_data = veh_data.reset_index(drop=True)
            
            # 检查轨迹长度是否足够
            if len(veh_data) < self.segment_frames:
                continue
                
            # 滑动窗口提取片段，步长为片段长度的一半
            step_size = self.segment_frames // 2
            for start_idx in range(0, len(veh_data) - self.segment_frames + 1, step_size):
                end_idx = start_idx + self.segment_frames
                segment = veh_data.iloc[start_idx:end_idx].copy()
                
                # 检查时间连续性
                time_diffs = segment['Global_Time'].diff().dropna()
                if len(time_diffs) > 0 and (time_diffs > 200).any():  # 超过200ms间隔认为不连续
                    continue
                    
                # 提取历史轨迹（前3秒）
                hist_start = start_idx
                hist_end = start_idx + self.history_frames
                hist_segment = veh_data.iloc[hist_start:hist_end].copy()
                
                # 提取未来轨迹（后5秒）
                fut_start = start_idx + self.history_frames
                fut_end = start_idx + self.segment_frames
                fut_segment = veh_data.iloc[fut_start:fut_end].copy()
                
                # 检查历史轨迹和未来轨迹的完整性
                if len(hist_segment) < self.history_frames or len(fut_segment) < self.future_frames:
                    continue
                
                # 获取当前时刻信息
                current_idx = start_idx + self.history_frames - 1
                current_time = hist_segment.iloc[-1]['Global_Time']
                current_lane = hist_segment.iloc[-1]['Lane_ID']
                current_x = hist_segment.iloc[-1]['Local_X']
                current_y = hist_segment.iloc[-1]['Local_Y']
                
                # 检测机动动作
                lat_maneuver = self.detect_lateral_maneuver(veh_data, current_idx)
                lon_maneuver = self.detect_longitudinal_maneuver(veh_data, current_idx)
                
                # 构建社交网格
                social_grid = self.build_social_grid(df, current_time, current_lane, current_y, current_x)
                
                # 计算相对位置（以历史轨迹最后一个点为参考）
                ref_x = current_x
                ref_y = current_y
                
                # 历史轨迹相对位置
                hist_relative = np.column_stack([
                    hist_segment['Local_X'].values - ref_x,
                    hist_segment['Local_Y'].values - ref_y
                ])
                
                # 未来轨迹相对位置
                fut_relative = np.column_stack([
                    fut_segment['Local_X'].values - ref_x,
                    fut_segment['Local_Y'].values - ref_y
                ])
                
                # 降采样（每2帧取1帧）
                hist_downsampled = hist_relative[::2]
                fut_downsampled = fut_relative[::2]
                
                # 确保降采样后的长度正确
                if len(hist_downsampled) < self.history_frames_downsampled:
                    # 如果长度不足，用最后一个值填充
                    last_point = hist_downsampled[-1] if len(hist_downsampled) > 0 else [0, 0]
                    padding = np.tile(last_point, (self.history_frames_downsampled - len(hist_downsampled), 1))
                    hist_downsampled = np.vstack([hist_downsampled, padding])
                else:
                    hist_downsampled = hist_downsampled[:self.history_frames_downsampled]
                
                if len(fut_downsampled) < self.future_frames_downsampled:
                    # 如果长度不足，用最后一个值填充
                    last_point = fut_downsampled[-1] if len(fut_downsampled) > 0 else [0, 0]
                    padding = np.tile(last_point, (self.future_frames_downsampled - len(fut_downsampled), 1))
                    fut_downsampled = np.vstack([fut_downsampled, padding])
                else:
                    fut_downsampled = fut_downsampled[:self.future_frames_downsampled]
                
                segments.append({
                    'vehicle_id': veh_id,
                    'frame_id': segment.iloc[self.history_frames-1]['Frame_ID'],  # 当前时刻的帧ID
                    'global_time': current_time,
                    'history': hist_downsampled,
                    'future': fut_downsampled,
                    'lane_id': current_lane,
                    'lat_maneuver': lat_maneuver,
                    'lon_maneuver': lon_maneuver,
                    'current_x': float(current_x),
                    'current_y': float(current_y),
                    'social_grid': social_grid
                })
        
        print(f"  提取了 {len(segments)} 个轨迹片段")
        return segments

    def split_dataset(self, all_segments):
        """
        划分训练集和测试集
        测试集由每个子集1/4的轨迹组成
        
        Args:
            all_segments: 所有轨迹片段
            
        Returns:
            tuple: (train_segments, test_segments)
        """
        # 按数据集分组
        dataset_groups = defaultdict(list)
        for segment in all_segments:
            # 根据车辆ID范围判断数据集
            veh_id = segment['vehicle_id']
            if veh_id <= 1000:
                dataset_groups['0400pm-0415pm'].append(segment)
            elif veh_id <= 2000:
                dataset_groups['0500pm-0515pm'].append(segment)
            else:
                dataset_groups['0515pm-0530pm'].append(segment)
        
        train_segments = []
        test_segments = []
        
        for dataset_name, segments in dataset_groups.items():
            print(f"处理数据集 {dataset_name}: {len(segments)} 个片段")
            
            # 随机打乱
            random.shuffle(segments)
            
            # 取1/4作为测试集
            test_size = len(segments) // 4
            test_segments.extend(segments[:test_size])
            train_segments.extend(segments[test_size:])
            
            print(f"  测试集: {test_size} 个片段")
            print(f"  训练集: {len(segments) - test_size} 个片段")
        
        print(f"总训练集: {len(train_segments)} 个片段")
        print(f"总测试集: {len(test_segments)} 个片段")
        
        return train_segments, test_segments

    def create_mat_data(self, segments, dataset_name):
        """
        创建适用于train.py的mat格式数据
        
        Args:
            segments: 轨迹片段列表
            dataset_name: 数据集名称
            
        Returns:
            dict: mat文件数据
        """
        print(f"创建 {dataset_name} 的mat数据...")
        
        # 构建原始->连续车辆ID映射（基于所有片段中出现的车辆）
        vehicle_id_map = {}
        new_vehicle_id = 1
        for seg in segments:
            vid = seg['vehicle_id']
            if vid not in vehicle_id_map:
                vehicle_id_map[vid] = new_vehicle_id
                new_vehicle_id += 1

        # 使用全量数据构建每车完整轨迹 tracks，列为 [Frame_ID, Local_X, Local_Y]
        # 需要 self.df_full 已由 process_all_datasets 设置
        if not hasattr(self, 'df_full'):
            raise RuntimeError('df_full 未设置，无法构建完整 tracks')

        tracks_dict = {}
        grp = self.df_full.groupby('Vehicle_ID')
        for orig_vid, g in grp:
            if orig_vid not in vehicle_id_map:
                # 仅为在片段中出现过的车辆生成 track，以控制体积
                continue
            g2 = g[['Frame_ID', 'Local_X', 'Local_Y']].copy()
            g2 = g2.sort_values('Frame_ID')
            # 存储为 3xT（行：Frame_ID, Local_X, Local_Y），以匹配 utils.py 的 transpose 期望
            arr = g2.to_numpy(dtype=np.float64).T
            tracks_dict[vehicle_id_map[orig_vid]] = arr

        max_veh_id = max(vehicle_id_map.values()) if vehicle_id_map else 0

        # 生成 traj 行，列顺序与 utils/matlab 一致：
        # [1:dsId, 2:vehId, 3:Frame, 4:Local_X, 5:Local_Y, 6:Lane_Id, 7:Lateral, 8:Longitudinal, 9-47:邻居ID]
        traj_data = []
        for seg in segments:
            mapped_vid = vehicle_id_map[seg['vehicle_id']]
            # 将社交网格中的原始车辆ID映射到新的连续ID
            remapped_grid = []
            for nid in seg['social_grid']:
                if nid == 0:
                    remapped_grid.append(0)
                else:
                    remapped_grid.append(vehicle_id_map.get(int(nid), 0))

            traj_row = [
                1,  # dsId 固定为 1
                mapped_vid,
                float(seg['frame_id']),
                float(seg.get('current_x', 0.0)),
                float(seg.get('current_y', 0.0)),
                int(seg['lane_id']),
                int(seg['lat_maneuver']),
                int(seg['lon_maneuver']),
                *remapped_grid
            ]
            traj_data.append(traj_row)

        traj_array = np.array(traj_data, dtype=np.float64)

        # 生成 tracks 为 2D 对象数组：T[dataset_id][vehicle_id]，每元素为 (Ti,3)
        tracks_list = []
        for vid in range(1, max_veh_id + 1):
            if vid in tracks_dict:
                tracks_list.append(tracks_dict[vid])
            else:
                tracks_list.append(np.empty((0, 3), dtype=np.float64))

        tracks_array = np.empty((1, max_veh_id), dtype=object)
        for i, arr in enumerate(tracks_list):
            tracks_array[0, i] = arr

        mat_data = {
            'traj': traj_array,
            'tracks': tracks_array
        }

        print(f"  traj shape: {traj_array.shape}")
        print(f"  tracks shape: {tracks_array.shape}")
        print(f"  最大车辆ID: {max_veh_id}")

        return mat_data

    def process_all_datasets(self):
        """
        处理所有数据集
        """
        print("开始处理所有数据集...")
        
        # 新的数据文件
        data_file = 'Next_Generation_Simulation_(NGSIM)_Vehicle_Trajectories_and_Supporting_Data_20251021.csv'
        csv_path = os.path.join(self.data_dir, data_file)
        
        if not os.path.exists(csv_path):
            print(f"错误: 数据文件不存在 {csv_path}")
            return
        
        print(f"处理数据文件: {data_file}")
        
        # 由于文件很大，我们分批处理
        print("正在加载数据文件（这可能需要一些时间）...")
        df = self.load_trajectory_data(csv_path)
        # 保存到实例以在 create_mat_data 中构建完整 tracks
        self.df_full = df.copy()
        
        # 检查数据列名
        print(f"数据列名: {list(df.columns)}")
        
        # 根据实际列名调整
        if 'Vehicle_ID' in df.columns:
            vehicle_col = 'Vehicle_ID'
        elif 'vehicle_id' in df.columns:
            vehicle_col = 'vehicle_id'
        else:
            print("错误: 找不到车辆ID列")
            return
            
        if 'Frame_ID' in df.columns:
            frame_col = 'Frame_ID'
        elif 'frame_id' in df.columns:
            frame_col = 'frame_id'
        else:
            print("错误: 找不到帧ID列")
            return
            
        if 'Global_Time' in df.columns:
            time_col = 'Global_Time'
        elif 'global_time' in df.columns:
            time_col = 'global_time'
        else:
            print("错误: 找不到时间列")
            return
            
        if 'Local_X' in df.columns:
            x_col = 'Local_X'
        elif 'local_x' in df.columns:
            x_col = 'local_x'
        else:
            print("错误: 找不到X坐标列")
            return
            
        if 'Local_Y' in df.columns:
            y_col = 'Local_Y'
        elif 'local_y' in df.columns:
            y_col = 'local_y'
        else:
            print("错误: 找不到Y坐标列")
            return
        
        # 检查车道ID列
        if 'Lane_ID' in df.columns:
            lane_col = 'Lane_ID'
        elif 'lane_id' in df.columns:
            lane_col = 'lane_id'
        else:
            print("警告: 找不到车道ID列，将使用默认值1")
            # 添加默认车道ID列
            df['Lane_ID'] = 1
            lane_col = 'Lane_ID'
        
        # 选择需要的列
        required_cols = [vehicle_col, frame_col, time_col, x_col, y_col, lane_col]
        df = df[required_cols].copy()
        
        # 重命名列以保持一致性
        df.columns = ['Vehicle_ID', 'Frame_ID', 'Global_Time', 'Local_X', 'Local_Y', 'Lane_ID']
        
        # 按车辆ID和时间排序
        df = df.sort_values(['Vehicle_ID', 'Frame_ID'])
        
        # 确保数值列为正确的数据类型
        numeric_cols = ['Vehicle_ID', 'Frame_ID', 'Global_Time', 'Local_X', 'Local_Y', 'Lane_ID']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # 删除包含NaN的行
        df = df.dropna()
        
        print(f"处理后的数据: {len(df)} 条记录，涉及 {df['Vehicle_ID'].nunique()} 辆车")
        
        # 提取轨迹片段
        segments = self.extract_trajectory_segments(df)
        
        print(f"总共提取了 {len(segments)} 个轨迹片段")
        
        # 划分训练集和测试集
        train_segments, test_segments = self.split_dataset(segments)
        
        # 创建mat文件数据
        train_mat = self.create_mat_data(train_segments, "训练集")
        test_mat = self.create_mat_data(test_segments, "测试集")
        
        # 保存mat文件
        os.makedirs(self.output_dir, exist_ok=True)
        
        train_file = os.path.join(self.output_dir, 'TrainSet.mat')
        test_file = os.path.join(self.output_dir, 'ValSet.mat')
        
        print(f"保存训练集到: {train_file}")
        sio.savemat(train_file, train_mat)
        
        print(f"保存测试集到: {test_file}")
        sio.savemat(test_file, test_mat)
        
        print("数据处理完成！")
        
        # 验证生成的文件
        self.verify_generated_files(train_file, test_file)

    def verify_generated_files(self, train_file, test_file):
        """
        验证生成的mat文件
        
        Args:
            train_file: 训练集文件路径
            test_file: 测试集文件路径
        """
        print("\n验证生成的文件...")
        
        # 验证训练集
        try:
            train_data = sio.loadmat(train_file)
            print(f"训练集验证成功:")
            print(f"  traj shape: {train_data['traj'].shape}")
            print(f"  tracks shape: {train_data['tracks'].shape}")
            if len(train_data['tracks']) > 0 and len(train_data['tracks'][0]) > 0:
                print(f"  历史轨迹长度: {len(train_data['tracks'][0][0])}")
                print(f"  轨迹数据列数: {train_data['tracks'][0][0].shape[1] if len(train_data['tracks'][0][0]) > 0 else 0}")
        except Exception as e:
            print(f"训练集验证失败: {e}")
        
        # 验证测试集
        try:
            test_data = sio.loadmat(test_file)
            print(f"测试集验证成功:")
            print(f"  traj shape: {test_data['traj'].shape}")
            print(f"  tracks shape: {test_data['tracks'].shape}")
            if len(test_data['tracks']) > 0 and len(test_data['tracks'][0]) > 0:
                print(f"  历史轨迹长度: {len(test_data['tracks'][0][0])}")
                print(f"  轨迹数据列数: {test_data['tracks'][0][0].shape[1] if len(test_data['tracks'][0][0]) > 0 else 0}")
        except Exception as e:
            print(f"测试集验证失败: {e}")

def main():
    """
    主函数
    """
    # 设置随机种子以确保可重复性
    random.seed(42)
    np.random.seed(42)
    
    # 创建轨迹处理器
    processor = TrajectoryProcessor()
    
    # 处理所有数据集
    processor.process_all_datasets()

if __name__ == "__main__":
    main()