import os
import pandas as pd
import numpy as np

# 根目录和输出目录
root_dir = "D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_ZH"
output_dir = "D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_ZH"

# 动作标签映射
# 动作标签映射
action_labels = ["six", "seven", "eight", "nine"]
label_mapping = {
    "six": 6, "seven": 7, "eight": 8, "nine": 9
}

# 初始化存储特征和标签的列表
all_features = []
label_list = []

# 遍历每个动作标签
for action_label in action_labels:
    for trial in range(0, 10):  # 每个动作有5次实例
        # 构建文件路径
        lh_3d_file_path = os.path.join(root_dir, action_label, f"{trial}/lh_Normalized_3D.txt")
        lh_Area_file_path = os.path.join(root_dir, action_label, f"{trial}/lh_Surface_Area.txt")

        # 检查文件是否存在
        if not (os.path.exists(lh_3d_file_path) and os.path.exists(lh_Area_file_path)):
            print(f"缺少文件: 动作 {action_label} 的实例 {trial}。跳过该实例。")
            continue

        # 读取3D坐标数据
        lh_3d_frames = pd.read_csv(lh_3d_file_path, header=None, sep='\s+').values

        # 读取表面积数据，表面积文件只有一行，30个数值
        lh_Area_frames = pd.read_csv(lh_Area_file_path, header=None, sep='\s+').values.flatten()

        # 检查帧数是否正确
        if lh_3d_frames.shape[0] != 30 or lh_Area_frames.shape[0] != 30:
            print(f"动作 {action_label} 的实例 {trial} 的帧数不正确。跳过该实例。")
            continue

        # 存储每个实例的特征
        trial_features = []

        # 每一帧都有21个关键点的3D坐标
        for frame_index in range(30):
            lh_3d_frame = lh_3d_frames[frame_index]
            lh_Area = lh_Area_frames[frame_index]

            # 将表面积扩展为与关键点数量相同的长度
            area_repeated = np.full((21, 1), lh_Area)

            # 将3D坐标和表面积组合为单一特征矩阵
            combined_frame = np.column_stack((lh_3d_frame.reshape(21, 3), area_repeated))
            trial_features.append(combined_frame)

        # 将试验特征添加到总特征列表中
        all_features.append(trial_features)

        # 使用映射关系转换标签
        label = label_mapping[action_label]
        label_list.append(label)  # 每个试验对应一个标签

# 将数据合并为一个大的特征数组
combined_fea = np.array(all_features)
combined_label = np.array(label_list)

# 打印特征和标签数组的形状
print(combined_fea.shape)  # 应输出 (20, 30, 21, 4)
print(combined_label.shape)  # 应输出 (20,)

# 存储为NumPy数组
np.save(os.path.join(output_dir, 'fea_lh_3d&MianJi_DuoWei.npy'), combined_fea)
np.save(os.path.join(output_dir, 'label_lh_3d&MianJi_DuoWei.npy'), combined_label)