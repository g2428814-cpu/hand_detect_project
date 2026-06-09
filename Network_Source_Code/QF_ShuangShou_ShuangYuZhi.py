# import os
# import numpy as np
# import shutil
# import matplotlib.pyplot as plt
# import matplotlib
# #                                       ///////////////没有计算7个特定面积////////////////////////
# # 设置中文字体，防止中文显示乱码
# matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 设置字体为黑体
#
# # 读取按行存储的数据文件
# def read_line_based_data(file_path):
#     data = []
#     with open(file_path, 'r') as f:
#         for line in f:
#             nums = line.strip().split()
#             data.append(nums)
#     return data
#
# # 读取按列存储的数据文件
# def read_column_based_data(file_path):
#     with open(file_path, 'r') as f:
#         line = f.readline()
#         nums = line.strip().split()
#     return nums
#
# # 余弦相似度计算函数
# def cosine_similarity(A, B):
#     norm_A = np.linalg.norm(A)
#     norm_B = np.linalg.norm(B)
#     if norm_A == 0 or norm_B == 0:
#         return 0
#     dot_product = np.dot(A, B)
#     return np.abs(dot_product) / (norm_A * norm_B)
#
# # 将数据展平为1维向量
# def flatten_data(data):
#     return np.array(data).flatten().astype(float)
#
# # 计算最终特征值
# def compute_features(lh_data, rh_data):
#     features = []
#     for i in range(1, len(lh_data)):
#         lh_vector_1 = flatten_data(lh_data[i - 1])
#         lh_vector_2 = flatten_data(lh_data[i])
#         rh_vector_1 = flatten_data(rh_data[i - 1])
#         rh_vector_2 = flatten_data(rh_data[i])
#
#         lh_similarity = cosine_similarity(lh_vector_1, lh_vector_2)
#         rh_similarity = cosine_similarity(rh_vector_1, rh_vector_2)
#
#         features.append(lh_similarity + rh_similarity)
#
#     return np.array(features)
#
# # 设定阈值范围
# MIN_FEATURE_VALUE = 1.9995
# MAX_FEATURE_VALUE = 2.00
# MIN_FRAME_COUNT = 30  # 最少需要30帧
# MAX_FRAME_GAP = 1     # 最多允许相差1帧
#
# # 设置数据路径
# data_path = r'D:\pythonProject\mediapipe\Number_Data_New_HHB\HHB_Z'
# image_path = os.path.join(data_path, 'image')
#
# # 读取原始数据
# original_lh_3D = read_line_based_data(os.path.join(data_path, 'lh_3D.txt'))
# original_rh_3D = read_line_based_data(os.path.join(data_path, 'rh_3D.txt'))
#
# # 将读取的数据转换为浮点数
# original_lh_3D = [[float(num) for num in frame] for frame in original_lh_3D]
# original_rh_3D = [[float(num) for num in frame] for frame in original_rh_3D]
#
# # 去除前10帧用于处理
# original_removed_frames = 10
# processed_lh_3D = original_lh_3D[original_removed_frames:]
# processed_rh_3D = original_rh_3D[original_removed_frames:]
#
# # 计算特征值
# final_features = compute_features(processed_lh_3D, processed_rh_3D)
# final_features = np.nan_to_num(final_features, nan=0)
#
# # 获取特征值范围内的帧
# valid_frames = (final_features >= MIN_FEATURE_VALUE) & (final_features <= MAX_FEATURE_VALUE)
#
# # 寻找稳定段：连续的有效帧至少为30帧
# stable_segments = []
# i = 0
# while i <= len(final_features) - MIN_FRAME_COUNT:
#     if np.all(valid_frames[i:i + MIN_FRAME_COUNT]):
#         stable_segments.append((i, i + MIN_FRAME_COUNT - 1))
#         i += MIN_FRAME_COUNT
#     else:
#         i += 1
#
# # 合并相隔不超过1帧的稳定段
# merged_segments = []
# if stable_segments:
#     merged_segments.append(stable_segments[0])
#     for i in range(1, len(stable_segments)):
#         prev_start, prev_end = merged_segments[-1]
#         curr_start, curr_end = stable_segments[i]
#
#         if curr_start - prev_end <= MAX_FRAME_GAP:
#             merged_segments[-1] = (prev_start, curr_end)
#         else:
#             merged_segments.append(stable_segments[i])
#
# # 输出合并后的稳定段信息
# print(f"合并后的稳定段数：{len(merged_segments)}")
# for idx, (start, end) in enumerate(merged_segments):
#     # 映射回原始帧数：处理后帧 + removed_frames
#     original_start = start + original_removed_frames
#     original_end = end + original_removed_frames
#     print(f"第{idx + 1}段稳定帧：帧 {original_start} 到 {original_end}，共 {end - start + 1} 帧")
#
# # 保存合并后的稳定帧对应的图片
# output_dir = os.path.join(data_path, 'stable_images_30')
# if not os.path.exists(output_dir):
#     os.makedirs(output_dir)
#
# for idx, (start, end) in enumerate(merged_segments):
#     segment_dir = os.path.join(output_dir, f'segment_{idx + 1}')
#     if not os.path.exists(segment_dir):
#         os.makedirs(segment_dir)
#
#     # 获取稳定段的中间30帧
#     segment_length = end - start + 1
#     if segment_length >= 30:
#         mid_start = start + (segment_length - 30) // 2
#         mid_end = mid_start + 30 - 1
#     else:
#         mid_start = start
#         mid_end = end
#
#     # 保存中间30帧的图片
#     for i in range(mid_start, mid_end + 1):
#         # 计算原始帧数：处理后帧 + removed_frames
#         original_frame_number = i + original_removed_frames
#         image_file = os.path.join(image_path, f'{original_frame_number}.jpg')
#         if os.path.exists(image_file):
#             shutil.copy(image_file, segment_dir)
#         else:
#             print(f"警告：图片 {image_file} 不存在。")
#
# print("合并后的稳定帧图片（中间30帧）已保存。")
#
# # 读取所有相关数据文件
# # 定义按行存储和按列存储的文件列表
# line_based_files = [
#     'lh_3D.txt',
#     'lh_7_Area.txt',
#     'lh_Normalized_3D.txt',
#     'lh_Normalized_Relative_Distance.txt',
#     'rh_3D.txt',
#     'rh_7_Area.txt',
#     'rh_Normalized_3D.txt',
#     'rh_Normalized_Relative_Distance.txt'
# ]
#
# column_based_files = [
#     'lh_Surface_Area.txt',
#     'lh_Volume.txt',
#     'rh_Surface_Area.txt',
#     'rh_Volume.txt'
# ]
#
# # 预先读取所有按行存储的文件数据（原始数据，不去除前10帧）
# line_based_data_original = {}
# for filename in line_based_files:
#     file_path = os.path.join(data_path, filename)
#     if os.path.exists(file_path):
#         data = read_line_based_data(file_path)
#         # 转换为浮点数
#         data = [[float(num) for num in frame] for frame in data]
#         line_based_data_original[filename] = data
#     else:
#         print(f"警告：文件 {file_path} 不存在。")
#         line_based_data_original[filename] = []
#
# # 预先读取所有按列存储的文件数据（原始数据，不去除前10帧）
# column_based_data_original = {}
# for filename in column_based_files:
#     file_path = os.path.join(data_path, filename)
#     if os.path.exists(file_path):
#         data = read_column_based_data(file_path)
#         # 转换为浮点数
#         data = [float(num) for num in data]
#         column_based_data_original[filename] = data
#     else:
#         print(f"警告：文件 {file_path} 不存在。")
#         column_based_data_original[filename] = []
#
# # 为每个稳定段提取并保存相应的数据
# for idx, (start, end) in enumerate(merged_segments):
#     segment_dir = os.path.join(output_dir, f'segment_{idx + 1}')
#
#     # 获取稳定段的中间30帧或全部帧
#     segment_length = end - start + 1
#     if segment_length >= 30:
#         mid_start = start + (segment_length - 30) // 2
#         mid_end = mid_start + 30 - 1
#     else:
#         mid_start = start
#         mid_end = end
#
#     # 计算对应的原始帧数
#     original_mid_start = mid_start + original_removed_frames
#     original_mid_end = mid_end + original_removed_frames
#
#     # 提取按行存储的数据
#     for filename in line_based_files:
#         original_data = line_based_data_original.get(filename, [])
#         if not original_data:
#             continue
#
#         # 提取对应帧的数据
#         extracted_lines = original_data[original_mid_start: original_mid_end + 1]
#
#         # 将提取的行写入新的文件
#         segment_file_path = os.path.join(segment_dir, filename)
#         with open(segment_file_path, 'w') as f:
#             for line in extracted_lines:
#                 f.write(' '.join(map(str, line)) + '\n')
#
#     # 提取按列存储的数据
#     for filename in column_based_files:
#         original_data = column_based_data_original.get(filename, [])
#         if not original_data:
#             continue
#
#         # 提取对应帧的数据
#         extracted_numbers = original_data[original_mid_start: original_mid_end + 1]
#
#         # 将提取的数字写入新的文件
#         segment_file_path = os.path.join(segment_dir, filename)
#         with open(segment_file_path, 'w') as f:
#             f.write(' '.join(map(str, extracted_numbers)) + '\n')
#
# print("所有稳定段的数据文件已提取并保存。")
#
# # 绘制最终特征值图
# # 计算原始帧数
# frames = np.arange(original_removed_frames + 1, original_removed_frames + len(final_features) + 1)
#
# plt.figure(figsize=(12, 6))
# plt.plot(frames, final_features, label='最终特征值', color='DimGray')
#
# # 绘制阈值范围区域
# plt.fill_between(frames, MIN_FEATURE_VALUE, MAX_FEATURE_VALUE, color='red', alpha=0.5, label='稳定区间 (1.9995 - 2.00)')
#
# # 标注稳定区域
# for idx, (start, end) in enumerate(merged_segments, start=1):
#     # 获取稳定段的中间30帧或全部帧
#     segment_length = end - start + 1
#     if segment_length >= 30:
#         mid_start = start + (segment_length - 30) // 2
#         mid_end = mid_start + 30 - 1
#     else:
#         mid_start = start
#         mid_end = end
#
#     # 计算对应的原始帧数
#     original_mid_start = mid_start + original_removed_frames
#     original_mid_end = mid_end + original_removed_frames
#
#     # 计算中间帧的位置用于标注
#     mid_frame = (original_mid_start + original_mid_end) // 2
#
#     # 绘制稳定段的区域
#     plt.axvspan(original_mid_start, original_mid_end, color='MediumTurquoise', alpha=0.5)
#
#     # 计算 y 坐标的垂直中间位置
#     mid_y = (np.min(final_features) + np.max(final_features)) / 2
#
#     # 在图中间位置添加文本标签，水平和垂直居中
#     plt.text(mid_frame, mid_y, f'稳定段 {idx}', color='SeaGreen', fontsize=10, ha='center', va='center')
#
# plt.xlabel('帧数')
# plt.ylabel('特征值')
# plt.title('最终特征值序列图与稳定区间')
# plt.legend()
#
# # 保存图像到 stable_images_30 文件夹内
# plt.savefig(os.path.join(output_dir, 'TeZhengTu.png'))
# print("特征值图已保存。")
#
#
#
#
#
