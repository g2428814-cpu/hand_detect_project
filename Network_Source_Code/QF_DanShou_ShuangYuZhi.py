import os
import numpy as np
import shutil
import matplotlib.pyplot as plt
import matplotlib

# 设置中文字体，防止中文显示乱码
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 设置字体为黑体

# 读取按行存储的数据文件
def read_line_based_data(file_path):
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            nums = line.strip().split()
            data.append(nums)
    return data

# 读取按列存储的数据文件
def read_column_based_data(file_path):
    with open(file_path, 'r') as f:
        line = f.readline()
        nums = line.strip().split()
    return nums

# 余弦相似度计算函数
def cosine_similarity(A, B):
    norm_A = np.linalg.norm(A)
    norm_B = np.linalg.norm(B)
    if norm_A == 0 or norm_B == 0:
        return 0
    dot_product = np.dot(A, B)
    return np.abs(dot_product) / (norm_A * norm_B)

# 将数据展平为1维向量
def flatten_data(data):
    return np.array(data).flatten().astype(float)

# 计算最终特征值（仅使用右手数据）
def compute_features(rh_data):
    features = []
    for i in range(1, len(rh_data)):
        rh_vector_1 = flatten_data(rh_data[i - 1])
        rh_vector_2 = flatten_data(rh_data[i])

        rh_similarity = cosine_similarity(rh_vector_1, rh_vector_2)

        features.append(rh_similarity)

    return np.array(features)

# 设定阈值范围
MIN_FEATURE_VALUE = 0.9995
MAX_FEATURE_VALUE = 1.00
MIN_FRAME_COUNT = 30  # 最少需要30帧
MAX_FRAME_GAP = 1     # 最多允许相差1帧

# 设置数据路径
data_path = r'C:\Users\lenovo\Desktop\hand_detect_project\Network_Source_Code\DATA(LianXu)\Number_Data_2025_HJH\LHY_1'
image_path = os.path.join(data_path, 'image')

# 读取原始数据
original_rh_3D = read_line_based_data(os.path.join(data_path, 'rh_3D.txt'))

# 将读取的数据转换为浮点数
original_rh_3D = [[float(num) for num in frame] for frame in original_rh_3D]

# 去除前10帧用于处理
original_removed_frames = 10
processed_rh_3D = original_rh_3D[original_removed_frames:]

# 计算特征值
final_features = compute_features(processed_rh_3D)
final_features = np.nan_to_num(final_features, nan=0)

# 获取特征值范围内的帧
valid_frames = (final_features >= MIN_FEATURE_VALUE) & (final_features <= MAX_FEATURE_VALUE)

# 寻找稳定段：连续的有效帧至少为30帧
stable_segments = []
i = 0
while i <= len(final_features) - MIN_FRAME_COUNT:
    if np.all(valid_frames[i:i + MIN_FRAME_COUNT]):
        stable_segments.append((i, i + MIN_FRAME_COUNT - 1))
        i += MIN_FRAME_COUNT
    else:
        i += 1

# 合并相隔不超过1帧的稳定段
merged_segments = []
if stable_segments:
    merged_segments.append(stable_segments[0])
    for i in range(1, len(stable_segments)):
        prev_start, prev_end = merged_segments[-1]
        curr_start, curr_end = stable_segments[i]

        if curr_start - prev_end <= MAX_FRAME_GAP:
            merged_segments[-1] = (prev_start, curr_end)
        else:
            merged_segments.append(stable_segments[i])

# 输出合并后的稳定段信息
print(f"合并后的稳定段数：{len(merged_segments)}")
for idx, (start, end) in enumerate(merged_segments):
    # 映射回原始帧数：处理后帧 + removed_frames
    original_start = start + original_removed_frames
    original_end = end + original_removed_frames
    print(f"第{idx + 1}段稳定帧：帧 {original_start} 到 {original_end}，共 {end - start + 1} 帧")

# 保存合并后的稳定帧对应的图片
output_dir = os.path.join(data_path, 'stable_images_30_FEROIRTHUEFTOKEWUHFE')
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

for idx, (start, end) in enumerate(merged_segments):
    segment_dir = os.path.join(output_dir, f'segment_{idx + 1}')
    if not os.path.exists(segment_dir):
        os.makedirs(segment_dir)

    # 获取稳定段的中间30帧
    segment_length = end - start + 1
    if segment_length >= 30:
        mid_start = start + (segment_length - 30) // 2
        mid_end = mid_start + 30 - 1
    else:
        mid_start = start
        mid_end = end

    # 保存中间30帧的图片
    for i in range(mid_start, mid_end + 1):
        # 计算原始帧数：处理后帧 + removed_frames
        original_frame_number = i + original_removed_frames
        image_file = os.path.join(image_path, f'{original_frame_number}.jpg')
        if os.path.exists(image_file):
            shutil.copy(image_file, segment_dir)
        else:
            print(f"警告：图片 {image_file} 不存在。")

print("合并后的稳定帧图片（中间30帧）已保存。")

# 读取所有相关数据文件
# 定义按行存储和按列存储的文件列表
line_based_files = [
    'lh_3D.txt',

    'lh_Normalized_3D.txt',
    'lh_Normalized_Relative_Distance.txt',
    'rh_3D.txt',

    'rh_Normalized_3D.txt',
    'rh_Normalized_Relative_Distance.txt'
]

column_based_files = [
    'lh_Surface_Area.txt',
    'lh_Volume.txt',
    'rh_Surface_Area.txt',
    'rh_Volume.txt'
]

# 预先读取所有按行存储的文件数据（原始数据，不去除前10帧）
line_based_data_original = {}
for filename in line_based_files:
    file_path = os.path.join(data_path, filename)
    if os.path.exists(file_path):
        data = read_line_based_data(file_path)
        # 转换为浮点数
        data = [[float(num) for num in frame] for frame in data]
        line_based_data_original[filename] = data
    else:
        print(f"警告：文件 {file_path} 不存在。")
        line_based_data_original[filename] = []

# 预先读取所有按列存储的文件数据（原始数据，不去除前10帧）
column_based_data_original = {}
for filename in column_based_files:
    file_path = os.path.join(data_path, filename)
    if os.path.exists(file_path):
        data = read_column_based_data(file_path)
        # 转换为浮点数
        data = [float(num) for num in data]
        column_based_data_original[filename] = data
    else:
        print(f"警告：文件 {file_path} 不存在。")
        column_based_data_original[filename] = []

# 为每个稳定段提取并保存相应的数据
for idx, (start, end) in enumerate(merged_segments):
    segment_dir = os.path.join(output_dir, f'segment_{idx + 1}')

    # 获取稳定段的中间30帧或全部帧
    segment_length = end - start + 1
    if segment_length >= 30:
        mid_start = start + (segment_length - 30) // 2
        mid_end = mid_start + 30 - 1
    else:
        mid_start = start
        mid_end = end

    # 计算对应的原始帧数
    original_mid_start = mid_start + original_removed_frames
    original_mid_end = mid_end + original_removed_frames

    # 提取按行存储的数据
    for filename in line_based_files:
        original_data = line_based_data_original.get(filename, [])
        if not original_data:
            continue

        # 提取对应帧的数据
        extracted_lines = original_data[original_mid_start: original_mid_end + 1]

        # 将提取的行写入新的文件
        segment_file_path = os.path.join(segment_dir, filename)
        with open(segment_file_path, 'w') as f:
            for line in extracted_lines:
                f.write(' '.join(map(str, line)) + '\n')

    # 提取按列存储的数据
    for filename in column_based_files:
        original_data = column_based_data_original.get(filename, [])
        if not original_data:
            continue

        # 提取对应帧的数据
        extracted_numbers = original_data[original_mid_start: original_mid_end + 1]

        # 将提取的数字写入新的文件
        segment_file_path = os.path.join(segment_dir, filename)
        with open(segment_file_path, 'w') as f:
            f.write(' '.join(map(str, extracted_numbers)) + '\n')

print("所有稳定段的数据文件已提取并保存。")

# 绘制最终特征值图
# 计算原始帧数
frames = np.arange(original_removed_frames + 1, original_removed_frames + len(final_features) + 1)

plt.figure(figsize=(12, 6))
plt.plot(frames, final_features, label='最终特征值', color='DimGray')

# 绘制阈值范围区域
plt.fill_between(frames, MIN_FEATURE_VALUE, MAX_FEATURE_VALUE, color='red', alpha=0.5, label='稳定区间 (0.9995 - 2.00)')

# 标注稳定区域
for idx, (start, end) in enumerate(merged_segments, start=1):
    # 获取稳定段的中间30帧或全部帧
    segment_length = end - start + 1
    if segment_length >= 30:
        mid_start = start + (segment_length - 30) // 2
        mid_end = mid_start + 30 - 1
    else:
        mid_start = start
        mid_end = end

    # 计算对应的原始帧数
    original_mid_start = mid_start + original_removed_frames
    original_mid_end = mid_end + original_removed_frames

    # 计算中间帧的位置用于标注
    mid_frame = (original_mid_start + original_mid_end) // 2

    # 绘制稳定段的区域
    plt.axvspan(original_mid_start, original_mid_end, color='MediumTurquoise', alpha=0.5)

    # 计算 y 坐标的垂直中间位置
    mid_y = (np.min(final_features) + np.max(final_features)) / 2

    # 在图中间位置添加文本标签，水平和垂直居中
    plt.text(mid_frame, mid_y, f'稳定段 {idx}', color='SeaGreen', fontsize=10, ha='center', va='center')

plt.xlabel('帧数')
plt.ylabel('特征值')
plt.title('最终特征值序列图与稳定区间')
plt.legend()

# 保存图像到 stable_images_30 文件夹内
plt.savefig(os.path.join(output_dir, 'TeZhengTu.png'))
print("特征值图已保存。")


# #################################################################所有受试人整体切分
#
#
# import os
# import numpy as np
# import shutil
# import matplotlib.pyplot as plt
# import matplotlib
#
# # 设置中文字体，防止中文显示乱码
# matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 设置字体为黑体
# # 解决负号显示问题
# matplotlib.rcParams['axes.unicode_minus'] = False
#
#
# # ================= 辅助函数区 =================
# def read_line_based_data(file_path):
#     data = []
#     with open(file_path, 'r') as f:
#         for line in f:
#             nums = line.strip().split()
#             data.append(nums)
#     return data
#
#
# def read_column_based_data(file_path):
#     with open(file_path, 'r') as f:
#         line = f.readline()
#         nums = line.strip().split()
#     return nums
#
#
# def cosine_similarity(A, B):
#     norm_A = np.linalg.norm(A)
#     norm_B = np.linalg.norm(B)
#     if norm_A == 0 or norm_B == 0:
#         return 0
#     dot_product = np.dot(A, B)
#     return np.abs(dot_product) / (norm_A * norm_B)
#
#
# def flatten_data(data):
#     return np.array(data).flatten().astype(float)
#
#
# def compute_features(rh_data):
#     features = []
#     for i in range(1, len(rh_data)):
#         rh_vector_1 = flatten_data(rh_data[i - 1])
#         rh_vector_2 = flatten_data(rh_data[i])
#         rh_similarity = cosine_similarity(rh_vector_1, rh_vector_2)
#         features.append(rh_similarity)
#     return np.array(features)
#
#
# # ================= 核心处理逻辑 =================
# def process_single_sequence(data_path):
#     """
#     处理单个数据序列的完整流程
#     返回：
#         成功处理时返回切分的稳定段数量 (int)
#         失败跳过时返回 -1
#     """
#     # 设定阈值范围
#     MIN_FEATURE_VALUE = 0.9999999999999999
#     MAX_FEATURE_VALUE = 1.00
#     MIN_FRAME_COUNT = 30  # 最少需要30帧
#     MAX_FRAME_GAP = 1  # 最多允许相差1帧
#
#     image_path = os.path.join(data_path, 'image')
#
#     rh_3d_file = os.path.join(data_path, 'rh_3D.txt')
#     if not os.path.exists(rh_3d_file):
#         print(f"[错误] 找不到核心文件: {rh_3d_file}，跳过此序列。")
#         return -1
#
#     # 读取原始数据
#     original_rh_3D = read_line_based_data(rh_3d_file)
#     original_rh_3D = [[float(num) for num in frame] for frame in original_rh_3D]
#
#     # 去除前10帧用于处理
#     original_removed_frames = 10
#     if len(original_rh_3D) <= original_removed_frames:
#         print(f"[错误] 数据帧数太少（<=10），无法处理跳过此序列。")
#         return -1
#
#     processed_rh_3D = original_rh_3D[original_removed_frames:]
#
#     # 计算特征值
#     final_features = compute_features(processed_rh_3D)
#     final_features = np.nan_to_num(final_features, nan=0)
#
#     # 获取特征值范围内的帧
#     valid_frames = (final_features >= MIN_FEATURE_VALUE) & (final_features <= MAX_FEATURE_VALUE)
#
#     # 寻找稳定段：连续的有效帧至少为30帧
#     stable_segments = []
#     i = 0
#     while i <= len(final_features) - MIN_FRAME_COUNT:
#         if np.all(valid_frames[i:i + MIN_FRAME_COUNT]):
#             stable_segments.append((i, i + MIN_FRAME_COUNT - 1))
#             i += MIN_FRAME_COUNT
#         else:
#             i += 1
#
#     # 合并相隔不超过1帧的稳定段
#     merged_segments = []
#     if stable_segments:
#         merged_segments.append(stable_segments[0])
#         for i in range(1, len(stable_segments)):
#             prev_start, prev_end = merged_segments[-1]
#             curr_start, curr_end = stable_segments[i]
#
#             if curr_start - prev_end <= MAX_FRAME_GAP:
#                 merged_segments[-1] = (prev_start, curr_end)
#             else:
#                 merged_segments.append(stable_segments[i])
#
#     # 输出合并后的稳定段信息
#     segment_count = len(merged_segments)
#     print(f"-> 合并后的稳定段数：{segment_count}")
#     for idx, (start, end) in enumerate(merged_segments):
#         original_start = start + original_removed_frames
#         original_end = end + original_removed_frames
#         print(f"   第{idx + 1}段稳定帧：帧 {original_start} 到 {original_end}，共 {end - start + 1} 帧")
#
#     # 保存合并后的稳定帧对应的图片
#     output_dir = os.path.join(data_path, 'stable_images_30_9999999999999999999，')
#     if not os.path.exists(output_dir):
#         os.makedirs(output_dir)
#
#     for idx, (start, end) in enumerate(merged_segments):
#         segment_dir = os.path.join(output_dir, f'segment_{idx + 1}')
#         if not os.path.exists(segment_dir):
#             os.makedirs(segment_dir)
#
#         # 获取稳定段的中间30帧
#         segment_length = end - start + 1
#         if segment_length >= 30:
#             mid_start = start + (segment_length - 30) // 2
#             mid_end = mid_start + 30 - 1
#         else:
#             mid_start = start
#             mid_end = end
#
#         # 保存中间30帧的图片
#         for i in range(mid_start, mid_end + 1):
#             original_frame_number = i + original_removed_frames
#             image_file = os.path.join(image_path, f'{original_frame_number}.jpg')
#             if os.path.exists(image_file):
#                 shutil.copy(image_file, segment_dir)
#             else:
#                 pass # 找不到图片就默默跳过，不打印警告了
#
#     print("-> 合并后的稳定帧图片（中间30帧）已保存。")
#
#     # 定义按行存储和按列存储的文件列表
#     line_based_files = [
#         'lh_3D.txt', 'lh_Normalized_3D.txt', 'lh_Normalized_Relative_Distance.txt',
#         'rh_3D.txt', 'rh_Normalized_3D.txt', 'rh_Normalized_Relative_Distance.txt'
#     ]
#     column_based_files = [
#         'lh_Surface_Area.txt', 'lh_Volume.txt', 'rh_Surface_Area.txt', 'rh_Volume.txt'
#     ]
#
#     # 预先读取所有按行存储的文件数据
#     line_based_data_original = {}
#     for filename in line_based_files:
#         file_path = os.path.join(data_path, filename)
#         if os.path.exists(file_path):
#             data = read_line_based_data(file_path)
#             data = [[float(num) for num in frame] for frame in data]
#             line_based_data_original[filename] = data
#
#     # 预先读取所有按列存储的文件数据
#     column_based_data_original = {}
#     for filename in column_based_files:
#         file_path = os.path.join(data_path, filename)
#         if os.path.exists(file_path):
#             data = read_column_based_data(file_path)
#             data = [float(num) for num in data]
#             column_based_data_original[filename] = data
#
#     # 为每个稳定段提取并保存相应的数据
#     for idx, (start, end) in enumerate(merged_segments):
#         segment_dir = os.path.join(output_dir, f'segment_{idx + 1}')
#
#         segment_length = end - start + 1
#         if segment_length >= 30:
#             mid_start = start + (segment_length - 30) // 2
#             mid_end = mid_start + 30 - 1
#         else:
#             mid_start = start
#             mid_end = end
#
#         original_mid_start = mid_start + original_removed_frames
#         original_mid_end = mid_end + original_removed_frames
#
#         # 提取按行存储的数据
#         for filename in line_based_files:
#             original_data = line_based_data_original.get(filename, [])
#             if not original_data: continue
#             extracted_lines = original_data[original_mid_start: original_mid_end + 1]
#             segment_file_path = os.path.join(segment_dir, filename)
#             with open(segment_file_path, 'w') as f:
#                 for line in extracted_lines:
#                     f.write(' '.join(map(str, line)) + '\n')
#
#         # 提取按列存储的数据
#         for filename in column_based_files:
#             original_data = column_based_data_original.get(filename, [])
#             if not original_data: continue
#             extracted_numbers = original_data[original_mid_start: original_mid_end + 1]
#             segment_file_path = os.path.join(segment_dir, filename)
#             with open(segment_file_path, 'w') as f:
#                 f.write(' '.join(map(str, extracted_numbers)) + '\n')
#
#     print("-> 所有稳定段的数据文件已提取并保存。")
#
#     # 绘制最终特征值图
#     frames = np.arange(original_removed_frames + 1, original_removed_frames + len(final_features) + 1)
#
#     # 创建新图表
#     plt.figure(figsize=(12, 6))
#     plt.plot(frames, final_features, label='最终特征值', color='DimGray')
#     plt.fill_between(frames, MIN_FEATURE_VALUE, MAX_FEATURE_VALUE, color='red', alpha=0.5,
#                      label='稳定区间 (0.9995 - 1.00)')
#
#     for idx, (start, end) in enumerate(merged_segments, start=1):
#         segment_length = end - start + 1
#         if segment_length >= 30:
#             mid_start = start + (segment_length - 30) // 2
#             mid_end = mid_start + 30 - 1
#         else:
#             mid_start = start
#             mid_end = end
#
#         original_mid_start = mid_start + original_removed_frames
#         original_mid_end = mid_end + original_removed_frames
#         mid_frame = (original_mid_start + original_mid_end) // 2
#
#         plt.axvspan(original_mid_start, original_mid_end, color='MediumTurquoise', alpha=0.5)
#         mid_y = (np.min(final_features) + np.max(final_features)) / 2
#         plt.text(mid_frame, mid_y, f'稳定段 {idx}', color='SeaGreen', fontsize=10, ha='center', va='center')
#
#     # 获取当前文件夹名字作为图表标题的一部分，方便区分
#     folder_name = os.path.basename(data_path)
#     # 获取上一级（大文件夹）名字，让标题更清晰
#     parent_folder_name = os.path.basename(os.path.dirname(data_path))
#
#     plt.xlabel('帧数')
#     plt.ylabel('特征值')
#     plt.title(f'[{parent_folder_name} - {folder_name}] 最终特征值序列图与稳定区间')
#     plt.legend()
#
#     plt.savefig(os.path.join(output_dir, 'TeZhengTu.png'))
#     print(f"-> {parent_folder_name}\\{folder_name} 特征值图已保存。")
#
#     # 【重点】一定要关闭当前画板
#     plt.close()
#
#     return segment_count  # 返回切分的段数
#
#
# # ================= 批量执行配置与统计区 =================
# if __name__ == "__main__":
#     # 1. 【在这里添加你所有大文件夹的路径】
#     # 将原来的一个路径变成了一个列表，你想跑几个大文件夹，就在这里加几行
#     base_data_dirs = [
#         r'D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_CQY',
#         r'D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_HHB',
#         r'D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_HJH',
#         r'D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_HY',
#         r'D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_HYA',
#         r'D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_LPY',
#         r'D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_TZY',
#         r'D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_WJH',
#         r'D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_YYD',
#         r'D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_ZH',
#
#     ]
#
#     # 2. 所有大文件夹下共有的子序列列表（保持不变）
#     target_sequences = [
#         'HHB_1', 'HHB_2', 'HHB_3', 'HHB_4', 'HHB_5',
#         'LHY_1', 'LHY_2', 'LHY_3', 'LHY_4', 'LHY_5',
#         'LK_1', 'LK_2', 'LK_3', 'LK_4', 'LK_5',
#         'QXH_1', 'QXH_2', 'QXH_3', 'QXH_4', 'QXH_5',
#         'QXT_1', 'QXT_2', 'QXT_3', 'QXT_4', 'QXT_5',
#         'SYZ_1', 'SYZ_2', 'SYZ_3', 'SYZ_4', 'SYZ_5',
#         'WZQ_1', 'WZQ_2', 'WZQ_3', 'WZQ_4', 'WZQ_5'
#     ]
#
#     total_base_dirs = len(base_data_dirs)
#     total_expected_seqs = total_base_dirs * len(target_sequences)
#     print(f"准备处理 {total_base_dirs} 个大文件夹，共计 {total_expected_seqs} 个序列...\n")
#
#     # 统计用的变量
#     total_processed_count = 0
#     abnormal_sequences = {}  # 记录段数不为11的序列 {序列路径名: 段数}
#
#     # 3. 双重循环：先遍历大文件夹，再遍历小序列
#     for base_dir in base_data_dirs:
#         base_dir_name = os.path.basename(base_dir)  # 提取大文件夹的名字用于打印
#         print(f"\n" + "▼" * 60)
#         print(f"▼▼▼ 开始处理大文件夹: {base_dir_name} ▼▼▼")
#         print("▼" * 60 + "\n")
#
#         for seq_name in target_sequences:
#             current_data_path = os.path.join(base_dir, seq_name)
#
#             print(f"========== 开始处理: [{base_dir_name}] -> {seq_name} ==========")
#             if os.path.exists(current_data_path):
#                 # 获取函数返回的段数
#                 segment_count = process_single_sequence(current_data_path)
#
#                 if segment_count != -1:
#                     total_processed_count += 1
#                     # 检查段数是否为11
#                     if segment_count != 11:
#                         # 记录时，把大文件夹名字也加上，防止不同大文件夹下同名序列搞混
#                         unique_seq_name = f"{base_dir_name}\\{seq_name}"
#                         abnormal_sequences[unique_seq_name] = segment_count
#             else:
#                 print(f"[跳过] 路径不存在: {current_data_path}")
#
#             print("=" * 60 + "\n")
#
#     # ================= 打印最终统计报告 =================
#     print("\n" + "#" * 60)
#     print("                 最终跨文件夹处理统计报告                 ")
#     print("#" * 60)
#     print(f"配置的大文件夹数：{total_base_dirs} 个")
#     print(f"总计成功处理序列数：{total_processed_count} 个")
#     print(f"切分结果【不是 11 段】的序列数：{len(abnormal_sequences)} 个")
#
#     if len(abnormal_sequences) > 0:
#         print("\n--- 异常序列明细 ---")
#         for seq_path, count in abnormal_sequences.items():
#             print(f"  > 序列位置: {seq_path}  =>  切分出 {count} 段")
#     else:
#         print("\n完美！所有处理的序列均切分为了 11 段。")
#     print("#" * 60)