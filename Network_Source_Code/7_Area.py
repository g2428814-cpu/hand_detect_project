# import numpy as np

# # 输入和输出文件的路径
# coordinates_path = r"D:\pythonProject\DHG14&28\gesture_1\finger_1\subject_1\essai_1\features\normalized_coordinates.txt"
# volume_path = r"D:\pythonProject\DHG14&28\gesture_1\finger_1\subject_1\essai_1\features\Volume.txt"
# output_path = r"D:\pythonProject\DHG14&28\gesture_1\finger_1\subject_1\essai_1\features\7_Area.txt"
#

#
# #输入和输出文件的路径
# coordinates_path = r"D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_HHB\HHB_1\stable_images_30\segment_11\lh_Normalized_3D.txt"
# volume_path = r"D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_HHB\HHB_1\stable_images_30\segment_11\lh_Volume.txt"
# output_path = r"D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_HHB\HHB_1\stable_images_30\segment_11\lh_7_Area_New.txt"

#
# coordinates_path = r"D:\MEDIAPIPE(USA)\DATA(DanDu)\MP_Data_2025_WJH\nine\6\lh_Normalized_3D.txt"
# volume_path = r"D:\MEDIAPIPE(USA)\DATA(DanDu)\MP_Data_2025_WJH\nine\6\lh_Volume.txt"
# output_path = r"D:\MEDIAPIPE(USA)\DATA(DanDu)\MP_Data_2025_WJH\nine\6\lh_7_Area.txt"
#
# # 读取3D坐标数据
# coordinates = np.loadtxt(coordinates_path)
#
# # 读取体积数据
# volumes = np.loadtxt(volume_path)
#
# # #定义三角形的关键点索引
# triangle_indices = [
#     (4, 17, 0),  # 突出手势five、zero
#     (8, 4, 0),  # 突出手势one
#     (12, 4, 0),  # 突出手势two
#     (16, 4, 0),  # 突出手势three
#     (20, 4, 0),  # 突出手势four
#     (4, 12, 20),  # 关键点five、zero
#     (8, 16, 0)  # 突出手势three
# ]
#
# #
# # triangle_indices = [
# #     (0, 1, 2),  # 关键点1, 2, 3
# #     (3, 4, 5),  # 关键点4, 5, 6
# #     (6, 7, 8),  # 关键点7, 8, 9
# #     (9, 10, 11),  # 关键点10, 11, 12
# #     (12, 13, 14),  # 关键点13, 14, 15
# #     (15, 16, 17),  # 关键点16, 17, 18
# #     (18, 19, 20)  # 关键点19, 20, 21
# # ]
#
#
# def calculate_triangle_area(p1, p2, p3):
#     """计算三角形的面积给定三个顶点。"""
#     # 使用海伦公式计算三角形面积
#     side_a = np.linalg.norm(p1 - p2)
#     side_b = np.linalg.norm(p2 - p3)
#     side_c = np.linalg.norm(p3 - p1)
#     s = (side_a + side_b + side_c) / 2
#     area = np.sqrt(s * (s - side_a) * (s - side_b) * (s - side_c))
#     return area
#
#
# # 存储所有帧的归一化面积
# normalized_areas = []
#
# # 对每一帧进行计算
# for i in range(coordinates.shape[0]):
#     frame_coordinates = coordinates[i]
#     volume = volumes[i]
#
#     # 计算每个三角形的面积
#     areas = []
#     for tri in triangle_indices:
#         p1 = frame_coordinates[tri[0] * 3:tri[0] * 3 + 3]
#         p2 = frame_coordinates[tri[1] * 3:tri[1] * 3 + 3]
#         p3 = frame_coordinates[tri[2] * 3:tri[2] * 3 + 3]
#         area = calculate_triangle_area(p1, p2, p3)
#         areas.append(area)
#
#     # 计算归一化面积
#     volume_cubed_root = np.cbrt(volume)
#
#     # 检查volume_cubed_root是否为零或负数
#     if volume_cubed_root > 0:
#         normalized_areas_frame = [(area / volume_cubed_root) ** 2 for area in areas]
#     else:
#         # 如果volume_cubed_root为零或负数，则使用特殊处理，例如：设为0或跳过
#         normalized_areas_frame = [0 for _ in areas]  # 或者 continue
#
#     normalized_areas.append(normalized_areas_frame)
#
# # 将归一化面积保存到文件
# np.savetxt(output_path, normalized_areas, fmt='%.6f')







import os
import numpy as np


def calculate_triangle_area(p1, p2, p3):
    """计算三角形的面积给定三个顶点。"""
    side_a = np.linalg.norm(p1 - p2)
    side_b = np.linalg.norm(p2 - p3)
    side_c = np.linalg.norm(p3 - p1)
    s = (side_a + side_b + side_c) / 2
    area = np.sqrt(s * (s - side_a) * (s - side_b) * (s - side_c))
    return area


def process_hand_data(hand_type, segment_folder):
    """处理指定文件夹下的手数据（左手或右手）。"""
    coordinates_path = os.path.join(segment_folder, f"{hand_type}_Normalized_3D.txt")
    volume_path = os.path.join(segment_folder, f"{hand_type}_Volume.txt")
    output_path = os.path.join(segment_folder, f"{hand_type}_7_Area_New.txt")

    # 读取3D坐标数据和体积数据
    coordinates = np.loadtxt(coordinates_path)
    volumes = np.loadtxt(volume_path)
    #
    # # 三角形的关键点索引
    triangle_indices = [
        (4, 17, 0),
        (8, 4, 0),
        (12, 4, 0),
        (16, 4, 0),
        (20, 4, 0),
        (4, 12, 20),
        (8, 16, 0)
    ]



    #
    # triangle_indices = [
    #     (0, 1, 2),
    #     (3, 4, 5),
    #     (6, 7, 8),
    #     (9, 10, 11),
    #     (12, 13, 14),
    #     (15, 16, 17),
    #     (18, 19, 20)
    # ]



    # 存储所有帧的归一化面积
    normalized_areas = []

    # 对每一帧进行计算
    for i in range(coordinates.shape[0]):
        frame_coordinates = coordinates[i]
        volume = volumes[i]

        # 计算每个三角形的面积
        areas = []
        for tri in triangle_indices:
            p1 = frame_coordinates[tri[0] * 3:tri[0] * 3 + 3]
            p2 = frame_coordinates[tri[1] * 3:tri[1] * 3 + 3]
            p3 = frame_coordinates[tri[2] * 3:tri[2] * 3 + 3]
            area = calculate_triangle_area(p1, p2, p3)
            areas.append(area)

        # 计算归一化面积
        volume_cubed_root = np.cbrt(volume)

        # 检查volume_cubed_root是否为零或负数
        if volume_cubed_root > 0:
            normalized_areas_frame = [(area / volume_cubed_root) ** 2 for area in areas]
        else:
            # 如果volume_cubed_root为零或负数，则使用特殊处理，例如：设为0或跳过
            normalized_areas_frame = [0 for _ in areas]

        normalized_areas.append(normalized_areas_frame)

    # 将归一化面积保存到文件
    np.savetxt(output_path, normalized_areas, fmt='%.6f')
    print(f"计算完成：{output_path}")


# 遍历目录，自动处理每个文件夹中的数据
base_dir = r"C:\Users\lenovo\Desktop\hand_detect_project\Network_Source_Code\DATA(LianXu)\Number_Data_2025_HHB\WZQ_5\stable_images_30"

for segment_folder in os.listdir(base_dir):
    segment_folder_path = os.path.join(base_dir, segment_folder)

    # 检查是否是目录
    if os.path.isdir(segment_folder_path):
        print(f"正在处理文件夹：{segment_folder_path}")

        # 处理左手（lh）和右手（rh）的数据
        process_hand_data("lh", segment_folder_path)
        process_hand_data("rh", segment_folder_path)
