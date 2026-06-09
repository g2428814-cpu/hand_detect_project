import cv2
import numpy as np
import os
import mediapipe as mp
import open3d as o3d

# 初始化 MediaPipe Holistic 模型和绘图工具
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results

def draw_styled_landmarks(image, results):
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                              mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=4),
                              mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2))
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                              mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=4),
                              mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2))

def extract_keypoints(results):
    rh = np.array([[res.x, res.y, res.z] for res in
                   results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(
        21 * 3)
    lh = np.array([[res.x, res.y, res.z] for res in
                   results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21 * 3)

    # 确保所有坐标都是数字，如果有 NaN 则填充为零
    rh = np.nan_to_num(rh)
    lh = np.nan_to_num(lh)

    return rh, lh

def normalize_coordinates_advanced(keypoints):
    # 将坐标转换为 (21, 3) 的形式
    keypoints = keypoints.reshape(-1, 3)

    # 计算 x, y, z 的均值
    x0, y0, z0 = np.mean(keypoints, axis=0)

    # 用每个坐标减去均值
    centered_keypoints = keypoints - np.array([x0, y0, z0])

    # 计算每个点的距离 d
    distances = np.linalg.norm(centered_keypoints, axis=1)

    # 找到最大距离
    max_d = np.max(distances)

    # 检查最大距离是否为 0，避免除以零
    if max_d == 0:
        return np.zeros_like(centered_keypoints.flatten())

    # 用中心化后的坐标除以最大距离 d
    normalized_keypoints = centered_keypoints / max_d

    return normalized_keypoints.flatten()

def calculate_distances_matrix(keypoints):
    coords = keypoints.reshape((21, 3))
    distances = []
    for i in range(21):
        for j in range(21):
            dist = np.linalg.norm(coords[i] - coords[j])
            distances.append(dist)
    return np.array(distances)

def calculate_volume_and_surface_area(points):
    if len(points) < 4:
        return 0, 0
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(points)

    try:
        hull, _ = point_cloud.compute_convex_hull()
        volume = hull.get_volume()
        surface_area = hull.get_surface_area()
    except Exception as e:
        print(f"Error computing convex hull: {e}")
        volume, surface_area = 0, 0
    return volume, surface_area


DATA_PATH = r'D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_HHB'
actions = np.array(['WZQ_5'])

# 创建动作目录和图像目录
for action in actions:
    action_dir = os.path.join(DATA_PATH, action)
    image_dir = os.path.join(action_dir, 'image')
    try:
        os.makedirs(image_dir)
    except:
        pass

cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    for action in actions:
        collected_frames = 0
        rh_volumes = []
        rh_surface_areas = []
        lh_volumes = []
        lh_surface_areas = []

        while True:
            ret, frame = cap.read()
            image, results = mediapipe_detection(frame, holistic)
            draw_styled_landmarks(image, results)

            # 添加文本到图像中
            cv2.putText(image, f'Collecting frames for {action}', (15, 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

            # 保存图像到磁盘
            image_folder = os.path.join(DATA_PATH, action, 'image')
            frame_filename = os.path.join(image_folder, f"{collected_frames}.jpg")
            cv2.imwrite(frame_filename, image)

            if collected_frames == 0:
                cv2.putText(image, 'STARTING COLLECTION', (120, 200),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 4, cv2.LINE_AA)
                cv2.imshow('OpenCV Feed', image)
                cv2.waitKey(3000)
            else:
                cv2.imshow('OpenCV Feed', image)

            # 提取关键点
            rh_keypoints, lh_keypoints = extract_keypoints(results)

            # 保存原始的由 MediaPipe 提取的关键点坐标
            rh_3d_txt_path = os.path.join(DATA_PATH, action, 'rh_3D.txt')
            with open(rh_3d_txt_path, 'a') as f:
                f.write(' '.join(map(str, rh_keypoints)) + '\n')

            lh_3d_txt_path = os.path.join(DATA_PATH, action, 'lh_3D.txt')
            with open(lh_3d_txt_path, 'a') as f:
                f.write(' '.join(map(str, lh_keypoints)) + '\n')

            # 使用中心化和归一化方法处理坐标
            rh_normalized_keypoints = normalize_coordinates_advanced(rh_keypoints)
            lh_normalized_keypoints = normalize_coordinates_advanced(lh_keypoints)

            # 计算归一化后的相对距离矩阵
            rh_normalized_distances = calculate_distances_matrix(rh_normalized_keypoints)
            lh_normalized_distances = calculate_distances_matrix(lh_normalized_keypoints)

            # 保存归一化的关键点数据
            rh_norm_txt_path = os.path.join(DATA_PATH, action, 'rh_Normalized_3D.txt')
            with open(rh_norm_txt_path, 'a') as f:
                f.write(' '.join(map(str, rh_normalized_keypoints)) + '\n')

            lh_norm_txt_path = os.path.join(DATA_PATH, action, 'lh_Normalized_3D.txt')
            with open(lh_norm_txt_path, 'a') as f:
                f.write(' '.join(map(str, lh_normalized_keypoints)) + '\n')

            # 保存归一化的相对距离矩阵
            rh_norm_dist_txt_path = os.path.join(DATA_PATH, action, 'rh_Normalized_Relative_Distance.txt')
            with open(rh_norm_dist_txt_path, 'a') as f:
                f.write(' '.join(map(str, rh_normalized_distances)) + '\n')

            lh_norm_dist_txt_path = os.path.join(DATA_PATH, action, 'lh_Normalized_Relative_Distance.txt')
            with open(lh_norm_dist_txt_path, 'a') as f:
                f.write(' '.join(map(str, lh_normalized_distances)) + '\n')

            # 计算体积和表面积
            rh_points = rh_normalized_keypoints.reshape((21, 3))
            lh_points = lh_normalized_keypoints.reshape((21, 3))

            rh_volume, rh_surface_area = calculate_volume_and_surface_area(rh_points)
            lh_volume, lh_surface_area = calculate_volume_and_surface_area(lh_points)

            rh_volumes.append(rh_volume)
            rh_surface_areas.append(rh_surface_area)
            lh_volumes.append(lh_volume)
            lh_surface_areas.append(lh_surface_area)

            collected_frames += 1

            if cv2.waitKey(10) & 0xFF == ord(' '):
                break

        # 保存右手的体积和表面积数据
        rh_vol_txt_path = os.path.join(DATA_PATH, action, 'rh_Volume.txt')
        with open(rh_vol_txt_path, 'w') as f:
            f.write(' '.join(map(str, rh_volumes)) + '\n')

        rh_surf_area_txt_path = os.path.join(DATA_PATH, action, 'rh_Surface_Area.txt')
        with open(rh_surf_area_txt_path, 'w') as f:
            f.write(' '.join(map(str, rh_surface_areas)) + '\n')

        # 保存左手的体积和表面积数据
        lh_vol_txt_path = os.path.join(DATA_PATH, action, 'lh_Volume.txt')
        with open(lh_vol_txt_path, 'w') as f:
            f.write(' '.join(map(str, lh_volumes)) + '\n')

        lh_surf_area_txt_path = os.path.join(DATA_PATH, action, 'lh_Surface_Area.txt')
        with open(lh_surf_area_txt_path, 'w') as f:
            f.write(' '.join(map(str, lh_surface_areas)) + '\n')

cap.release()
cv2.destroyAllWindows()