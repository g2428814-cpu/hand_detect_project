import os
os.environ["PYCHARM_MATPLOTLIB_BACKEND"] = "none"
import cv2
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
import matplotlib.cm as cm

# ---------------------- 1. 初始化 MediaPipe（只做一次）----------------------
from mediapipe.python.solutions import hands as mp_hands
hands = mp_hands.Hands(
    static_image_mode=False,   # 视频流模式（更快）
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils

# ---------------------- 2. 初始化 3D 窗口（只做一次！）----------------------
plt.ion()  # 开启交互模式，实时更新
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection='3d')
ax.set_axis_off()  # 关闭坐标轴

# 预先创建空对象（后续只更新数据，不新建）
scatter = ax.scatter([], [], [], c=[], cmap=cm.plasma, s=120)
hull_lines = []
hull_surf = None

# ---------------------- 3. 启动摄像头 ----------------------
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        continue

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for landmarks in results.multi_hand_landmarks:
            # 提取21个关键点 (x,y,z)
            hand_points = np.array([[lm.x, lm.y, lm.z] for lm in landmarks.landmark])

            # -------- 更新3D点云（颜色随z值）--------
            z_values = hand_points[:, 2]
            scatter._offsets3d = (hand_points[:,0], hand_points[:,1], hand_points[:,2])
            scatter.set_array(z_values)  # 更新颜色

            # -------- 清除旧凸包 --------
            for line in hull_lines:
                line.remove()
            hull_lines.clear()
            if hull_surf is not None:
                hull_surf.remove()

            # -------- 计算并绘制新凸包 --------
            if hand_points.shape[0] >= 4:
                hull = ConvexHull(hand_points)
                # 淡绿色线框
                for simplex in hull.simplices:
                    line = ax.plot(
                        hand_points[simplex,0],
                        hand_points[simplex,1],
                        hand_points[simplex,2],
                        color=(0.5,1,0.5), linewidth=1, alpha=0.7
                    )[0]
                    hull_lines.append(line)
                # 蓝色透明面
                hull_surf = ax.plot_trisurf(
                    hand_points[:,0], hand_points[:,1], hand_points[:,2],
                    triangles=hull.simplices, color='b', alpha=0.2
                )

            # -------- 刷新3D窗口（不新建）--------
            plt.draw()
            plt.pause(0.01)  # 短暂暂停，让界面响应

    # 显示摄像头画面（可选，可注释掉）
    cv2.imshow("Camera", frame)

    # 按 q 退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
cap.release()
cv2.destroyAllWindows()
plt.ioff()
plt.close()