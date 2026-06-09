import numpy as np
import matplotlib.pyplot as plt

# =========================
# 1. 基本参数设置
# =========================
np.random.seed(42)

num_frames = 700          # 帧数
num_joints = 21           # Mediapipe手部21个关节点
coord_dim = 3             # x, y, z三维坐标

# 手指关节点编号，可根据Mediapipe手部关键点定义调整
thumb_ids = [1, 2, 3, 4]       # 拇指
index_ids = [5, 6, 7, 8]       # 食指
pinky_ids = [17, 18, 19, 20]   # 小指

# 稳定段范围，模拟连续手势中每个手势保持稳定的时间段
stable_segments = [
    (25, 70),
    (95, 145),
    (165, 215),
    (240, 290),
    (315, 365),
    (390, 440),
    (465, 515),
    (540, 590),
    (615, 655)
]

# =========================
# 2. 构造模拟三维骨骼坐标数据
# =========================
# 基础手部骨架坐标，模拟21个点的三维坐标
base_pose = np.random.rand(num_joints, coord_dim)

# 每一帧的骨骼数据，shape = [帧数, 关节点数, 坐标维度]
skeleton_data = np.zeros((num_frames, num_joints, coord_dim))

current_pose = base_pose.copy()

for t in range(num_frames):
    # 判断当前帧是否在稳定段
    in_stable = any(start <= t <= end for start, end in stable_segments)

    if in_stable:
        # 稳定段：坐标变化很小
        noise = np.random.normal(0, 0.0005, size=(num_joints, coord_dim))
        skeleton_data[t] = current_pose + noise
    else:
        # 过渡段：手势切换，坐标变化较大
        motion = np.random.normal(0, 0.018, size=(num_joints, coord_dim))
        current_pose = current_pose + motion
        skeleton_data[t] = current_pose

# =========================
# 3. 相邻帧余弦相似度计算函数
# =========================
def cosine_similarity(a, b):
    """
    计算两个向量之间的余弦相似度
    """
    a = a.reshape(-1)
    b = b.reshape(-1)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return 0

    return np.dot(a, b) / denominator


def local_similarity_sequence(data, joint_ids):
    """
    计算指定关节点集合在相邻帧之间的相似度序列
    data: [num_frames, num_joints, 3]
    joint_ids: 需要提取的关节点编号
    """
    sim_values = []

    for t in range(1, data.shape[0]):
        prev_vec = data[t - 1, joint_ids, :].reshape(-1)
        curr_vec = data[t, joint_ids, :].reshape(-1)
        sim = cosine_similarity(prev_vec, curr_vec)
        sim_values.append(sim)

    # 为了和帧号长度一致，前面补一个值
    sim_values = [sim_values[0]] + sim_values
    return np.array(sim_values)


# 分别计算不同手指局部三维坐标的相似度
thumb_sim = local_similarity_sequence(skeleton_data, thumb_ids)
index_sim = local_similarity_sequence(skeleton_data, index_ids)
pinky_sim = local_similarity_sequence(skeleton_data, pinky_ids)

# 也可以计算整只手21个点的全局相似度，用于对照
global_sim = local_similarity_sequence(skeleton_data, list(range(num_joints)))

# =========================
# 4. 绘图
# =========================
plt.rcParams['font.sans-serif'] = ['SimHei']      # 中文显示
plt.rcParams['axes.unicode_minus'] = False        # 负号正常显示

frames = np.arange(num_frames)

fig, ax = plt.subplots(figsize=(12, 5))

# 绘制稳定段背景
for i, (start, end) in enumerate(stable_segments):
    ax.axvspan(start, end, alpha=0.22, color='cyan')
    ax.text(
        (start + end) / 2,
        0.982,
        f'Seg{i + 1}',
        ha='center',
        va='bottom',
        fontsize=8
    )

# 稳定阈值区域
threshold_low = 0.9990
threshold_high = 1.0000
ax.axhspan(threshold_low, threshold_high, alpha=0.18, color='red', label='Stability threshold region')

# 绘制多条局部三维坐标相似度曲线
ax.plot(frames, thumb_sim, linewidth=1.2, label='3D coordinate similarity of thumb joints')
ax.plot(frames, index_sim, linewidth=1.2, label='3D coordinate similarity of index finger joints')
ax.plot(frames, pinky_sim, linewidth=1.2, label='3D coordinate similarity of little finger joints')

# 可选：绘制整只手全局相似度
ax.plot(frames, global_sim, linewidth=1.0, linestyle='--', label='Global similarity of all 21 keypoints of the full hand')

ax.set_title('Schematic diagram of synergistic stability of 3D coordinates across multiple joint groups')
ax.set_xlabel('Frame number')
ax.set_ylabel('Cosine similarity value')

ax.set_ylim(0.975, 1.0005)
ax.legend(loc='lower right', fontsize=9)
ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig('multi_joint_coordinate_stability.png', dpi=300)
plt.show()