# -*- coding: utf-8 -*-

import matplotlib
matplotlib.use('Agg')  # 不弹窗，只保存图片，避免PyCharm后端报错

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. 中文字体设置
# ============================================================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================
# 2. 基本参数设置
# ============================================================
np.random.seed(42)

num_frames = 680          # 总帧数
num_joints = 21           # Mediapipe手部21个关节点
coord_dim = 3             # x、y、z三维坐标

# Mediapipe手部关节点编号
thumb_ids = [1, 2, 3, 4]        # 拇指
index_ids = [5, 6, 7, 8]        # 食指
middle_ids = [9, 10, 11, 12]    # 中指
ring_ids = [13, 14, 15, 16]     # 无名指
pinky_ids = [17, 18, 19, 20]    # 小指

# 模拟连续手势中的稳定段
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


# ============================================================
# 3. 构造模拟三维骨骼坐标数据
# ============================================================
def generate_skeleton_data():
    """
    生成模拟的三维手部骨骼数据。
    数据格式为：
    skeleton_data[帧号, 关节点编号, 坐标维度]
    即 shape = [num_frames, 21, 3]
    """

    base_pose = np.random.rand(num_joints, coord_dim)
    skeleton_data = np.zeros((num_frames, num_joints, coord_dim))

    current_pose = base_pose.copy()

    for t in range(num_frames):
        in_stable = any(start <= t <= end for start, end in stable_segments)

        if in_stable:
            # 稳定段：关节点坐标变化很小
            noise = np.random.normal(
                loc=0,
                scale=0.0005,
                size=(num_joints, coord_dim)
            )
            skeleton_data[t] = current_pose + noise
        else:
            # 过渡段：模拟手势切换，关节点坐标变化较大
            motion = np.random.normal(
                loc=0,
                scale=0.018,
                size=(num_joints, coord_dim)
            )
            current_pose = current_pose + motion
            skeleton_data[t] = current_pose

    return skeleton_data


# ============================================================
# 4. 相邻帧余弦相似度计算
# ============================================================
def cosine_similarity(a, b):
    """
    计算两个向量之间的余弦相似度。
    这里的a和b可以是多个关节点的三维坐标，
    先拉平成一维向量，再计算相似度。
    """

    a = a.reshape(-1)
    b = b.reshape(-1)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0

    return np.dot(a, b) / denominator


def local_similarity_sequence(data, joint_ids):
    """
    计算指定关节点集合在相邻帧之间的相似度序列。

    参数：
    data: shape = [num_frames, 21, 3]
    joint_ids: 需要提取的关节点编号，例如拇指[1,2,3,4]

    返回：
    sim_values: 每一帧对应的相邻帧相似度
    """

    sim_values = []

    for t in range(1, data.shape[0]):
        prev_vec = data[t - 1, joint_ids, :]
        curr_vec = data[t, joint_ids, :]

        sim = cosine_similarity(prev_vec, curr_vec)
        sim_values.append(sim)

    # 为了让长度和帧数一致，在最前面补一个值
    sim_values = [sim_values[0]] + sim_values

    return np.array(sim_values)


# ============================================================
# 5. 绘制同一张图：多组关节点协同稳定
# ============================================================
def draw_multi_joint_stability(frames, thumb_sim, index_sim, pinky_sim, global_sim):
    """
    将拇指、食指、小指和整手相似度画在同一张图中。
    """

    fig, ax = plt.subplots(figsize=(12, 5))

    # 绘制蓝色稳定段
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

    # 绘制红色稳定阈值区域
    threshold_low = 0.9990
    threshold_high = 1.0000
    ax.axhspan(
        threshold_low,
        threshold_high,
        alpha=0.18,
        color='red',
        label='Stability threshold region'
    )

    # 多组局部三维坐标相似度曲线
    ax.plot(frames, thumb_sim, linewidth=1.2, label='3D coordinate similarity of thumb joints')
    ax.plot(frames, index_sim, linewidth=1.2, label='3D coordinate similarity of index finger joints')
    ax.plot(frames, pinky_sim, linewidth=1.2, label='3D coordinate similarity of little finger joints')

    # 整手21个关节点的全局相似度
    ax.plot(
        frames,
        global_sim,
        linewidth=1.0,
        linestyle='--',
        label='Global similarity of all 21 keypoints of the full hand'
    )

    ax.set_title('Schematic diagram of synergistic stability of 3D coordinates across multiple joint groups')
    ax.set_xlabel('Frame number')
    ax.set_ylabel('Cosine similarity value')

    ax.set_ylim(0.975, 1.0005)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig('multi_joint_coordinate_stability.png', dpi=300, bbox_inches='tight')
    plt.close()

    print('已保存：multi_joint_coordinate_stability.png')


# ============================================================
# 6. 绘制分开图：拇指、食指、小指分别显示
# ============================================================
def draw_split_finger_stability(frames, thumb_sim, index_sim, pinky_sim):
    """
    将不同手指的相似度分成三个子图显示。
    """

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    plot_data = [
        ('3D coordinate similarity of thumb joints', thumb_sim),
        ('3D coordinate similarity of index finger joints', index_sim),
        ('3D coordinate similarity of little finger joints', pinky_sim)
    ]

    for ax, (title, sim_values) in zip(axes, plot_data):

        # 蓝色稳定段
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

        # 红色稳定阈值区域
        ax.axhspan(0.9990, 1.0000, alpha=0.18, color='red')

        # 当前手指的相似度曲线
        ax.plot(frames, sim_values, linewidth=1.2)

        ax.set_title(title)
        ax.set_ylabel('Similarity value')
        ax.set_ylim(0.975, 1.0005)
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel('Frame number')

    fig.suptitle('Comparison of local 3D coordinate stability among different fingers', fontsize=14)

    plt.tight_layout()
    plt.savefig('split_finger_coordinate_stability.png', dpi=300, bbox_inches='tight')
    plt.close()

    print('已保存：split_finger_coordinate_stability.png')


# ============================================================
# 7. 主程序
# ============================================================
if __name__ == '__main__':

    # 生成模拟三维骨骼坐标数据
    skeleton_data = generate_skeleton_data()

    # 计算不同关节点组合的相邻帧相似度
    thumb_sim = local_similarity_sequence(skeleton_data, thumb_ids)
    index_sim = local_similarity_sequence(skeleton_data, index_ids)
    middle_sim = local_similarity_sequence(skeleton_data, middle_ids)
    ring_sim = local_similarity_sequence(skeleton_data, ring_ids)
    pinky_sim = local_similarity_sequence(skeleton_data, pinky_ids)

    # 计算整只手21个关节点的全局相似度
    global_sim = local_similarity_sequence(skeleton_data, list(range(num_joints)))

    # 帧号
    frames = np.arange(num_frames)

    # 画第一张图：多组曲线放在同一张图里
    draw_multi_joint_stability(
        frames=frames,
        thumb_sim=thumb_sim,
        index_sim=index_sim,
        pinky_sim=pinky_sim,
        global_sim=global_sim
    )

    # 画第二张图：不同手指分开显示
    draw_split_finger_stability(
        frames=frames,
        thumb_sim=thumb_sim,
        index_sim=index_sim,
        pinky_sim=pinky_sim
    )

    print('全部图片生成完成。')