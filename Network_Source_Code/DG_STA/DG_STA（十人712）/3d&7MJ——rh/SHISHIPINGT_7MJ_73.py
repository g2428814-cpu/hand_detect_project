# 10人交叉验证主程序 - SHISHIPINGT_7MJ_73.py (3D + 7面积特征版本)
import torch
import numpy as np
import os
import pandas as pd
import logging
from collections import defaultdict
import warnings
import sys
import itertools
import random
from torch.utils.data import DataLoader
import torch.optim as optim
import time

# 确保可以从本项目的 model 目录中导入模块
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(CURRENT_DIR, "model")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

# 导入您的模型相关模块
from model.network import DG_STA
from model.st_att_layer import *
from model.Mydataset import Hand_Dataset

warnings.filterwarnings("ignore")


# 设置随机种子
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ==================== 配置参数 ====================
# 训练参数（可调节）
RIGHT_HAND_CONFIG = {
    'epochs': 15,
    'batch_size': 32,
    'dp_rate': 0.3,
    'lr': 3e-3
}

LEFT_HAND_CONFIG = {
    'epochs': 8,
    'batch_size': 16,
    'dp_rate': 0.2,
    'lr': 3e-3
}

TIME_LEN = 30  # 采样帧数

# ==================== 数据路径 ====================
# 定义10个人的训练数据路径
TRAIN_DATA_PATHS = [
    r"D:\MEDIAPIPE(USA)\DATA(DanDu)\MP_Data_2025_CQY",
    r"D:\MEDIAPIPE(USA)\DATA(DanDu)\MP_Data_2025_HHB",
    r"D:\MEDIAPIPE(USA)\DATA(DanDu)\MP_Data_2025_HJH",
    r"D:\MEDIAPIPE(USA)\DATA(DanDu)\MP_Data_2025_HY",
    r"D:\MEDIAPIPE(USA)\DATA(DanDu)\MP_Data_2025_HYA",
    r"D:\MEDIAPIPE(USA)\DATA(DanDu)\MP_Data_2025_LPY",
    r"D:\MEDIAPIPE(USA)\DATA(DanDu)\MP_Data_2025_TZY",
    r"D:\MEDIAPIPE(USA)\DATA(DanDu)\MP_Data_2025_WJH",
    r"D:\MEDIAPIPE(USA)\DATA(DanDu)\MP_Data_2025_YYD",
    r"D:\MEDIAPIPE(USA)\DATA(DanDu)\MP_Data_2025_ZH"
]

# 定义10个人的测试数据路径
TEST_DATA_PATHS = [
    r"D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_CQY",
    r"D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_HHB",
    r"D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_HJH",
    r"D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_HY",
    r"D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_HYA",
    r"D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_LPY",
    r"D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_TZY",
    r"D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_WJH",
    r"D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_YYD",
    r"D:\MEDIAPIPE(USA)\DATA(LianXu)\Number_Data_2025_ZH"
]

# 人员名称映射
PERSON_NAMES = ["CQY", "HHB", "HJH", "HY", "HYA", "LPY", "TZY", "WJH", "YYD", "ZH"]

# 右手标签映射 (zero~five)
RIGHT_HAND_LABELS = {
    0: "zero",
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five"
}

# 左手标签映射 (six~nine)
LEFT_HAND_LABELS = {
    0: "six",
    1: "seven",
    2: "eight",
    3: "nine"
}

# 各测试者的正确结果映射（7个测试者，每个测试者做5次，使用相同的序列）
CORRECT_RESULTS = {
    "LHY": ["one", "eight", "three", "seven", "seven", "five", "two", "six", "eight", "zero", "three"],
    "HHB": ["one", "eight", "six", "eight", "five", "nine", "nine", "zero", "one", "zero", "two"],
    "WZQ": ["one", "eight", "eight", "six", "six", "zero", "six", "one", "zero", "zero", "one"],
    "LK": ["one", "seven", "three", "three", "eight", "nine", "six", "six", "seven", "zero", "one"],
    "SYZ": ["one", "seven", "seven", "six", "zero", "two", "three", "one", "five", "six", "two"],
    "QXT": ["one", "eight", "zero", "zero", "seven", "seven", "three", "six", "six", "four", "four"],
    "QXH": ["one", "eight", "two", "six", "six", "two", "five", "three", "two", "seven", "one"]
}


def load_sample_for_training(sample_path, hand_type="rh"):
    """
    为训练加载单个样本数据（使用3D坐标 + 7面积特征）
    sample_path: 包含数据文件的文件夹路径
    hand_type: "rh" 表示右手，"lh" 表示左手
    返回: features array with shape (num_frames, 21, 10)
    """
    # 根据手的类型选择文件
    if hand_type == "rh":
        coord_file = os.path.join(sample_path, "rh_Normalized_3D.txt")
        area_file = os.path.join(sample_path, "rh_7_Area.txt")
    else:  # lh
        coord_file = os.path.join(sample_path, "lh_Normalized_3D.txt")
        area_file = os.path.join(sample_path, "lh_7_Area.txt")

    # 检查文件是否存在
    if not (os.path.exists(coord_file) and os.path.exists(area_file)):
        return None

    try:
        # 读取数据
        coords = np.loadtxt(coord_file)  # 应该是 (30, 63)
        areas = np.loadtxt(area_file)  # 应该是 (30, 7)

        # 检查数据维度
        if coords.shape[0] != 30 or coords.shape[1] != 63:
            return None
        if areas.shape[0] != 30 or areas.shape[1] != 7:
            return None

        num_frames = coords.shape[0]

        # 重塑坐标数据: (30, 63) -> (30, 21, 3)
        coords = coords.reshape(num_frames, 21, 3)

        # 重塑面积数据: (30, 7) -> (30, 1, 7)，然后复制21次
        areas = areas.reshape(num_frames, 1, 7)
        areas = np.repeat(areas, 21, axis=1)  # (30, 21, 7)

        # 拼接坐标和面积: (30, 21, 3) + (30, 21, 7) = (30, 21, 10)
        features = np.concatenate([coords, areas], axis=2)

        return features

    except Exception as e:
        return None


def load_sample_for_testing(sample_path, hand_type="rh"):
    """
    为测试加载单个样本数据（使用3D坐标 + 7面积特征）
    sample_path: 包含数据文件的文件夹路径
    hand_type: "rh" 表示右手，"lh" 表示左手
    返回: features array with shape (num_frames, 21, 10)
    """
    # 根据手的类型选择文件
    if hand_type == "rh":
        coord_file = os.path.join(sample_path, "rh_Normalized_3D.txt")
        area_file = os.path.join(sample_path, "rh_7_Area.txt")
    else:  # lh
        coord_file = os.path.join(sample_path, "lh_Normalized_3D.txt")
        area_file = os.path.join(sample_path, "lh_7_Area.txt")

    # 检查文件是否存在
    if not (os.path.exists(coord_file) and os.path.exists(area_file)):
        return None

    try:
        # 读取数据
        coords = np.loadtxt(coord_file)  # 应该是 (30, 63)
        areas = np.loadtxt(area_file)  # 应该是 (30, 7)

        # 检查数据维度
        if coords.shape[0] != 30 or coords.shape[1] != 63:
            return None
        if areas.shape[0] != 30 or areas.shape[1] != 7:
            return None

        # 检查数据是否全为零（对于左手数据）
        if hand_type == "lh" and np.all(coords == 0):
            return None

        num_frames = coords.shape[0]

        # 重塑坐标数据: (30, 63) -> (30, 21, 3)
        coords = coords.reshape(num_frames, 21, 3)

        # 重塑面积数据: (30, 7) -> (30, 1, 7)，然后复制21次
        areas = areas.reshape(num_frames, 1, 7)
        areas = np.repeat(areas, 21, axis=1)  # (30, 21, 7)

        # 拼接坐标和面积: (30, 21, 3) + (30, 21, 7) = (30, 21, 10)
        features = np.concatenate([coords, areas], axis=2)

        return features

    except Exception as e:
        return None


def get_training_data_for_subjects(subject_indices, hand_type="rh"):
    """
    获取指定受试者的训练数据
    subject_indices: 受试者索引列表
    hand_type: "rh" 表示右手，"lh" 表示左手
    返回: 训练数据列表
    """
    data = []

    if hand_type == "rh":
        action_mapping = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    else:  # lh
        action_mapping = {"six": 0, "seven": 1, "eight": 2, "nine": 3}

    for idx in subject_indices:
        subject_path = TRAIN_DATA_PATHS[idx]
        subject_name = PERSON_NAMES[idx]

        if not os.path.exists(subject_path):
            print(f"警告：受试者目录不存在: {subject_path}")
            continue

        print(f"  处理训练受试者: {subject_name}")

        for action in os.listdir(subject_path):
            action_path = os.path.join(subject_path, action)
            if not os.path.isdir(action_path):
                continue
            if action not in action_mapping:
                continue
            label = action_mapping[action]

            # 遍历该动作下的重复文件夹（0~9）
            for rep in os.listdir(action_path):
                rep_path = os.path.join(action_path, rep)
                if not os.path.isdir(rep_path):
                    continue
                try:
                    features = load_sample_for_training(rep_path, hand_type)
                    if features is not None:
                        data.append((features, label, subject_name))
                except Exception as e:
                    continue

    return data


def get_test_data_for_subjects(subject_indices):
    """
    获取指定受试者的测试数据
    subject_indices: 受试者索引列表
    返回: 测试数据字典 {subject_name: [(segment_path, true_label, testee_name, sequence_name), ...]}
    """
    test_data = {}

    for idx in subject_indices:
        subject_path = TEST_DATA_PATHS[idx]
        subject_name = PERSON_NAMES[idx]

        if not os.path.exists(subject_path):
            print(f"警告：测试受试者目录不存在: {subject_path}")
            continue

        print(f"  处理测试受试者: {subject_name}")

        testee_data = []

        # 遍历所有测试序列文件夹 (HHB_1~5, LHY_1~5, LK_1~5, QXH_1~5, QXT_1~5, SYZ_1~5, WZQ_1~5)
        sequence_dirs = sorted([d for d in os.listdir(subject_path) if os.path.isdir(os.path.join(subject_path, d))])

        for sequence_dir in sequence_dirs:
            # 从文件夹名称提取测试者名称（例如 "HHB_1" -> "HHB"）
            testee_name = sequence_dir.split('_')[0]

            # 获取该测试者的正确结果序列
            if testee_name not in CORRECT_RESULTS:
                print(f"  警告：没有找到 {testee_name} 的正确结果序列")
                continue

            correct_sequence = CORRECT_RESULTS[testee_name]

            # 构建稳定图像路径
            stable_images_path = os.path.join(subject_path, sequence_dir, "stable_images_30")
            if not os.path.exists(stable_images_path):
                print(f"  警告：路径不存在 {stable_images_path}")
                continue

            # 迭代每个段落 (segment_1~segment_11)
            for i in range(1, 12):
                segment_name = f"segment_{i}"
                segment_path = os.path.join(stable_images_path, segment_name)

                if os.path.exists(segment_path) and (i - 1) < len(correct_sequence):
                    true_label = correct_sequence[i - 1]
                    testee_data.append((segment_path, true_label, testee_name, sequence_dir))

        if testee_data:  # 只有当有测试数据时才添加
            test_data[subject_name] = testee_data

    return test_data


def prepare_dgsta_input(features, time_len=30):
    """
    为DG-STA模型准备输入数据
    features: (num_frames, 21, 10)
    time_len: 目标时间长度
    返回: (1, time_len, 21, 10) 的tensor
    """
    num_frames = features.shape[0]

    if num_frames >= time_len:
        # 均匀采样time_len帧
        indices = np.linspace(0, num_frames - 1, time_len, dtype=int)
        selected = features[indices, :, :]
    else:
        # 如果帧数不足，补充最后一帧
        pad = np.repeat(features[-1:, :, :], time_len - num_frames, axis=0)
        selected = np.concatenate([features, pad], axis=0)

    # 转换为tensor并添加batch维度
    input_tensor = torch.tensor(selected, dtype=torch.float32).unsqueeze(0)  # (1, time_len, 21, 10)
    return input_tensor


def train_model(train_data, num_classes, hand_type, config, time_len=30):
    """
    训练模型
    train_data: 训练数据
    num_classes: 类别数量
    hand_type: "rh" 或 "lh"
    config: 训练配置字典 {'epochs', 'batch_size', 'dp_rate', 'lr'}
    time_len: 时间长度
    返回: 训练好的模型
    """
    if len(train_data) == 0:
        return None

    # 创建数据集
    train_dataset = Hand_Dataset(train_data, use_data_aug=True, time_len=time_len)
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'],
                              shuffle=True, num_workers=0, pin_memory=False)

    # 初始化模型
    model = DG_STA(num_classes, config['dp_rate'], time_len)
    model = torch.nn.DataParallel(model).cuda()
    model_solver = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=config['lr'])
    criterion = torch.nn.CrossEntropyLoss()

    # 训练模型
    model.train()
    for epoch in range(config['epochs']):
        for sample_batched in train_loader:
            data = sample_batched["skeleton"].float().cuda()
            label = sample_batched["label"].long().cuda()
            score = model(data)
            loss = criterion(score, label)

            model.zero_grad()
            loss.backward()
            model_solver.step()

    return model


def predict_with_model(model, input_tensor, device, label_mapping):
    """
    使用模型进行预测
    """
    with torch.no_grad():
        input_tensor = input_tensor.to(device)
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1).cpu().numpy()[0]
        predicted = np.argmax(probabilities)
        confidence = probabilities[predicted]
        predicted_label = label_mapping.get(predicted, "unknown")
        return predicted_label, confidence


def test_models(right_model, left_model, test_data, device, time_len=30):
    """
    测试模型
    right_model: 右手模型
    left_model: 左手模型
    test_data: 测试数据
    device: 设备
    time_len: 时间长度
    返回: 测试结果
    """
    results = {}

    for subject_name, subject_data in test_data.items():
        subject_results = []

        for segment_path, true_label, testee_name, sequence_name in subject_data:
            # 尝试加载左手数据
            lh_features = load_sample_for_testing(segment_path, hand_type="lh")

            prediction = "unknown"
            used_model = "none"

            # 判断使用哪个模型
            if lh_features is not None and left_model is not None:
                # 左手数据有效（不全为0），使用左手模型
                lh_input = prepare_dgsta_input(lh_features, time_len)
                lh_pred, lh_conf = predict_with_model(left_model, lh_input, device, LEFT_HAND_LABELS)
                prediction = lh_pred
                used_model = "left"
            else:
                # 左手数据全为0或不存在，使用右手模型
                rh_features = load_sample_for_testing(segment_path, hand_type="rh")
                if rh_features is not None and right_model is not None:
                    rh_input = prepare_dgsta_input(rh_features, time_len)
                    rh_pred, rh_conf = predict_with_model(right_model, rh_input, device, RIGHT_HAND_LABELS)
                    prediction = rh_pred
                    used_model = "right"

            subject_results.append((prediction, true_label, testee_name, sequence_name, used_model))

        results[subject_name] = subject_results

    return results


def analyze_test_results(results):
    """
    分析测试结果
    """
    total_samples = 0
    correct_samples = 0
    class_stats = defaultdict(lambda: {"total": 0, "correct": 0})

    for subject_name, subject_results in results.items():
        for prediction, true_label, testee_name, sequence_name, used_model in subject_results:
            total_samples += 1
            class_stats[true_label]["total"] += 1

            if prediction == true_label:
                correct_samples += 1
                class_stats[true_label]["correct"] += 1

    # 计算各类别准确率
    class_accuracies = {}
    for label, stats in class_stats.items():
        if stats["total"] > 0:
            accuracy = stats["correct"] / stats["total"]
            class_accuracies[label] = accuracy

    overall_accuracy = correct_samples / total_samples if total_samples > 0 else 0

    return overall_accuracy, class_accuracies, total_samples, correct_samples, class_stats


def generate_combinations():
    """
    生成所有7人训练3人测试的组合
    返回: 组合列表，每个组合包含 (train_indices, test_indices)
    """
    all_indices = list(range(10))
    combinations = []

    # 生成所有C(10,3) = 120种组合
    for test_indices in itertools.combinations(all_indices, 3):
        train_indices = [i for i in all_indices if i not in test_indices]
        combinations.append((train_indices, list(test_indices)))

    return combinations


def main():
    """
    主函数：执行10人交叉验证
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 80)
    print("10人交叉验证实验 (3D + 7面积特征)")
    print("=" * 80)
    print(f"使用设备: {device}")
    print(f"时间长度: {TIME_LEN}")
    print(f"特征维度: 3D坐标(3) + 7面积(7) = 10维")
    print(f"\n右手模型配置: {RIGHT_HAND_CONFIG}")
    print(f"左手模型配置: {LEFT_HAND_CONFIG}")

    # 生成所有组合
    combinations = generate_combinations()
    print(f"\n总共 {len(combinations)} 种组合 (7人训练, 3人测试)")

    # 存储所有结果
    all_results = []
    overall_stats = defaultdict(lambda: {"total": 0, "correct": 0})

    # 设置日志
    log_file = "cross_validation_results_7area.txt"
    logging.basicConfig(level=logging.INFO, format='%(message)s', handlers=[
        logging.FileHandler(log_file, mode='w', encoding='utf-8'),
        logging.StreamHandler()
    ])

    logging.info("=" * 80)
    logging.info("10人交叉验证实验 (3D + 7面积特征)")
    logging.info("=" * 80)
    logging.info(f"使用设备: {device}")
    logging.info(f"时间长度: {TIME_LEN}")
    logging.info(f"特征维度: 3D坐标(3) + 7面积(7) = 10维")
    logging.info(f"右手模型配置: {RIGHT_HAND_CONFIG}")
    logging.info(f"左手模型配置: {LEFT_HAND_CONFIG}")
    logging.info(f"总共 {len(combinations)} 种组合")
    logging.info("=" * 80)

    start_time = time.time()

    # 遍历每种组合
    for i, (train_indices, test_indices) in enumerate(combinations):
        logging.info(f"\n{'=' * 80}")
        logging.info(f"组合 {i + 1}/{len(combinations)}")
        logging.info(f"训练人员: {[PERSON_NAMES[idx] for idx in train_indices]}")
        logging.info(f"测试人员: {[PERSON_NAMES[idx] for idx in test_indices]}")
        logging.info("=" * 80)

        try:
            # 获取训练数据
            logging.info("\n[1/5] 加载训练数据...")
            right_train_data = get_training_data_for_subjects(train_indices, hand_type="rh")
            left_train_data = get_training_data_for_subjects(train_indices, hand_type="lh")

            logging.info(f"  ✓ 右手训练样本数 (zero~five): {len(right_train_data)}")
            logging.info(f"  ✓ 左手训练样本数 (six~nine): {len(left_train_data)}")

            # 训练右手模型
            logging.info("\n[2/5] 训练右手模型 (zero~five)...")
            right_model = train_model(right_train_data, num_classes=6, hand_type="rh",
                                      config=RIGHT_HAND_CONFIG, time_len=TIME_LEN)
            logging.info("  ✓ 右手模型训练完成")

            # 训练左手模型
            logging.info("\n[3/5] 训练左手模型 (six~nine)...")
            left_model = train_model(left_train_data, num_classes=4, hand_type="lh",
                                     config=LEFT_HAND_CONFIG, time_len=TIME_LEN)
            logging.info("  ✓ 左手模型训练完成")

            # 获取测试数据
            logging.info("\n[4/5] 加载测试数据...")
            test_data = get_test_data_for_subjects(test_indices)
            total_test_samples = sum(len(data) for data in test_data.values())
            logging.info(f"  ✓ 测试样本总数: {total_test_samples}")

            # 测试模型
            logging.info("\n[5/5] 测试模型...")
            test_results = test_models(right_model, left_model, test_data, device, TIME_LEN)
            logging.info("  ✓ 测试完成")

            # 分析结果
            overall_acc, class_accs, total_samples, correct_samples, class_stats = analyze_test_results(test_results)

            # 记录结果
            result = {
                'combination': i + 1,
                'train_subjects': [PERSON_NAMES[idx] for idx in train_indices],
                'test_subjects': [PERSON_NAMES[idx] for idx in test_indices],
                'overall_accuracy': overall_acc,
                'class_accuracies': class_accs,
                'total_samples': total_samples,
                'correct_samples': correct_samples
            }
            all_results.append(result)

            # 累计统计
            for label, stats in class_stats.items():
                overall_stats[label]["total"] += stats["total"]
                overall_stats[label]["correct"] += stats["correct"]

            # 输出结果
            logging.info(f"\n{'─' * 80}")
            logging.info("测试结果:")
            logging.info(f"  整体准确率: {overall_acc:.4f} ({correct_samples}/{total_samples})")
            logging.info("\n  各类别准确率:")
            for label in sorted(class_accs.keys()):
                acc = class_accs[label]
                total = class_stats[label]["total"]
                correct = class_stats[label]["correct"]
                logging.info(f"    {label:>5}: {acc:.4f} ({correct}/{total})")

        except Exception as e:
            logging.error(f"\n✗ 组合 {i + 1} 处理失败: {e}")
            import traceback
            logging.error(traceback.format_exc())
            continue

    # 计算平均结果
    elapsed_time = time.time() - start_time

    logging.info("\n" + "=" * 80)
    logging.info("最终结果汇总")
    logging.info("=" * 80)

    if all_results:
        avg_overall_acc = np.mean([r['overall_accuracy'] for r in all_results])
        logging.info(f"\n平均整体准确率: {avg_overall_acc:.4f}")

        # 计算各类别平均准确率
        all_labels = sorted(overall_stats.keys())

        logging.info("\n各类别平均准确率:")
        logging.info("类别      准确率    样本数")
        logging.info("-" * 40)
        for label in all_labels:
            total_correct = overall_stats[label]["correct"]
            total_samples = overall_stats[label]["total"]
            if total_samples > 0:
                avg_acc = total_correct / total_samples
                logging.info(f"{label:>5}     {avg_acc:.4f}    {total_correct}/{total_samples}")

    logging.info("\n" + "=" * 80)
    logging.info(f"实验完成！总用时: {elapsed_time / 60:.2f} 分钟")
    logging.info(f"结果已保存到: {log_file}")
    logging.info("=" * 80)


if __name__ == "__main__":
    main()