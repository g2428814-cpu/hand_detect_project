# test_continuous_data_with_dgsta.py
import torch
import numpy as np
import os
import pandas as pd
import logging
from collections import defaultdict
import warnings
import sys

# 确保可以从本项目根目录导入 model 包
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
MODEL_DIR = os.path.join(CURRENT_DIR, "model")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

# 导入模型相关模块
from model.network import DG_STA
from model.st_att_layer import *

warnings.filterwarnings("ignore")

# 定义标签映射 - 与GCN测试保持一致
right_hand_labels = {
    0: "zero",
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five"
}

left_hand_labels = {
    0: "six",
    1: "seven",
    2: "eight",
    3: "nine",
}

# 各测试者的正确结果映射 - 与GCN测试保持一致
CORRECT_RESULTS = {
    "LHY": ["one", "eight", "three", "seven", "seven", "five", "two", "six", "eight", "zero", "three"],
    "HHB": ["one", "eight", "six", "eight", "five", "nine", "nine", "zero", "one", "zero", "two"],
    "WZQ": ["one", "eight", "eight", "six", "six", "zero", "six", "one", "zero", "zero", "one"],
    "LK": ["one", "seven", "three", "three", "eight", "nine", "six", "six", "seven", "zero", "one"],
    "SYZ": ["one", "seven", "seven", "six", "zero", "two", "three", "one", "five", "six", "two"],
    "QXT": ["one", "eight", "zero", "zero", "seven", "seven", "three", "six", "six", "four", "four"],
    "QXH": ["one", "eight", "two", "six", "six", "two", "five", "three", "two", "seven", "one"]
}


def load_sample_for_dgsta(sample_path, hand_type="rh"):
    """
    为DG-STA模型加载单个样本数据（3D坐标+7个面积值）
    sample_path: 包含数据文件的文件夹路径
    hand_type: "rh" 表示右手，"lh" 表示左手
    返回: features array with shape (num_frames, 21, 10)
    """
    # 根据手的类型选择文件
    if hand_type == "rh":
        coord_file = os.path.join(sample_path, "rh_Normalized_3D.txt")
        area_file = os.path.join(sample_path, "rh_7_Area_New.txt")
    else:  # lh
        coord_file = os.path.join(sample_path, "lh_Normalized_3D.txt")
        area_file = os.path.join(sample_path, "lh_7_Area_New.txt")

    # 检查文件是否存在
    if not (os.path.exists(coord_file) and os.path.exists(area_file)):
        return None

    try:
        # 读取数据
        coords = np.loadtxt(coord_file)  # 形状应为 (T, 63)
        areas = np.loadtxt(area_file)  # 形状应为 (T, 7)

        # 基本维度检查
        if coords.ndim != 2 or coords.shape[1] != 63:
            logging.warning(f"坐标数据维度不正确: {coords.shape}, 期望 (?, 63)")
            return None

        # 检查左手是否全零
        if hand_type == "lh" and np.all(coords == 0):
            return None

        num_frames = coords.shape[0]

        # 处理7个面积值的维度
        if areas.ndim != 2 or areas.shape[1] != 7:
            logging.warning(f"面积数据维度不正确: {areas.shape}, 期望 (?, 7)")
            return None

        if areas.shape[0] != num_frames:
            logging.warning(f"面积帧数与坐标不一致: areas={areas.shape[0]}, coords={num_frames}")
            return None

        # 重塑坐标数据: (T, 63) -> (T, 21, 3)
        coords = coords.reshape(num_frames, 21, 3)

        # 将每帧的7个面积值扩展为 (21, 7)
        areas = areas.reshape(num_frames, 1, 7)  # (T, 1, 7)
        areas = np.repeat(areas, 21, axis=1)  # (T, 21, 7)

        # 拼接得到 (x, y, z, 7个面积值) -> (T, 21, 10)
        features = np.concatenate([coords, areas], axis=2)
        return features

    except Exception as e:
        logging.error(f"加载样本 {sample_path} 时出错: {e}")
        return None


def prepare_dgsta_input(features, time_len=30):
    """
    为DG-STA模型准备输入数据
    features: (num_frames, 21, 10) - 3D坐标 + 7个面积值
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


def load_dgsta_model(model_path, num_classes, time_len, dp_rate=0.4, device='cuda'):
    """
    加载DG-STA模型
    """
    try:
        model = DG_STA(num_classes, dp_rate, time_len)
        model = torch.nn.DataParallel(model)

        # 加载模型权重
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint)

        model = model.to(device)
        model.eval()

        return model
    except Exception as e:
        logging.error(f"加载模型 {model_path} 时出错: {e}")
        return None


def predict_dgsta(model, input_tensor, device, label_mapping):
    """
    使用DG-STA模型进行预测
    """
    with torch.no_grad():
        input_tensor = input_tensor.to(device)

        # 模型推理
        output = model(input_tensor)  # (1, num_classes)

        # 获取预测结果
        probabilities = torch.softmax(output, dim=1).cpu().numpy()[0]
        predicted = np.argmax(probabilities)
        confidence = probabilities[predicted]

        # 映射到标签
        predicted_label = label_mapping.get(predicted, "unknown")

        return predicted_label, confidence


def process_single_folder_dgsta(base_dir, right_model, left_model, device, folder_name, time_len=30):
    """
    使用DG-STA处理单个文件夹
    """
    folder_results = defaultdict(list)

    # 遍历所有测试者目录
    testee_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]

    for testee_dir in testee_dirs:
        testee_name = testee_dir.split('_')[0]  # 获取测试者名称

        if testee_name not in CORRECT_RESULTS:
            logging.warning(f"跳过测试者 {testee_dir}，没有预定义的正确结果")
            continue

        logging.info(f"  处理测试者: {testee_dir}")

        # 构建稳定图像路径
        stable_images_path = os.path.join(base_dir, testee_dir, "stable_images_30")
        if not os.path.exists(stable_images_path):
            logging.warning(f"    未找到 stable_images_30 目录: {stable_images_path}")
            continue

        # 迭代每个未知手势
        segments = [f"segment_{i}" for i in range(1, 12)]
        testee_results = []

        for segment in segments:
            segment_path = os.path.join(stable_images_path, segment)
            logging.info(f"    处理 {segment} ...")

            try:
                # 尝试加载右手数据
                rh_features = load_sample_for_dgsta(segment_path, hand_type="rh")

                # 尝试加载左手数据
                lh_features = load_sample_for_dgsta(segment_path, hand_type="lh")

                prediction = "unknown"

                # 判断使用哪个模型
                if lh_features is not None and left_model is not None:
                    # 左手数据有效，使用左手模型
                    lh_input = prepare_dgsta_input(lh_features, time_len)
                    lh_pred, lh_conf = predict_dgsta(left_model, lh_input, device, left_hand_labels)
                    prediction = lh_pred
                    logging.info(f"      左手识别结果: {lh_pred} (置信度: {lh_conf:.3f})")

                elif rh_features is not None and right_model is not None:
                    # 使用右手模型
                    rh_input = prepare_dgsta_input(rh_features, time_len)
                    rh_pred, rh_conf = predict_dgsta(right_model, rh_input, device, right_hand_labels)
                    prediction = rh_pred
                    logging.info(f"      右手识别结果: {rh_pred} (置信度: {rh_conf:.3f})")

                else:
                    logging.warning(f"      无法加载 {segment} 的数据")

                testee_results.append(prediction)

            except Exception as e:
                logging.error(f"      处理 {segment} 时出错: {e}")
                import traceback
                logging.error(traceback.format_exc())
                testee_results.append("error")

        # 存储该测试者的结果
        folder_results[testee_name].append((testee_dir, testee_results))

    return folder_results


def analyze_results(results, folder_name):
    """
    分析单个文件夹的结果 - 与GCN测试保持一致
    """
    total_segments = 0
    correct_segments = 0
    detailed_report = []

    # 统计每个位置的错误情况
    position_errors = defaultdict(lambda: defaultdict(int))

    for testee_name, testee_data in results.items():
        correct_sequence = CORRECT_RESULTS[testee_name]

        for testee_dir, predictions in testee_data:
            # 确保预测结果数量正确
            if len(predictions) != len(correct_sequence):
                logging.warning(
                    f"{testee_dir} 的预测结果数量({len(predictions)})与正确序列({len(correct_sequence)})不匹配")
                continue

            # 对比结果
            correct_count = 0
            errors = []

            for i, (pred, true) in enumerate(zip(predictions, correct_sequence)):
                total_segments += 1
                if pred == true:
                    correct_count += 1
                    correct_segments += 1
                else:
                    errors.append(f"{i + 1}({true}->{pred})")
                    position_errors[i + 1][f"{true}->{pred}"] += 1

            # 生成详细报告
            accuracy = correct_count / len(correct_sequence) * 100
            if errors:
                result_msg = f"{testee_dir}: 正确率 {accuracy:.1f}% ({correct_count}/{len(correct_sequence)}), 错误: {', '.join(errors)}"
            else:
                result_msg = f"{testee_dir}: 全部正确! (11/11)"

            detailed_report.append((accuracy, result_msg))

    # 按准确率排序报告
    detailed_report.sort(key=lambda x: x[0], reverse=True)

    return total_segments, correct_segments, detailed_report, position_errors


def main():
    # 设置参数
    time_len = 30  # 帧数
    dp_rate = 0.4  # dropout率

    # 右手模型参数（3D坐标+7面积）
    right_num_classes = 6
    right_model_path = r"D:\MEDIAPIPE(USA)\DG_STA\DG_STA（十人712）\3d&7MJ_NEW——rh\model\model\best_model.pth"

    # 左手模型参数（3D坐标+7面积）
    left_num_classes = 4
    left_model_path = r"D:\MEDIAPIPE(USA)\DG_STA\DG_STA（十人712）\3d&7MJ_NEW——lh\model\model\best_model.pth"

    # 设备设置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 定义所有要处理的文件夹 - 与GCN测试保持一致
    base_dirs = [
        "D:/MEDIAPIPE(USA)/DATA(LianXu)/Number_Data_2025_CQY",
        "D:/MEDIAPIPE(USA)/DATA(LianXu)/Number_Data_2025_HHB",
        "D:/MEDIAPIPE(USA)/DATA(LianXu)/Number_Data_2025_HJH",
        "D:/MEDIAPIPE(USA)/DATA(LianXu)/Number_Data_2025_HY",
        "D:/MEDIAPIPE(USA)/DATA(LianXu)/Number_Data_2025_HYA",
        "D:/MEDIAPIPE(USA)/DATA(LianXu)/Number_Data_2025_LPY",
        "D:/MEDIAPIPE(USA)/DATA(LianXu)/Number_Data_2025_TZY",
        "D:/MEDIAPIPE(USA)/DATA(LianXu)/Number_Data_2025_WJH",
        "D:/MEDIAPIPE(USA)/DATA(LianXu)/Number_Data_2025_YYD",
        "D:/MEDIAPIPE(USA)/DATA(LianXu)/Number_Data_2025_ZH"
    ]

    # 设置总的 logging
    overall_log_file = "D:/MEDIAPIPE(USA)/DATA(LianXu)/dgsta_7areas_overall_results.txt"
    logging.basicConfig(level=logging.INFO, format='%(message)s', handlers=[
        logging.FileHandler(overall_log_file, mode='w', encoding='utf-8'),
        logging.StreamHandler()
    ])

    logging.info(f"使用设备: {device}")
    logging.info(f"时间长度: {time_len}")
    logging.info(f"Dropout率: {dp_rate}")
    logging.info(f"数据类型: 3D坐标 + 7个面积值")

    # 加载右手模型
    logging.info("加载右手DG-STA模型（3D坐标+7面积）...")
    right_model = load_dgsta_model(right_model_path, right_num_classes, time_len, dp_rate, device)
    if right_model is None:
        logging.error("无法加载右手模型，退出程序")
        return
    logging.info("右手DG-STA模型加载成功。")

    # 加载左手模型（如果存在）
    left_model = None
    if os.path.exists(left_model_path):
        logging.info("加载左手DG-STA模型（3D坐标+7面积）...")
        left_model = load_dgsta_model(left_model_path, left_num_classes, time_len, dp_rate, device)
        if left_model is not None:
            logging.info("左手DG-STA模型加载成功。")
        else:
            logging.warning("无法加载左手模型，将仅使用右手模型")
    else:
        logging.warning(f"左手模型文件不存在: {left_model_path}，将仅使用右手模型")

    # 存储所有文件夹的结果
    all_folder_results = {}
    overall_total_segments = 0
    overall_correct_segments = 0

    # 处理每个文件夹
    for base_dir in base_dirs:
        folder_name = os.path.basename(base_dir)

        if not os.path.exists(base_dir):
            logging.warning(f"文件夹不存在: {base_dir}")
            continue

        logging.info(f"\n{'=' * 60}")
        logging.info(f"开始处理文件夹: {folder_name}")
        logging.info(f"{'=' * 60}")

        # 为每个文件夹创建独立的日志文件
        folder_log_file = os.path.join(os.path.dirname(base_dir), f"dgsta_7areas_{folder_name}_results.txt")
        folder_logger = logging.getLogger(f'{folder_name}_logger')
        folder_logger.setLevel(logging.INFO)

        # 清除之前的处理器
        for handler in folder_logger.handlers[:]:
            folder_logger.removeHandler(handler)

        folder_handler = logging.FileHandler(folder_log_file, mode='w', encoding='utf-8')
        folder_handler.setFormatter(logging.Formatter('%(message)s'))
        folder_logger.addHandler(folder_handler)

        # 处理文件夹
        folder_results = process_single_folder_dgsta(
            base_dir, right_model, left_model, device, folder_name, time_len
        )

        # 分析该文件夹的结果
        total_segments, correct_segments, detailed_report, position_errors = analyze_results(folder_results,
                                                                                             folder_name)

        # 累计到总体统计
        overall_total_segments += total_segments
        overall_correct_segments += correct_segments

        # 输出该文件夹的详细结果
        folder_accuracy = (correct_segments / total_segments) * 100 if total_segments > 0 else 0

        folder_result_msg = f"\n{folder_name} 文件夹结果分析:\n" + "=" * 50
        logging.info(folder_result_msg)
        folder_logger.info(folder_result_msg)

        for _, report in detailed_report:
            logging.info(report)
            folder_logger.info(report)

        # 输出该文件夹的位置错误统计
        if position_errors:
            error_msg = f"\n{folder_name} 各位置错误模式分析:"
            logging.info(error_msg)
            folder_logger.info(error_msg)
            for pos in sorted(position_errors.keys()):
                errors = position_errors[pos]
                most_common = max(errors.items(), key=lambda x: x[1])
                pos_msg = f"  位置{pos}: 最常见错误 {most_common[0]} (出现{most_common[1]}次)"
                logging.info(pos_msg)
                folder_logger.info(pos_msg)

        # 输出该文件夹的总体统计
        folder_summary = f"\n{folder_name} 统计: 总样本数={total_segments}, 正确识别数={correct_segments}, 正确率={folder_accuracy:.2f}%"
        logging.info(folder_summary)
        folder_logger.info(folder_summary)

        # 存储结果
        all_folder_results[folder_name] = {
            'total_segments': total_segments,
            'correct_segments': correct_segments,
            'accuracy': folder_accuracy,
            'detailed_report': detailed_report
        }

        # 关闭文件夹日志处理器
        folder_handler.close()

    # 输出最终的整体统计
    logging.info(f"\n{'=' * 80}")
    logging.info("所有文件夹的整体结果汇总（基于3D坐标+7面积）")
    logging.info(f"{'=' * 80}")

    # 按准确率排序输出各文件夹统计
    sorted_folders = sorted(all_folder_results.items(), key=lambda x: x[1]['accuracy'], reverse=True)

    for folder_name, stats in sorted_folders:
        logging.info(
            f"{folder_name}: 正确率 {stats['accuracy']:.2f}% ({stats['correct_segments']}/{stats['total_segments']})")

    # 计算整体准确率
    overall_accuracy = (overall_correct_segments / overall_total_segments) * 100 if overall_total_segments > 0 else 0

    logging.info(f"\n{'=' * 80}")
    logging.info(
        f"总体统计: 处理文件夹数={len(all_folder_results)}, 总样本数={overall_total_segments}, 总正确识别数={overall_correct_segments}, 总体正确率={overall_accuracy:.2f}%")
    logging.info(f"{'=' * 80}")


if __name__ == "__main__":
    main()