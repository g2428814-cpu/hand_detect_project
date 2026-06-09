import os
import numpy as np
import random
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from torch import nn, optim
from itertools import combinations
import json
from collections import defaultdict


# 假设你的DDNet模型在这个路径
# from models.DDNet_Original import DDNet_Original as DDNet
# 如果模型不可用,需要先导入或定义


# Set random seed for reproducibility
def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# 训练数据集加载器
class TrainingDataset(Dataset):
    def __init__(self, data_dirs, action_labels, frame_l=30, hand_type='rh'):
        """
        hand_type: 'rh' for right hand (zero~five), 'lh' for left hand (six~nine)
        """
        self.data_dirs = data_dirs
        self.action_labels = action_labels
        self.frame_l = frame_l
        self.hand_type = hand_type
        self.data = []
        self.labels = []

        for data_dir in self.data_dirs:
            if not os.path.exists(data_dir):
                continue

            for action_folder in self.action_labels:
                action_path = os.path.join(data_dir, action_folder)
                if not os.path.exists(action_path):
                    continue

                label = self.action_labels.index(action_folder)

                for instance_id in range(10):
                    instance_path = os.path.join(action_path, str(instance_id))
                    if not os.path.exists(instance_path):
                        continue

                    # 根据手的类型加载对应的数据文件
                    hand_3d_file = os.path.join(instance_path, f"{hand_type}_Normalized_3D.txt")
                    hand_area_file = os.path.join(instance_path, f"{hand_type}_7_Area_New.txt")

                    if not os.path.exists(hand_3d_file) or not os.path.exists(hand_area_file):
                        continue

                    try:
                        hand_3d_data = np.loadtxt(hand_3d_file).reshape(self.frame_l, 21, 3)
                        hand_area_data = np.loadtxt(hand_area_file).reshape(self.frame_l, 7)

                        self.data.append((hand_3d_data, hand_area_data))
                        self.labels.append(label)
                    except Exception as e:
                        continue

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        hand_3d_data, hand_area_data = self.data[idx]
        label = self.labels[idx]
        return torch.tensor(hand_3d_data, dtype=torch.float32), \
            torch.tensor(hand_area_data, dtype=torch.float32), label


def train_model(model, train_loader, val_loader, criterion, optimizer, epochs=20, device='cuda'):
    """训练模型并返回最佳验证准确率"""
    best_val_acc = 0.0
    best_model_state = None

    for epoch in range(epochs):
        model.train()
        running_loss = 0

        for data_3d, data_dist, target in train_loader:
            data_3d, data_dist, target = data_3d.to(device), data_dist.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data_dist, data_3d)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data_3d, data_dist, target in val_loader:
                data_3d, data_dist, target = data_3d.to(device), data_dist.to(device), target.to(device)
                output = model(data_dist, data_3d)
                _, preds = torch.max(output, 1)
                correct += (preds == target).sum().item()
                total += target.size(0)

        val_acc = correct / total if total > 0 else 0

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()

    # 恢复最佳模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return model, best_val_acc


def load_test_segment(segment_path, frame_l=30):
    """加载测试segment的数据"""
    lh_3d_file = os.path.join(segment_path, "lh_Normalized_3D.txt")
    lh_area_file = os.path.join(segment_path, "lh_7_Area_New.txt")
    rh_3d_file = os.path.join(segment_path, "rh_Normalized_3D.txt")
    rh_area_file = os.path.join(segment_path, "rh_7_Area_New.txt")

    # 检查文件是否存在
    if not all(os.path.exists(f) for f in [lh_3d_file, lh_area_file, rh_3d_file, rh_area_file]):
        return None, None, None, None, False

    try:
        lh_3d = np.loadtxt(lh_3d_file).reshape(frame_l, 21, 3)
        lh_area = np.loadtxt(lh_area_file).reshape(frame_l, 7)
        rh_3d = np.loadtxt(rh_3d_file).reshape(frame_l, 21, 3)
        rh_area = np.loadtxt(rh_area_file).reshape(frame_l, 7)

        # 判断左手数据是否全为0
        lh_is_zero = (np.all(lh_3d == 0) and np.all(lh_area == 0))

        return lh_3d, lh_area, rh_3d, rh_area, lh_is_zero
    except Exception as e:
        return None, None, None, None, False


def test_models(rh_model, lh_model, test_person_dirs, device='cuda'):
    """测试模型并返回每个类别的准确率"""

    # 序列标签定义
    sequence_labels = {
        "LHY": ["one", "eight", "three", "seven", "seven", "five", "two", "six", "eight", "zero", "three"],
        "HHB": ["one", "eight", "six", "eight", "five", "nine", "nine", "zero", "one", "zero", "two"],
        "WZQ": ["one", "eight", "eight", "six", "six", "zero", "six", "one", "zero", "zero", "one"],
        "LK": ["one", "seven", "three", "three", "eight", "nine", "six", "six", "seven", "zero", "one"],
        "SYZ": ["one", "seven", "seven", "six", "zero", "two", "three", "one", "five", "six", "two"],
        "QXT": ["one", "eight", "zero", "zero", "seven", "seven", "three", "six", "six", "four", "four"],
        "QXH": ["one", "eight", "two", "six", "six", "two", "five", "three", "two", "seven", "one"]
    }

    # 动作标签映射
    action_to_idx = {
        'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4,
        'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9
    }

    # 统计每个类别的正确和总数
    class_correct = [0] * 10
    class_total = [0] * 10

    rh_model.eval()
    lh_model.eval()

    # 遍历每个测试人员
    for test_dir in test_person_dirs:
        if not os.path.exists(test_dir):
            continue

        # 遍历该人员的所有序列文件夹
        for seq_name in sequence_labels.keys():
            for seq_idx in range(1, 6):  # 每个序列有5次重复
                seq_folder = f"{seq_name}_{seq_idx}"
                seq_path = os.path.join(test_dir, seq_folder, "stable_images_30")

                if not os.path.exists(seq_path):
                    continue

                # 获取该序列的真实标签
                true_labels = sequence_labels[seq_name]

                # 遍历11个segment
                for seg_idx in range(1, 12):
                    segment_path = os.path.join(seq_path, f"segment_{seg_idx}")

                    if seg_idx > len(true_labels):
                        break

                    true_label_name = true_labels[seg_idx - 1]
                    true_label_idx = action_to_idx[true_label_name]

                    # 加载数据
                    lh_3d, lh_area, rh_3d, rh_area, lh_is_zero = load_test_segment(segment_path)

                    if lh_3d is None:
                        continue

                    class_total[true_label_idx] += 1

                    with torch.no_grad():
                        if lh_is_zero:
                            # 使用右手模型 (预测 0-5)
                            rh_3d_tensor = torch.tensor(rh_3d, dtype=torch.float32).unsqueeze(0).to(device)
                            rh_area_tensor = torch.tensor(rh_area, dtype=torch.float32).unsqueeze(0).to(device)
                            output = rh_model(rh_area_tensor, rh_3d_tensor)
                            _, pred = torch.max(output, 1)
                            pred_idx = pred.item()  # 0-5
                        else:
                            # 使用左手模型 (预测 0-3, 需要映射到 6-9)
                            lh_3d_tensor = torch.tensor(lh_3d, dtype=torch.float32).unsqueeze(0).to(device)
                            lh_area_tensor = torch.tensor(lh_area, dtype=torch.float32).unsqueeze(0).to(device)
                            output = lh_model(lh_area_tensor, lh_3d_tensor)
                            _, pred = torch.max(output, 1)
                            pred_idx = pred.item() + 6  # 映射到 6-9

                        if pred_idx == true_label_idx:
                            class_correct[true_label_idx] += 1

    return class_correct, class_total


def main():
    # 设置随机种子
    set_random_seed(42)

    # ===================== 配置参数 =====================
    frame_l = 30  # 帧长度(固定30帧)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 右手模型参数配置 (zero~five, 6个类别)
    rh_config = {
        'batch_size': 16,  # 批次大小
        'epochs': 50,  # 训练轮数
        'learning_rate': 0.0001,  # 学习率
        'filters': 64  # DDNet模型的filters参数
    }

    # 左手模型参数配置 (six~nine, 4个类别)
    lh_config = {
        'batch_size': 16,  # 批次大小
        'epochs': 50,  # 训练轮数
        'learning_rate': 0.0001,  # 学习率
        'filters': 64  # DDNet模型的filters参数
    }

    print("=" * 80)
    print("配置信息:")
    print(f"  设备: {device}")
    print(f"  帧长度: {frame_l}")
    print(f"\n右手模型配置 (zero~five):")
    for key, value in rh_config.items():
        print(f"    {key}: {value}")
    print(f"\n左手模型配置 (six~nine):")
    for key, value in lh_config.items():
        print(f"    {key}: {value}")
    print("=" * 80 + "\n")

    # 数据路径
    all_person_names = ["CQY", "HHB", "HJH", "HY", "HYA", "LPY", "TZY", "WJH", "YYD", "ZH"]
    train_base_path = r"D:\MEDIAPIPE(USA)\DATA(DanDu)"
    test_base_path = r"D:\MEDIAPIPE(USA)\DATA(LianXu)"

    # 动作标签
    rh_actions = ['zero', 'one', 'two', 'three', 'four', 'five']  # 右手: 0-5
    lh_actions = ['six', 'seven', 'eight', 'nine']  # 左手: 6-9

    # 存储所有组合的结果
    all_results = []

    # 生成所有120种组合
    all_combinations = list(combinations(range(10), 7))  # C(10,7) = 120
    print(f"Total combinations: {len(all_combinations)}")

    # !!!! 重要: 需要导入DDNet模型
    # 这里假设你已经有了DDNet的定义
    try:
        from models.DDNet_Original import DDNet_Original as DDNet
    except:
        print("ERROR: Cannot import DDNet model!")
        print("Please make sure the model is available in models/DDNet_Original.py")
        return

    # 遍历每种组合
    for comb_idx, train_indices in enumerate(all_combinations, 1):
        print(f"\n{'=' * 80}")
        print(f"Combination {comb_idx}/120")
        print(f"{'=' * 80}")

        # 确定训练和测试人员
        train_persons = [all_person_names[i] for i in train_indices]
        test_persons = [all_person_names[i] for i in range(10) if i not in train_indices]

        print(f"Training persons: {train_persons}")
        print(f"Testing persons: {test_persons}")

        # 构建训练数据路径
        train_dirs = [os.path.join(train_base_path, f"MP_Data_2025_{name}") for name in train_persons]

        # 构建测试数据路径
        test_dirs = [os.path.join(test_base_path, f"Number_Data_2025_{name}") for name in test_persons]

        # ========================= 训练右手模型 =========================
        print("\n--- Training Right Hand Model (zero~five) ---")
        rh_dataset = TrainingDataset(train_dirs, rh_actions, frame_l, hand_type='rh')

        if len(rh_dataset) == 0:
            print("No right hand data loaded!")
            continue

        # 准备数据
        rh_data_3d, rh_data_area, rh_labels = [], [], []
        for data_3d, data_area, label in rh_dataset:
            rh_data_3d.append(data_3d.numpy())
            rh_data_area.append(data_area.numpy())
            rh_labels.append(label)

        rh_data_3d = np.array(rh_data_3d)
        rh_data_area = np.array(rh_data_area)
        rh_labels = np.array(rh_labels)

        # 划分训练集和验证集
        X_train_3d, X_val_3d, X_train_area, X_val_area, y_train, y_val = train_test_split(
            rh_data_3d, rh_data_area, rh_labels, test_size=0.1, stratify=rh_labels, random_state=42
        )

        train_dataset = TensorDataset(
            torch.tensor(X_train_3d, dtype=torch.float32),
            torch.tensor(X_train_area, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long)
        )

        val_dataset = TensorDataset(
            torch.tensor(X_val_3d, dtype=torch.float32),
            torch.tensor(X_val_area, dtype=torch.float32),
            torch.tensor(y_val, dtype=torch.long)
        )

        train_loader = DataLoader(train_dataset, rh_config['batch_size'], shuffle=True, drop_last=True)
        val_loader = DataLoader(val_dataset, rh_config['batch_size'], shuffle=False, drop_last=False)

        # 初始化并训练右手模型
        rh_model = DDNet(frame_l=frame_l, joint_n=21, joint_d=3, feat_d=7,
                         filters=rh_config['filters'], class_num=6).to(device)
        rh_optimizer = optim.Adam(rh_model.parameters(), lr=rh_config['learning_rate'])
        rh_criterion = nn.CrossEntropyLoss()

        rh_model, rh_val_acc = train_model(rh_model, train_loader, val_loader,
                                           rh_criterion, rh_optimizer, rh_config['epochs'], device)
        print(f"Right hand model best validation accuracy: {rh_val_acc:.4f}")

        # ========================= 训练左手模型 =========================
        print("\n--- Training Left Hand Model (six~nine) ---")
        lh_dataset = TrainingDataset(train_dirs, lh_actions, frame_l, hand_type='lh')

        if len(lh_dataset) == 0:
            print("No left hand data loaded!")
            continue

        # 准备数据
        lh_data_3d, lh_data_area, lh_labels = [], [], []
        for data_3d, data_area, label in lh_dataset:
            lh_data_3d.append(data_3d.numpy())
            lh_data_area.append(data_area.numpy())
            lh_labels.append(label)

        lh_data_3d = np.array(lh_data_3d)
        lh_data_area = np.array(lh_data_area)
        lh_labels = np.array(lh_labels)

        # 划分训练集和验证集
        X_train_3d, X_val_3d, X_train_area, X_val_area, y_train, y_val = train_test_split(
            lh_data_3d, lh_data_area, lh_labels, test_size=0.1, stratify=lh_labels, random_state=42
        )

        train_dataset = TensorDataset(
            torch.tensor(X_train_3d, dtype=torch.float32),
            torch.tensor(X_train_area, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long)
        )

        val_dataset = TensorDataset(
            torch.tensor(X_val_3d, dtype=torch.float32),
            torch.tensor(X_val_area, dtype=torch.float32),
            torch.tensor(y_val, dtype=torch.long)
        )

        train_loader = DataLoader(train_dataset, lh_config['batch_size'], shuffle=True, drop_last=True)
        val_loader = DataLoader(val_dataset, lh_config['batch_size'], shuffle=False, drop_last=False)

        # 初始化并训练左手模型
        lh_model = DDNet(frame_l=frame_l, joint_n=21, joint_d=3, feat_d=7,
                         filters=lh_config['filters'], class_num=4).to(device)
        lh_optimizer = optim.Adam(lh_model.parameters(), lr=lh_config['learning_rate'])
        lh_criterion = nn.CrossEntropyLoss()

        lh_model, lh_val_acc = train_model(lh_model, train_loader, val_loader,
                                           lh_criterion, lh_optimizer, lh_config['epochs'], device)
        print(f"Left hand model best validation accuracy: {lh_val_acc:.4f}")

        # ========================= 测试模型 =========================
        print("\n--- Testing Models ---")
        class_correct, class_total = test_models(rh_model, lh_model, test_dirs, device)

        # 打印当前组合的结果
        action_names = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']
        print("\nCurrent combination results:")
        for i, action in enumerate(action_names):
            if class_total[i] > 0:
                acc = 100 * class_correct[i] / class_total[i]
                print(f"  {action}: {acc:.2f}% ({class_correct[i]}/{class_total[i]})")
            else:
                print(f"  {action}: N/A (0/0)")

        overall_acc = 100 * sum(class_correct) / sum(class_total) if sum(class_total) > 0 else 0
        print(f"  Overall: {overall_acc:.2f}% ({sum(class_correct)}/{sum(class_total)})")

        # 保存结果
        all_results.append({
            'combination': comb_idx,
            'train_persons': train_persons,
            'test_persons': test_persons,
            'class_correct': class_correct,
            'class_total': class_total,
            'overall_accuracy': overall_acc
        })

    # ========================= 计算平均结果 =========================
    print(f"\n{'=' * 80}")
    print("FINAL AVERAGE RESULTS ACROSS ALL 120 COMBINATIONS")
    print(f"{'=' * 80}\n")

    # 累计所有结果
    total_class_correct = [0] * 10
    total_class_total = [0] * 10

    for result in all_results:
        for i in range(10):
            total_class_correct[i] += result['class_correct'][i]
            total_class_total[i] += result['class_total'][i]

    # 打印每个类别的平均准确率
    action_names = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']
    for i, action in enumerate(action_names):
        if total_class_total[i] > 0:
            avg_acc = 100 * total_class_correct[i] / total_class_total[i]
            print(f"{action} 平均准确率: {avg_acc:.2f}% ({total_class_correct[i]}/{total_class_total[i]})")
        else:
            print(f"{action} 平均准确率: N/A (0/0)")

    # 打印整体平均准确率
    total_correct = sum(total_class_correct)
    total_samples = sum(total_class_total)
    overall_avg_acc = 100 * total_correct / total_samples if total_samples > 0 else 0
    print(f"\n整体平均准确率: {overall_avg_acc:.2f}% ({total_correct}/{total_samples})")

    # 保存详细结果到文件
    with open('cross_validation_results.json', 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print("\nDetailed results saved to: cross_validation_results.json")


if __name__ == "__main__":
    main()