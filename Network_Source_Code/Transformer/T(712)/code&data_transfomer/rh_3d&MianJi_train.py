import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
import numpy as np
import random
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedShuffleSplit
from model import TimeSeriesTransformer
from collections import Counter
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # 指定使用哪块GPU

def fix_all_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

fix_all_seeds(seed=42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

class CustomDataset(Dataset):
    def __init__(self, input_fea, input_label):
        self.data = [torch.tensor(np.load(file), dtype=torch.float32) for file in input_fea]
        self.data = torch.cat(self.data, dim=0)
        # Reshape the data to (num_instances, time_frames, channels * feature_dims)
        self.data = self.data.view(-1, 30, 21 * 4)

        self.labels = [torch.tensor(np.load(file), dtype=torch.long) for file in input_label]
        self.labels = torch.cat(self.labels, dim=0)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

def train(model, criterion, optimizer, train_loader, val_loader, epochs, num_classes, save_dir):
    model = model.to(device)
    train_losses = []
    train_accuracies = []
    val_losses = []
    val_accuracies = []

    best_val_acc = 0.0
    best_model_path = os.path.join(save_dir, "bm_rh_3d&MianJi.pth")

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        correct = 0
        total = 0

        for data, labels in train_loader:
            data, labels = data.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(data)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_acc = correct / total
        train_losses.append(train_loss / len(train_loader))
        train_accuracies.append(train_acc)

        model.eval()
        val_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, labels in val_loader:
                data, labels = data.to(device), labels.to(device)
                outputs = model(data)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        val_acc = correct / total
        val_losses.append(val_loss / len(val_loader))
        val_accuracies.append(val_acc)

        print(f'Epoch: {epoch + 1}, Train Loss: {train_loss / len(train_loader):.4f}, '
              f'Train Acc: {train_acc:.4f}, Val Loss: {val_loss / len(val_loader):.4f}, '
              f'Val Acc: {val_acc:.4f}')

        # 保存验证集上表现最好的模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"Best model saved with Val Acc: {best_val_acc:.4f}")

    return train_losses, train_accuracies, val_losses, val_accuracies

def smooth_curve(points, factor=0.6):
    smoothed_points = []
    for point in points:
        if smoothed_points:
            previous = smoothed_points[-1]
            smoothed_points.append(previous * factor + point * (1 - factor))
        else:
            smoothed_points.append(point)
    return smoothed_points

# 参数设置
channels = 21 # 通道数
feature_dims = 4 # 通道特征维度21个3d坐标+1个归一化后表面积
time_frames = 30
num_classes = 6
epochs = 15       # 8
batch_size = 256    #128


# 数据文件
feature_files = [
    'D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_CQY/fea_rh_3d&MianJi_DuoWei.npy',
    'D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_HHB/fea_rh_3d&MianJi_DuoWei.npy',
    'D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_HJH/fea_rh_3d&MianJi_DuoWei.npy',
    'D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_HY/fea_rh_3d&MianJi_DuoWei.npy',
    'D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_HYA/fea_rh_3d&MianJi_DuoWei.npy',
    'D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_LPY/fea_rh_3d&MianJi_DuoWei.npy',
    'D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_TZY/fea_rh_3d&MianJi_DuoWei.npy',
    'D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_WJH/fea_rh_3d&MianJi_DuoWei.npy',
    'D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_YYD/fea_rh_3d&MianJi_DuoWei.npy',
    'D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_ZH/fea_rh_3d&MianJi_DuoWei.npy',
]
label_files = [
    'D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_CQY/label_rh_3d&MianJi_DuoWei.npy',
    'D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_HHB/label_rh_3d&MianJi_DuoWei.npy',
    'D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_HJH/label_rh_3d&MianJi_DuoWei.npy',
    'D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_HY/label_rh_3d&MianJi_DuoWei.npy',
    'D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_HYA/label_rh_3d&MianJi_DuoWei.npy',
    'D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_LPY/label_rh_3d&MianJi_DuoWei.npy',
    'D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_TZY/label_rh_3d&MianJi_DuoWei.npy',
    'D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_WJH/label_rh_3d&MianJi_DuoWei.npy',
    'D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_YYD/label_rh_3d&MianJi_DuoWei.npy',
    'D:/MEDIAPIPE(USA)/DATA(DanDu)/MP_Data_2025_ZH/label_rh_3d&MianJi_DuoWei.npy',

]

# 保存路径
save_dir = 'D:/MEDIAPIPE(USA)/Transformer/T(712)/Best_Model'
os.makedirs(save_dir, exist_ok=True)

# 数据集和数据加载器
dataset = CustomDataset(input_fea=feature_files, input_label=label_files)
data, labels = dataset.data.numpy(), dataset.labels.numpy()


# 检查数据集中每个类别的样本数量
labels_counter = Counter(labels)
print("每个类别的样本数量:")
for label, count in labels_counter.items():
    print(f"类别 {label}: {count} 个样本")

# 检查是否有类别样本少于2个的情况
min_samples_per_class = 2
if any(count < min_samples_per_class for count in labels_counter.values()):
    raise ValueError(f"某些类别的样本少于 {min_samples_per_class} 个，无法进行分层抽样。")


# 使用 StratifiedShuffleSplit 划分数据集为训练集（70%）、验证集（10%）和测试集（20%）
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
train_idx, temp_idx = next(sss.split(data, labels))

train_data = data[train_idx]
train_labels = labels[train_idx]
temp_data = data[temp_idx]
temp_labels = labels[temp_idx]

sss = StratifiedShuffleSplit(n_splits=1, test_size=0.6667, random_state=42)
val_idx, test_idx = next(sss.split(temp_data, temp_labels))

val_data = temp_data[val_idx]
val_labels = temp_labels[val_idx]
test_data = temp_data[test_idx]
test_labels = temp_labels[test_idx]

def print_label_counts(data, labels, name):
    label_counts = Counter(labels)
    print(f"{name} 数据集中每个类别的实际样本数量: {dict(label_counts)}")

print_label_counts(train_data, train_labels, '训练集')
print_label_counts(val_data, val_labels, '验证集')
print_label_counts(test_data, test_labels, '测试集')


train_dataset = torch.utils.data.TensorDataset(torch.tensor(train_data, dtype=torch.float32), torch.tensor(train_labels, dtype=torch.long))
val_dataset = torch.utils.data.TensorDataset(torch.tensor(val_data, dtype=torch.float32), torch.tensor(val_labels, dtype=torch.long))
test_dataset = torch.utils.data.TensorDataset(torch.tensor(test_data, dtype=torch.float32), torch.tensor(test_labels, dtype=torch.long))

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 模型、损失函数和优化器
model = TimeSeriesTransformer(input_dim=channels * feature_dims, num_classes=num_classes)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.005)

# 训练模型
train_losses, train_accuracies, val_losses, val_accuracies = train(model, criterion, optimizer, train_loader, val_loader, epochs, num_classes, save_dir)

# 平滑损失和准确率曲线
smoothed_train_losses = smooth_curve(train_losses)
smoothed_val_losses = smooth_curve(val_losses)
smoothed_train_accuracies = smooth_curve(train_accuracies)
smoothed_val_accuracies = smooth_curve(val_accuracies)

# 绘制平滑后的训练和验证过程中损失和准确率的变化图并保存
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(range(1, epochs + 1), smoothed_train_losses, label='Train Loss')
plt.plot(range(1, epochs + 1), smoothed_val_losses, label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Train and Validation Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(range(1, epochs + 1), smoothed_train_accuracies, label='Train Accuracy')
plt.plot(range(1, epochs + 1), smoothed_val_accuracies, label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Train and Validation Accuracy')
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'rh_3d&MianJi.png'))
plt.show()

# 测试模型并打印每个类别的准确率和整体准确率
# 加载最佳模型
best_model_path = os.path.join(save_dir, "bm_rh_3d&MianJi.pth")
model.load_state_dict(torch.load(best_model_path))
model.eval()

class_correct = np.zeros(num_classes)
class_total = np.zeros(num_classes)
correct = 0
total = 0

# 用于记录预测错误的全局索引
incorrect_indices_global = []

# 创建 DataLoader 时，传递全局索引
test_dataset_with_indices = torch.utils.data.TensorDataset(
    torch.tensor(test_data, dtype=torch.float32),
    torch.tensor(test_labels, dtype=torch.long),
    torch.arange(len(test_data))  # 生成全局索引的张量
)
test_loader = DataLoader(test_dataset_with_indices, batch_size=batch_size, shuffle=False)

with torch.no_grad():
    for data, labels, global_indices in test_loader:  # 现在 global_indices 就是全局索引
        data, labels = data.to(device), labels.to(device)
        outputs = model(data)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        c = (predicted == labels)  # 生成布尔张量，表示预测是否正确

        for i in range(len(labels)):
            label = labels[i].item()  # 获取label的标量值
            if predicted[i] != labels[i]:  # 如果预测错误，记录全局索引
                incorrect_indices_global.append(global_indices[i].item())  # 将索引转换为Python整数

            if isinstance(c, torch.Tensor) and c.dim() == 0:  # 如果c是0维张量（标量）
                class_correct[label] += c.item()
            else:  # 如果c是一维张量
                class_correct[label] += c[i].item()
            class_total[label] += 1

# 打印测试集中预测错误的全局实例索引
print("测试集中预测错误的实例在原始数据集中的全局索引:")
print(incorrect_indices_global)

# 打印并保存测试集结果
test_accuracy_file = os.path.join(save_dir, "rh_3d&MianJi.txt")
with open(test_accuracy_file, 'w') as f:
    print("测试集每个类别的准确率:", file=f)
    for i in range(num_classes):
        if class_total[i] > 0:
            accuracy = class_correct[i] / class_total[i]
            print(f'类别 {i}: {accuracy:.4f}', file=f)
        else:
            print(f'类别 {i}: N/A (无样本)', file=f)

    overall_accuracy = correct / total
    print(f'整体准确率: {overall_accuracy:.4f}', file=f)

print("测试集每个类别的准确率:")
for i in range(num_classes):
    if class_total[i] > 0:
        accuracy = class_correct[i] / class_total[i]
        print(f'类别 {i}: {accuracy:.4f}')
    else:
        print(f'类别 {i}: N/A (无样本)')
print(f'整体准确率: {overall_accuracy:.4f}')


import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置字体为SimHei
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

