import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
import timm
from torch.cuda.amp import autocast, GradScaler
import pandas as pd
from PIL import Image
import os
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import StratifiedKFold
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from torch.optim import Adam
warnings.filterwarnings('ignore')
# 在文件开头导入部分添加
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows系统常用字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
rcParams['font.size'] = 12  # 设置字体大小
# 设置随机种子确保可重复性
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(42)

# 设备配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# 高级数据增强和预处理
def get_train_transform():
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1), ratio=(0.3, 3.3))
    ])

def get_val_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

# 自定义数据集类
class BrainTumorDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.annotations = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform
        self.class_weights = self._calculate_class_weights()
        
    def _calculate_class_weights(self):
        labels = self.annotations.iloc[:, 1].values
        class_counts = np.bincount(labels)
        total = len(labels)
        weights = [total / (len(class_counts) * count) for count in class_counts]
        return torch.tensor(weights, dtype=torch.float32)
        
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        img_name = os.path.join(self.root_dir, self.annotations.iloc[idx, 0])
        image = Image.open(img_name).convert('RGB')
        label = self.annotations.iloc[idx, 1]
        
        if self.transform:
            image = self.transform(image)
            
        return image, torch.tensor(label, dtype=torch.long)

# 高级模型架构 -EfficientNetB4
class AdvancedBrainTumorModel(nn.Module):
    def __init__(self, num_classes=2, model_name='tf_efficientnet_b4', pretrained=True):
        super(AdvancedBrainTumorModel, self).__init__()
        self.base_model = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        
        # 特征维度
        in_features = self.base_model.num_features
        
        # 高级分类头
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
        
        # 梯度检查点（节省内存）
        self.base_model.set_grad_checkpointing()
        
    def forward(self, x):
        features = self.base_model(x)
        return self.classifier(features)

# Focal Loss for imbalanced datasets
class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        BCE_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-BCE_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * BCE_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# Label Smoothing
class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
        
    def forward(self, x, target):
        log_probs = torch.nn.functional.log_softmax(x, dim=-1)
        nll_loss = -log_probs.gather(dim=-1, index=target.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -log_probs.mean(dim=-1)
        loss = (1 - self.smoothing) * nll_loss + self.smoothing * smooth_loss
        return loss.mean()

# 训练函数 with mixed precision
def train_epoch(model, loader, criterion, optimizer, scheduler, scaler, device):
    model.train()
    running_loss = 0.0
    running_corrects = 0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(loader, desc='Training')
    for inputs, labels in pbar:
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        with autocast():
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels.data)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        pbar.set_postfix({'Loss': loss.item()})
    
    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = running_corrects.double() / len(loader.dataset)
    
    return epoch_loss, epoch_acc, all_preds, all_labels

# 验证函数
def validate_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        pbar = tqdm(loader, desc='Validation')
        for inputs, labels in pbar:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            pbar.set_postfix({'Loss': loss.item()})
    
    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = running_corrects.double() / len(loader.dataset)
    
    return epoch_loss, epoch_acc, all_preds, all_labels, all_probs

# 训练流程
# 在AdvancedBrainTumorModel类后添加FocalLoss实现
class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, inputs, targets):
        BCE_loss = nn.functional.binary_cross_entropy_with_logits(inputs, targets.float(), reduction='none')
        pt = torch.exp(-BCE_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * BCE_loss
        return focal_loss.mean()

# 在train_model函数中添加改进措施
def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=100, patience=15):
    # 初始化记录变量
    train_losses = []
    val_losses = []
    val_accuracies = []
    val_recalls = []
    val_precisions = []
    val_f1_scores = []
    
    # 初始化最佳指标
    best_acc = 0.0
    best_recall = 0.0
    best_precision = 0.0
    best_f1 = 0.0
    best_model_wts = None
    counter = 0
    
    # 使用多分类FocalLoss替代BinaryFocalLoss
    criterion = FocalLoss(alpha=0.5, gamma=3.0)
    
    # 修改类别权重计算方式 - 使用数据集的class_weights属性
    class_weights = train_loader.dataset.class_weights.to(device)
    
    scaler = GradScaler()
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)
        
        # 训练
        train_loss, train_acc, train_preds, train_labels = train_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler, device
        )
        
        # 验证
        val_loss, val_acc, val_preds, val_labels, val_probs = validate_epoch(
            model, val_loader, criterion, device
        )
        
        # 计算指标
        val_recall = recall_score(val_labels, val_preds, zero_division=0)
        val_precision = precision_score(val_labels, val_preds, zero_division=0)
        val_f1 = f1_score(val_labels, val_preds, zero_division=0)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc.cpu().numpy())
        val_recalls.append(val_recall)
        val_precisions.append(val_precision)
        val_f1_scores.append(val_f1)
        
        print(f'Train Loss: {train_loss:.4f} Acc: {train_acc:.4f}')
        print(f'Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}')
        print(f'Val Recall: {val_recall:.4f} Precision: {val_precision:.4f} F1: {val_f1:.4f}')
        
        # 学习率调度
        if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_acc)
        else:
            scheduler.step()
        
        # 早停和保存最佳模型
        current_score = val_acc + val_recall + val_precision
        best_score = best_acc + best_recall + best_precision
        
        if current_score > best_score and val_recall >= 0.85 and val_precision >= 0.85:
            best_acc = val_acc
            best_recall = val_recall
            best_precision = val_precision
            best_f1 = val_f1
            best_model_wts = model.state_dict().copy()
            counter = 0
            torch.save(model.state_dict(), f'best_model_epoch_{epoch+1}.pth')
            print('✅ 最佳模型已保存!')
        else:
            counter += 1
        
        if counter >= patience:
            print(f'⏹️  早停触发，在 epoch {epoch+1}')
            break
    
    # 加载最佳模型
    if best_model_wts is not None:
        model.load_state_dict(best_model_wts)
    
    # 绘制训练曲线
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(2, 2, 2)
    plt.plot(val_accuracies, label='Accuracy')
    plt.plot(val_recalls, label='Recall')
    plt.plot(val_precisions, label='Precision')
    plt.plot(val_f1_scores, label='F1 Score')
    plt.title('Validation Metrics')
    plt.xlabel('Epochs')
    plt.ylabel('Score')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_metrics.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return model, best_acc.item(), best_recall, best_precision, best_f1  # 确保返回的是Python原生类型

# 测试和详细分析
def comprehensive_test(model, test_loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    all_features = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="Testing"):
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    # 详细指标计算
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    # 分类报告
    print("=" * 60)
    print("详细分类报告:")
    print("=" * 60)
    print(classification_report(all_labels, all_preds, 
                               target_names=['No Tumor', 'Tumor'],
                               digits=4))
    
    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Tumor', 'Tumor'],
                yticklabels=['No Tumor', 'Tumor'])
    plt.title('Confusion Matrix\nAccuracy: {:.4f} | Recall: {:.4f} | Precision: {:.4f}'.format(
        accuracy, recall, precision), fontsize=14)
    plt.ylabel('真实标签', fontsize=12)
    plt.xlabel('预测标签', fontsize=12)
    plt.savefig('detailed_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 概率分布分析
    tumor_probs = [prob[1] for prob, label in zip(all_probs, all_labels) if label == 1]
    no_tumor_probs = [prob[1] for prob, label in zip(all_probs, all_labels) if label == 0]
    
    plt.figure(figsize=(12, 6))
    plt.hist(no_tumor_probs, alpha=0.7, bins=30, label='No Tumor', color='green')
    plt.hist(tumor_probs, alpha=0.7, bins=30, label='Tumor', color='red')
    plt.title('预测概率分布')
    plt.xlabel('肿瘤预测概率')
    plt.ylabel('样本数量')
    plt.legend()
    plt.savefig('probability_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return accuracy, precision, recall, f1, all_probs

# 主训练流程
def main_training(csv_file, root_dir):
    # 加载完整数据集
    full_dataset = BrainTumorDataset(csv_file, root_dir, transform=get_train_transform())
    
    # 获取类别权重
    class_weights = full_dataset.class_weights.to(device)
    
    # 直接使用完整数据集作为训练集
    train_dataset = full_dataset
    
    # 加载验证集
    val_csv_file = r'D:\脑瘤检测\src\dataset\val_list.csv'  # 验证集CSV路径
    val_root_dir = r'D:\脑瘤检测\src\dataset\val'        # 验证集图像路径
    val_dataset = BrainTumorDataset(val_csv_file, val_root_dir, transform=get_val_transform())
    
    # 创建自定义Subset类以保留class_weights
    class WeightedSubset(torch.utils.data.Subset):
        def __init__(self, dataset, indices):
            super().__init__(dataset, indices)
            self.class_weights = dataset.class_weights
            
    # 修改这两行，移除对train_dataset.indices的错误引用
    train_loader = DataLoader(
        train_dataset, batch_size=16, shuffle=True,
        num_workers=4, pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=16, shuffle=False,
        num_workers=4, pin_memory=True
    )
    
    # 初始化模型
    model = AdvancedBrainTumorModel(num_classes=2).to(device)
    
    # 使用Focal Loss (调整参数提高召回率和精准度)
    criterion = FocalLoss(alpha=0.75, gamma=2.5)  # 提高alpha增加对少数类的关注
    
    # 优化器和调度器
    optimizer = optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)  # 提高学习率
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    
    # 训练
    trained_model, acc, recall, precision, f1 = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        num_epochs=100, patience=15
    )
    
    # 打印最终指标
    print("\n最终训练结果:")
    print(f"准确率: {acc:.4f}")
    print(f"召回率: {recall:.4f}") 
    print(f"精确率: {precision:.4f}")
    print(f"F1分数: {f1:.4f}")
    
    # 保存模型
    torch.save(trained_model.state_dict(), 'best_model.pth')
    
    return trained_model

if __name__ == '__main__':
    # 配置参数 - 修正为实际数据路径
    csv_file = r'D:\脑瘤检测\src\dataset\train_list.csv'  # 确保路径与CSV文件实际位置一致
    root_dir = r'D:\脑瘤检测\src\dataset\train'          # 确保路径与图像文件夹实际位置一致
    
    # 添加路径检查
    if not os.path.exists(csv_file):
        raise FileNotFoundError(f"CSV文件不存在: {csv_file}")
    if not os.path.exists(root_dir):
        raise FileNotFoundError(f"图像文件夹不存在: {root_dir}")
    
    print("开始脑肿瘤检测模型训练...")
    print(f"数据路径: {root_dir}")
    print(f"CSV文件: {csv_file}")
    
    # 训练模型
    model = main_training(csv_file, root_dir)
    
    # 最终评估
    final_dataset = BrainTumorDataset(csv_file, root_dir, transform=get_val_transform())
    final_loader = DataLoader(final_dataset, batch_size=16, shuffle=False, num_workers=4)
    
    # 测试模型
    accuracy, precision, recall, f1, probs = comprehensive_test(model, final_loader, device)
    
    # 检查是否满足要求
    if recall >= 0.9 and precision >= 0.9:
        print("🎉 模型成功满足要求: 召回率和精确率均高于90%")
        print(f"📊 最终性能 - 召回率: {recall:.4f}, 精确率: {precision:.4f}")
    else:
        print("⚠️  模型未完全满足要求")
        print(f"📊 当前性能 - 召回率: {recall:.4f}, 精确率: {precision:.4f}")
        print("建议: 尝试增加数据增强、调整类别权重或使用更多数据")
