import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.models import MobileNet_V2_Weights
import numpy as np

# 设置设备
device = torch.device("cpu" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")



# 1. 数据预处理
def create_dataloaders(data_path, batch_size=32):
    # 训练集的数据增强和预处理
    # 注意：PyTorch 的 Normalize 通常放在 ToTensor 之后，因为 ToTensor 会将 [0,255] 转为 [0.0,1.0]
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),  # ToTensor 会自动进行 Rescale (除以255)
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 验证集的预处理
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 加载数据集 (假设数据结构为 data_dir/train/ 和 data_dir/val/)
    train_dataset = datasets.ImageFolder(root=os.path.join(data_path, 'train'),
                                         transform=train_transform)
    val_dataset = datasets.ImageFolder(root=os.path.join(data_path, 'test'),
                                       transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        drop_last=True
    )

    return train_loader, val_loader


data_dir = "/data/myProjects/myDatasets/flower_photos"
train_loader, val_loader = create_dataloaders(data_dir, batch_size=32)


def create_model(num_classes=5, pretrained=True):
    # 加载官方在 ImageNet 上预训练的 MobileNetV2 权重
    weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v2(weights=weights)

    # 修改最后的分类器 (Classifier)
    # MobileNetV2 的最后是一个包含 Dropout 和 Linear 的 Sequential
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(in_features, num_classes)
    )

    # 如果使用预训练权重，我们需要剔除原分类器的参数，避免加载时报 shape 不匹配的错误
    # 注意：在 PyTorch 中，如果我们指定了 weights，模型会自动加载匹配的层。
    # 但是对于不匹配的层（如最后的 Linear），load_state_dict 默认会报错。
    # 我们可以通过 strict=False 来忽略不匹配的层，或者手动过滤。
    # 这里为了演示与 MindSpore 逻辑一致，我们手动过滤（虽然设置 weights 参数后内部已经处理了，但为了逻辑对齐）：

    # 如果你是在加载本地的 .pth 文件且需要过滤，可以参考以下逻辑：
    # if pretrained and os.path.exists(local_ckpt_path):
    #     state_dict = torch.load(local_ckpt_path)
    #     model_dict = model.state_dict()
    #     filtered_dict = {k: v for k, v in state_dict.items() if not k.startswith('classifier')}
    #     model_dict.update(filtered_dict)
    #     model.load_state_dict(model_dict)

    return model


model = create_model(num_classes=5, pretrained=True)
model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999))  # PyTorch Adam 默认有动量(类似betas)


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)

        # 梯度清零
        optimizer.zero_grad()

        # 前向传播
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # 反向传播
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(dataloader)


def validate(model, dataloader, criterion, device):
    model.eval()
    val_loss = 0.0
    corrects = 0
    total_samples = 0

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            corrects += torch.sum(preds == labels.data)
            total_samples += inputs.size(0)

    avg_loss = val_loss / total_samples
    accuracy = corrects.double() / total_samples
    return avg_loss, accuracy.item()


def save_checkpoint(model, optimizer, epoch, output_dir, filename="checkpoint.pth"):
    os.makedirs(output_dir, exist_ok=True)
    state = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': val_loss,  # 如果需要保存最佳 loss
    }
    torch.save(state, os.path.join(output_dir, filename))
    print(f"Model saved at epoch {epoch}")


def load_checkpoint(model, optimizer, ckpt_path):
    if os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
        return start_epoch
    return 0


print("========== 开始 PyTorch 训练循环 ==========")
num_epochs = 100
output_dir = "./checkpoints_torch"
best_acc = 0.0
start_epoch = 0

# start_epoch = load_checkpoint(model, optimizer, "checkpoints_torch/checkpoint.pth")

for epoch in range(start_epoch, num_epochs):
    # 训练
    train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)

    # 验证
    val_loss, val_acc = validate(model, val_loader, criterion, device)

    # 打印日志
    print(f"Epoch: {epoch + 1}/{num_epochs}, "
          f"Train Loss: {train_loss:.4f}, "
          f"Val Loss: {val_loss:.4f}, "
          f"Val Acc: {val_acc:.4f}")

    # 保存最佳模型 (模拟 MindSpore 代码逻辑)
    if val_acc > best_acc:
        best_acc = val_acc
        save_checkpoint(model, optimizer, epoch, output_dir, filename=f"best_checkpoint_epoch_{epoch + 1}.pth")

print(f"========== 训练完成，最佳准确率: {best_acc:.4f} ==========")