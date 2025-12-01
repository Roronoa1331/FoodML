"""
MobileNet v1 Training Script for Food-11 Classification
This script implements a lightweight MobileNet v1 architecture using depthwise 
separable convolutions for comparison with standard CNN.
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from glob import glob
from PIL import Image
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# ========================== Configuration ==========================
BATCH_SIZE = 32
NUM_EPOCHS = 30
LEARNING_RATE = 1e-3
DATA_DIR = './food-11'
NUM_CLASSES = 11
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ========================== Dataset ==========================
class FoodDataset(torch.utils.data.Dataset):
    """Custom Dataset for Food-11 classification task."""
    
    def __init__(self, folder_name, transform=None):
        self.transform = transform
        self.data = []
        self.label = []
        
        class_folders = sorted(os.listdir(folder_name))
        for class_idx, class_name in enumerate(class_folders):
            class_path = os.path.join(folder_name, class_name)
            if not os.path.isdir(class_path):
                continue
            
            for img_path in sorted(glob(os.path.join(class_path, '*.jpg'))):
                image = Image.open(img_path).convert('RGB')
                self.data.append(image)
                self.label.append(class_idx)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        image = self.data[idx]
        if self.transform:
            image = self.transform(image)
        return image, self.label[idx]


# Data augmentation for training
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(128),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Transform for validation/testing
test_transform = transforms.Compose([
    transforms.Resize(144),
    transforms.CenterCrop(128),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def get_dataloader(mode='training', batch_size=32):
    """Create dataloader for specified mode."""
    assert mode in ['training', 'validation', 'evaluation']
    
    transform = train_transform if mode == 'training' else test_transform
    dataset = FoodDataset(os.path.join(DATA_DIR, mode), transform=transform)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(mode == 'training'),
        num_workers=2,
        pin_memory=True
    )
    return dataloader


# ========================== Model ==========================
class DepthwiseSeparableConv(nn.Module):
    """
    Depthwise Separable Convolution Block (MobileNet v1 style).
    Consists of:
    1. Depthwise Conv: applies a single filter per input channel
    2. Pointwise Conv: 1x1 convolution to combine depthwise outputs
    
    This reduces parameters from (K*K*C_in*C_out) to (K*K*C_in + C_in*C_out)
    """
    
    def __init__(self, in_channels, out_channels, stride=1):
        super(DepthwiseSeparableConv, self).__init__()
        
        self.depthwise = nn.Sequential(
            # Depthwise convolution: groups=in_channels means each channel has its own filter
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, 
                      padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU6(inplace=True),  # ReLU6 is used in MobileNet for better quantization
        )
        
        self.pointwise = nn.Sequential(
            # Pointwise convolution: 1x1 conv to mix channel information
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            # No ReLU after pointwise (empirically works better)
        )
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class MobileNetV1(nn.Module):
    """
    MobileNet v1 style architecture for Food-11 classification.
    Uses depthwise separable convolutions to significantly reduce parameters
    while maintaining competitive accuracy.
    
    Comparison with standard CNN:
    - Standard Conv: in_ch * out_ch * K * K parameters
    - Depthwise Separable: in_ch * K * K + in_ch * out_ch parameters
    - Reduction ratio: K*K / (K*K + out_ch) ≈ 8-9x for 3x3 kernels
    """
    
    def __init__(self, base_channels=16, width_mult=1.0):
        super(MobileNetV1, self).__init__()
        
        # Channel multiplier for each layer
        multiplier = [1, 2, 4, 8, 16, 16, 16, 16]
        channels = [int(base_channels * m * width_mult) for m in multiplier]
        
        self.features = nn.Sequential(
            # Initial standard convolution (not separable)
            # Input: [3, 128, 128] -> [base, 64, 64]
            nn.Conv2d(3, channels[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Depthwise separable blocks with progressive channel expansion
            # Block 1: [base, 64, 64] -> [base*2, 32, 32]
            DepthwiseSeparableConv(channels[0], channels[1]),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2: [base*2, 32, 32] -> [base*4, 16, 16]
            DepthwiseSeparableConv(channels[1], channels[2]),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3: [base*4, 16, 16] -> [base*8, 8, 8]
            DepthwiseSeparableConv(channels[2], channels[3]),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 4-7: [base*8, 8, 8] -> [base*16, 8, 8]
            DepthwiseSeparableConv(channels[3], channels[4]),
            DepthwiseSeparableConv(channels[4], channels[5]),
            DepthwiseSeparableConv(channels[5], channels[6]),
            DepthwiseSeparableConv(channels[6], channels[7]),

            # Global Average Pooling: [base*16, 8, 8] -> [base*16, 1, 1]
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        # Classifier
        self.classifier = nn.Linear(channels[7], NUM_CLASSES)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# ========================== Training Functions ==========================
def count_parameters(model):
    """Count the total number of trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_epoch(model, dataloader, criterion, optimizer):
    """Train the model for one epoch."""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in dataloader:
        images, labels = images.to(DEVICE), torch.LongTensor(labels).to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total_correct += predicted.eq(labels).sum().item()
        total_samples += images.size(0)

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return avg_loss, accuracy


def evaluate(model, dataloader, criterion):
    """Evaluate the model on validation/test set."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(DEVICE), torch.LongTensor(labels).to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total_correct += predicted.eq(labels).sum().item()
            total_samples += images.size(0)

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return avg_loss, accuracy


# ========================== Main ==========================
def main():
    print(f"Using device: {DEVICE}")

    # Create dataloaders
    print("Loading data...")
    train_loader = get_dataloader('training', BATCH_SIZE)
    val_loader = get_dataloader('validation', BATCH_SIZE)
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")

    # Initialize model
    model = MobileNetV1(base_channels=16).to(DEVICE)
    print(f"\nModel: MobileNet v1")
    print(f"Total parameters: {count_parameters(model):,}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training loop
    best_val_acc = 0.0
    print("\nStarting training...")
    print("-" * 70)

    for epoch in range(NUM_EPOCHS):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = evaluate(model, val_loader, criterion)

        epoch_time = time.time() - start_time

        print(f"Epoch [{epoch+1:02d}/{NUM_EPOCHS}] "
              f"Time: {epoch_time:.1f}s | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'mobilenet_v1_best.pth')
            print(f"  -> New best model saved! (Val Acc: {val_acc:.4f})")

    print("-" * 70)
    print(f"Training complete! Best validation accuracy: {best_val_acc:.4f}")

    # Final evaluation
    print("\nLoading best model for final evaluation...")
    model.load_state_dict(torch.load('mobilenet_v1_best.pth'))
    eval_loader = get_dataloader('evaluation', BATCH_SIZE)
    _, eval_acc = evaluate(model, eval_loader, criterion)
    print(f"Evaluation Accuracy: {eval_acc:.4f}")


if __name__ == '__main__':
    main()

