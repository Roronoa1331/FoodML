"""
Simple CNN Training Script for Food-11 Classification
This script implements a standard CNN architecture for comparison with MobileNet v1.
Updated: GPU-ready, mixed precision, and DataLoader improvements.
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

# Choose device dynamically (GPU if available, else CPU)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Performance tweaks
torch.backends.cudnn.benchmark = True  # enable cuDNN autotuner when input sizes are fixed

# ========================== Dataset ==========================
class FoodDataset(torch.utils.data.Dataset):
    """Custom Dataset for Food-11 classification task."""
    
    def __init__(self, folder_name, transform=None):
        self.transform = transform
        self.data = []
        self.label = []
        
        # Iterate through all class folders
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

# Transform for validation/testing (no augmentation)
test_transform = transforms.Compose([
    transforms.Resize(144),
    transforms.CenterCrop(128),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def get_dataloader(mode='training', batch_size=32):
    """Create dataloader for specified mode (training/validation/evaluation)."""
    assert mode in ['training', 'validation', 'evaluation']
    
    transform = train_transform if mode == 'training' else test_transform
    dataset = FoodDataset(os.path.join(DATA_DIR, mode), transform=transform)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(mode == 'training'),
        num_workers=2,       # adjust based on your CPU cores (Windows: safe small number)
        pin_memory=True      # speeds up transfer to CUDA
    )
    return dataloader


# ========================== Model ==========================
class SimpleCNN(nn.Module):
    """
    A simple CNN classifier with standard convolution layers.
    Architecture: 5 conv blocks + 3 FC layers
    Input: 3x128x128 image
    Output: 11 class probabilities
    """
    
    def __init__(self):
        super(SimpleCNN, self).__init__()
        
        # Convolutional layers
        # Input: [3, 128, 128] -> Output: [512, 4, 4]
        self.cnn = nn.Sequential(
            # Block 1: [3, 128, 128] -> [64, 64, 64]
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 2: [64, 64, 64] -> [128, 32, 32]
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 3: [128, 32, 32] -> [256, 16, 16]
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 4: [256, 16, 16] -> [512, 8, 8]
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 5: [512, 8, 8] -> [512, 4, 4]
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(512 * 4 * 4, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, NUM_CLASSES)
        )
    
    def forward(self, x):
        x = self.cnn(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.fc(x)
        return x


# ========================== Training Functions ==========================
def count_parameters(model):
    """Count the total number of trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_epoch(model, dataloader, criterion, optimizer, scaler=None):
    """Train the model for one epoch. Uses mixed precision if scaler is provided."""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in dataloader:
        # move to device; use non_blocking for pinned memory
        images = images.to(DEVICE, non_blocking=True)
        labels = torch.LongTensor(labels).to(DEVICE, non_blocking=True)

        optimizer.zero_grad()

        # Mixed precision forward/backward when scaler provided
        if scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total_correct += predicted.eq(labels).sum().item()
        total_samples += images.size(0)

    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    accuracy = total_correct / total_samples if total_samples > 0 else 0.0
    return avg_loss, accuracy


def evaluate(model, dataloader, criterion):
    """Evaluate the model on validation/test set."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(DEVICE, non_blocking=True)
            labels = torch.LongTensor(labels).to(DEVICE, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total_correct += predicted.eq(labels).sum().item()
            total_samples += images.size(0)

    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    accuracy = total_correct / total_samples if total_samples > 0 else 0.0
    return avg_loss, accuracy


# ========================== Main ==========================
def main():
    print(f"Using device: {DEVICE} (torch {torch.__version__}, cuda: {torch.version.cuda})")

    # Create dataloaders
    print("Loading data...")
    train_loader = get_dataloader('training', BATCH_SIZE)
    val_loader = get_dataloader('validation', BATCH_SIZE)
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")

    # Initialize model
    model = SimpleCNN().to(DEVICE)
    print(f"\nModel: SimpleCNN")
    print(f"Total parameters: {count_parameters(model):,}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Use mixed precision (recommended on modern GPUs). If you want to disable, set scaler=None.
    scaler = torch.cuda.amp.GradScaler() if DEVICE.type == 'cuda' else None

    # Training loop
    best_val_acc = 0.0
    print("\nStarting training...")
    print("-" * 70)

    for epoch in range(NUM_EPOCHS):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler=scaler)
        val_loss, val_acc = evaluate(model, val_loader, criterion)

        epoch_time = time.time() - start_time

        print(f"Epoch [{epoch+1:02d}/{NUM_EPOCHS}] "
              f"Time: {epoch_time:.1f}s | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        # Save best model (map to CPU-saved checkpoint is fine; map_location on load)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'simple_cnn_best.pth')
            print(f"  -> New best model saved! (Val Acc: {val_acc:.4f})")

    print("-" * 70)
    print(f"Training complete! Best validation accuracy: {best_val_acc:.4f}")

    # Final evaluation
    print("\nLoading best model for final evaluation...")
    # load with map_location to ensure compatibility if device changes
    map_loc = DEVICE
    model.load_state_dict(torch.load('simple_cnn_best.pth', map_location=map_loc))
    model.to(DEVICE)
    eval_loader = get_dataloader('evaluation', BATCH_SIZE)
    _, eval_acc = evaluate(model, eval_loader, criterion)
    print(f"Evaluation Accuracy: {eval_acc:.4f}")


if __name__ == '__main__':
    main()
