"""
Network Pruning Experiment for Food-11 Classification

=============================================================================
NETWORK PRUNING OVERVIEW
=============================================================================

Network Pruning is a model compression technique that removes redundant or
less important neurons/weights from a trained neural network to reduce its
size and computational cost while maintaining accuracy.

This script loads PRE-TRAINED models (SimpleCNN and MobileNet) and applies
pruning to compare their compressibility.

Types of Pruning:
-----------------
1. WEIGHT PRUNING: Remove individual weights (creates sparse matrices)
   - Pros: Fine-grained control
   - Cons: Sparse matrices don't speed up computation without special hardware

2. NEURON PRUNING (used here): Remove entire neurons/channels
   - Pros: Actually reduces matrix dimensions → real speedup
   - Cons: Coarser granularity

How to Determine Neuron Importance?
-----------------------------------
We use the "Network Slimming" method (ICCV 2017):
- Use BatchNorm's learnable scale factor (gamma, γ) as importance metric
- BatchNorm formula: y = γ * (x - μ) / σ + β
- Intuition: If γ ≈ 0, the neuron's output is scaled to near-zero → not important

Pruning Process (using pre-trained models):
-------------------------------------------
1. Load pre-trained SimpleCNN and MobileNet models
2. Rank neurons by their BatchNorm γ values
3. Remove neurons with smallest γ values
4. Fine-tune the pruned model to recover accuracy
5. Repeat steps 2-4 iteratively for gradual pruning
6. Compare pruning effectiveness between architectures

Why Does Pruning Work?
----------------------
1. The Lottery Ticket Hypothesis: Dense networks contain sparse subnetworks
   that can match the full network's performance
2. Redundancy: Over-parameterized networks have many redundant neurons
3. Not all neurons contribute equally to the final prediction

Implementation Details:
-----------------------
When pruning a neuron in layer i, we must also prune:
- The corresponding row in the weight matrix of layer i
- The corresponding column in the weight matrix of layer i+1
- The corresponding BatchNorm parameters (γ, β, running_mean, running_var)

Reference: "Learning Efficient Convolutional Networks through Network Slimming"
           (Liu et al., ICCV 2017)
=============================================================================
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from glob import glob
from PIL import Image
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# ========================== Configuration ==========================
BATCH_SIZE = 32
NUM_CLASSES = 11
DATA_DIR = './food-11'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Pruning Configuration
PRUNE_RATIO = 0.95        # Keep 95% of neurons each iteration (prune 5%)
NUM_PRUNE_ITERATIONS = 5  # Number of pruning iterations
FINETUNE_EPOCHS = 5       # Epochs to fine-tune after each pruning

# Pre-trained model paths (from train_simple_cnn.py and train_mobilenet.py)
SIMPLE_CNN_PATH = 'simple_cnn_best.pth'
MOBILENET_PATH = 'mobilenet_v1_best.pth'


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


train_transform = transforms.Compose([
    transforms.RandomResizedCrop(128),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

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
    return DataLoader(dataset, batch_size=batch_size, shuffle=(mode == 'training'),
                      num_workers=2, pin_memory=True)


# ========================== Model Definitions ==========================
# These must match the architectures in train_simple_cnn.py and train_mobilenet.py

class SimpleCNN(nn.Module):
    """
    Simple CNN classifier (matches train_simple_cnn.py architecture).
    This model uses standard convolutions and is prunable via BatchNorm γ.

    Structure (flat Sequential - matches trained model):
    - cnn.0: Conv2d, cnn.1: BatchNorm2d (γ here!), cnn.2: ReLU, cnn.3: MaxPool
    - cnn.4: Conv2d, cnn.5: BatchNorm2d (γ here!), cnn.6: ReLU, cnn.7: MaxPool
    - ... and so on

    BatchNorm indices: 1, 5, 9, 13, 17
    """
    def __init__(self, width_mult=1.0):
        super(SimpleCNN, self).__init__()
        # Channel configuration with width multiplier for pruning
        channels = [int(c * width_mult) for c in [64, 128, 256, 512, 512]]

        self.cnn = nn.Sequential(
            # Block 0: 3 -> 64 (indices 0-3)
            nn.Conv2d(3, channels[0], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 1: 64 -> 128 (indices 4-7)
            nn.Conv2d(channels[0], channels[1], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(channels[1]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2: 128 -> 256 (indices 8-11)
            nn.Conv2d(channels[1], channels[2], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(channels[2]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3: 256 -> 512 (indices 12-15)
            nn.Conv2d(channels[2], channels[3], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(channels[3]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 4: 512 -> 512 (indices 16-19)
            nn.Conv2d(channels[3], channels[4], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(channels[4]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.fc = nn.Sequential(
            nn.Linear(channels[4] * 4 * 4, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, NUM_CLASSES)
        )

    def forward(self, x):
        x = self.cnn(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class DepthwiseSeparableConv(nn.Module):
    """Depthwise Separable Convolution Block (matches train_mobilenet.py)."""
    def __init__(self, in_channels, out_channels, stride=1):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride,
                      padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU6(inplace=True),
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class MobileNetV1(nn.Module):
    """
    MobileNet v1 style network (matches train_mobilenet.py architecture).
    Uses depthwise separable convolutions - more efficient but also prunable.

    Structure for pruning (flat features Sequential):
    - features.0: Conv2d, features.1: BN, features.2: ReLU6, features.3: MaxPool
    - features.4: DepthwiseSeparableConv, features.5: MaxPool
    - features.6: DepthwiseSeparableConv, features.7: MaxPool
    - ... etc
    """
    def __init__(self, base_channels=16, width_mult=1.0):
        super(MobileNetV1, self).__init__()
        multiplier = [1, 2, 4, 8, 16, 16, 16, 16]
        self.channels = [max(1, int(base_channels * m * width_mult)) for m in multiplier]

        self.features = nn.Sequential(
            # Initial standard convolution
            nn.Conv2d(3, self.channels[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(self.channels[0]),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Depthwise separable blocks
            DepthwiseSeparableConv(self.channels[0], self.channels[1]),
            nn.MaxPool2d(kernel_size=2, stride=2),

            DepthwiseSeparableConv(self.channels[1], self.channels[2]),
            nn.MaxPool2d(kernel_size=2, stride=2),

            DepthwiseSeparableConv(self.channels[2], self.channels[3]),
            nn.MaxPool2d(kernel_size=2, stride=2),

            DepthwiseSeparableConv(self.channels[3], self.channels[4]),
            DepthwiseSeparableConv(self.channels[4], self.channels[5]),
            DepthwiseSeparableConv(self.channels[5], self.channels[6]),
            DepthwiseSeparableConv(self.channels[6], self.channels[7]),

            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(self.channels[7], NUM_CLASSES)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)





# ========================== Network Slimming (Pruning) ==========================

def network_slimming_simplecnn(old_model, new_model):
    """
    Transfer weights from a larger SimpleCNN to a smaller (pruned) SimpleCNN.

    SimpleCNN uses FLAT Sequential structure (matches trained model):
    - cnn.0: Conv2d, cnn.1: BatchNorm2d (γ!), cnn.2: ReLU, cnn.3: MaxPool
    - cnn.4: Conv2d, cnn.5: BatchNorm2d (γ!), cnn.6: ReLU, cnn.7: MaxPool
    - ... and so on

    BatchNorm indices: 1, 5, 9, 13, 17 (block * 4 + 1)
    Conv indices: 0, 4, 8, 12, 16 (block * 4)

    Pruning Strategy:
    For each conv layer, we need to prune:
    - Output channels: based on current layer's γ
    - Input channels: based on previous layer's γ (except first layer)
    """
    old_params = old_model.state_dict()
    new_params = new_model.state_dict()

    num_blocks = 5  # SimpleCNN has 5 conv blocks

    # Layer index mapping for flat structure
    # Block i: Conv at i*4, BN at i*4+1
    bn_indices = [1, 5, 9, 13, 17]  # BatchNorm layer indices
    conv_indices = [0, 4, 8, 12, 16]  # Conv layer indices

    # Step 1: Find important channels for each block based on BatchNorm γ
    selected_indices = []
    for block_idx in range(num_blocks):
        bn_idx = bn_indices[block_idx]
        gamma = old_params[f'cnn.{bn_idx}.weight']
        old_num_ch = len(gamma)
        new_num_ch = len(new_params[f'cnn.{bn_idx}.weight'])

        importance = torch.argsort(gamma, descending=True)
        selected = importance[:new_num_ch]
        selected_indices.append(selected)

        print(f"  Block {block_idx}: {old_num_ch} → {new_num_ch} channels "
              f"(pruned {old_num_ch - new_num_ch})")

    # Step 2: Transfer pruned weights
    for name, old_weight in old_params.items():
        if not name.startswith('cnn'):
            # FC layers - copy as-is for now, handle specially below
            new_params[name] = old_weight
            continue

        if old_weight.dim() == 0:
            new_params[name] = old_weight
            continue

        # Extract layer index from name (e.g., 'cnn.5.weight' -> layer 5)
        parts = name.split('.')
        layer_idx = int(parts[1])

        # Determine which block this layer belongs to
        block_idx = layer_idx // 4
        layer_type = layer_idx % 4  # 0=Conv, 1=BN, 2=ReLU, 3=MaxPool

        if block_idx >= num_blocks:
            continue

        curr_sel = selected_indices[block_idx]
        prev_sel = selected_indices[block_idx - 1] if block_idx > 0 else None

        if layer_type == 0:  # Conv2d
            if 'weight' in name:
                # Conv weight shape: (out_ch, in_ch, H, W)
                if block_idx == 0:
                    # First layer: only prune output channels
                    new_params[name] = old_weight[curr_sel]
                else:
                    # Middle layers: prune both input and output
                    new_params[name] = old_weight[curr_sel][:, prev_sel]
            elif 'bias' in name:
                new_params[name] = old_weight[curr_sel]
        elif layer_type == 1:  # BatchNorm parameters
            new_params[name] = old_weight[curr_sel]

    # Handle FC layer input (depends on last conv output channels)
    last_conv_channels = len(selected_indices[-1])
    fc_in_features = last_conv_channels * 4 * 4

    old_fc_weight = old_params['fc.0.weight']  # Shape: (1024, 512*4*4)
    old_out_ch = 512  # Original last conv output channels
    # Reshape to select correct input features
    old_fc_weight_reshaped = old_fc_weight.view(1024, old_out_ch, 4, 4)
    new_fc_weight = old_fc_weight_reshaped[:, selected_indices[-1], :, :]
    new_params['fc.0.weight'] = new_fc_weight.view(1024, -1)

    new_model.load_state_dict(new_params)
    return new_model


def network_slimming_mobilenet(old_model, new_model):
    """
    Transfer weights from a larger MobileNetV1 to a smaller (pruned) MobileNetV1.

    MobileNetV1 Block Structure:
    Block 0 (Initial Conv):
    - cnn.0.0: Conv2d (3 -> ch[0])
    - cnn.0.1: BatchNorm2d

    Blocks 1-7 (Depthwise Separable):
    - cnn.{i}.0: Depthwise Conv2d (in_ch -> in_ch, groups=in_ch)
    - cnn.{i}.1: BatchNorm2d (γ = importance!)
    - cnn.{i}.2: ReLU6
    - cnn.{i}.3: Pointwise Conv2d (in_ch -> out_ch)
    - cnn.{i}.4: MaxPool2d (optional)

    Pruning Strategy:
    - Depthwise Conv: prune based on current γ
    - Pointwise Conv: rows (out) from next γ, cols (in) from current γ
    """
    old_params = old_model.state_dict()
    new_params = new_model.state_dict()

    num_blocks = 8  # Block 0 (initial) + Blocks 1-7 (depthwise separable)

    # Step 1: Get selected indices for each block based on BatchNorm γ
    selected_indices = []
    for block_idx in range(num_blocks):
        gamma = old_params[f'cnn.{block_idx}.1.weight']
        old_num_ch = len(gamma)
        new_num_ch = len(new_params[f'cnn.{block_idx}.1.weight'])

        importance = torch.argsort(gamma, descending=True)
        selected = importance[:new_num_ch]
        selected_indices.append(selected)

        print(f"  Block {block_idx}: {old_num_ch} → {new_num_ch} channels "
              f"(pruned {old_num_ch - new_num_ch})")

    # Step 2: Transfer pruned weights
    for name, old_weight in old_params.items():
        if not name.startswith('cnn') or old_weight.dim() == 0:
            # FC layer and non-prunable params: copy directly
            new_params[name] = old_weight
            continue

        parts = name.split('.')
        block_idx = int(parts[1])
        layer_idx = int(parts[2])

        if block_idx >= num_blocks:
            continue

        curr_sel = selected_indices[block_idx]
        prev_sel = selected_indices[block_idx - 1] if block_idx > 0 else None
        next_sel = selected_indices[block_idx + 1] if block_idx < num_blocks - 1 else None

        if block_idx == 0:  # Initial conv block
            if layer_idx == 0 and 'weight' in name:
                # Initial conv: only prune output channels
                new_params[name] = old_weight[curr_sel]
            elif layer_idx == 1:
                new_params[name] = old_weight[curr_sel]
        else:  # Depthwise separable blocks
            if layer_idx == 0 and 'weight' in name:  # Depthwise conv
                new_params[name] = old_weight[prev_sel]
            elif layer_idx == 1:  # BatchNorm (uses prev_sel since it's after depthwise)
                new_params[name] = old_weight[prev_sel]
            elif layer_idx == 3 and 'weight' in name:  # Pointwise conv
                # Pointwise: out_channels from curr_sel, in_channels from prev_sel
                new_params[name] = old_weight[curr_sel][:, prev_sel]

    # Handle FC layer (input depends on last block's output)
    new_params['fc.0.weight'] = old_params['fc.0.weight'][:, selected_indices[-1]]
    new_params['fc.0.bias'] = old_params['fc.0.bias']

    new_model.load_state_dict(new_params)
    return new_model



# ========================== Training Functions ==========================

def count_parameters(model):
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_epoch(model, dataloader, criterion, optimizer):
    """Train model for one epoch."""
    model.train()
    total_correct, total_samples = 0, 0

    for images, labels in dataloader:
        images = images.to(DEVICE)
        labels = torch.LongTensor(labels).to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        _, predicted = outputs.max(1)
        total_correct += predicted.eq(labels).sum().item()
        total_samples += images.size(0)

    return total_correct / total_samples


def evaluate(model, dataloader):
    """Evaluate model accuracy."""
    model.eval()
    total_correct, total_samples = 0, 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(DEVICE)
            labels = torch.LongTensor(labels).to(DEVICE)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total_correct += predicted.eq(labels).sum().item()
            total_samples += images.size(0)

    return total_correct / total_samples


def train_model(model, train_loader, val_loader, num_epochs, description=""):
    """Train a model and return best validation accuracy."""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    best_acc = 0.0

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_acc = evaluate(model, val_loader)

        if val_acc > best_acc:
            best_acc = val_acc

        if (epoch + 1) % 5 == 0 or epoch == num_epochs - 1:
            print(f"  {description} Epoch [{epoch+1:02d}/{num_epochs}] "
                  f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    return best_acc


def finetune_after_pruning(model, train_loader, val_loader, num_epochs):
    """
    Fine-tune the model after pruning.

    After pruning, the model's accuracy typically drops because:
    1. Some useful information was removed
    2. The weight distribution changed

    Fine-tuning allows the remaining neurons to adapt and recover accuracy.
    Usually only a few epochs are needed since the model is already close to optimal.
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)  # Lower LR for fine-tuning
    best_acc = 0.0
    best_state = None

    for epoch in range(num_epochs):
        train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_acc = evaluate(model, val_loader)

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = model.state_dict().copy()

        print(f"    Fine-tune Epoch [{epoch+1}/{num_epochs}] "
              f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    # Load best state
    if best_state:
        model.load_state_dict(best_state)

    return best_acc


# ========================== Main Experiment ==========================

def prune_model(model_class, model_name, pretrained_path, slimming_func,
                train_loader, val_loader, eval_loader):
    """
    Perform iterative pruning on a pre-trained model.

    Args:
        model_class: The model class (SimpleCNN or MobileNetV1)
        model_name: Display name for the model
        pretrained_path: Path to pre-trained model weights
        slimming_func: The network slimming function to use
        train_loader, val_loader, eval_loader: Data loaders

    Returns:
        List of (width_mult, params, accuracy) tuples for each pruning iteration
    """
    print(f"\n{'='*70}")
    print(f"PRUNING: {model_name}")
    print(f"{'='*70}")

    # Load pre-trained model
    print(f"\nLoading pre-trained model from: {pretrained_path}")

    # Determine model initialization kwargs
    if model_class == SimpleCNN:
        model = model_class(width_mult=1.0).to(DEVICE)
    else:  # MobileNetV1
        model = model_class(base_channels=16, width_mult=1.0).to(DEVICE)

    model.load_state_dict(torch.load(pretrained_path, map_location=DEVICE))

    original_params = count_parameters(model)
    original_acc = evaluate(model, val_loader)

    print(f"Original parameters: {original_params:,}")
    print(f"Original validation accuracy: {original_acc:.4f}")

    # Track pruning results
    results = [(1.0, original_params, original_acc)]

    current_width_mult = 1.0
    current_model = model

    # Iterative pruning
    for iteration in range(NUM_PRUNE_ITERATIONS):
        current_width_mult *= PRUNE_RATIO

        print(f"\n--- Iteration {iteration + 1}/{NUM_PRUNE_ITERATIONS} ---")
        print(f"Width multiplier: {current_width_mult:.4f}")

        # Create smaller model
        if model_class == SimpleCNN:
            new_model = model_class(width_mult=current_width_mult).to(DEVICE)
        else:
            new_model = model_class(base_channels=16, width_mult=current_width_mult).to(DEVICE)

        new_params = count_parameters(new_model)

        print(f"\nApplying network slimming...")
        current_model = slimming_func(current_model, new_model)

        # Evaluate before fine-tuning
        acc_before = evaluate(current_model, val_loader)
        print(f"Accuracy after pruning: {acc_before:.4f}")

        # Fine-tune
        print(f"\nFine-tuning for {FINETUNE_EPOCHS} epochs...")
        acc_after = finetune_after_pruning(
            current_model, train_loader, val_loader, FINETUNE_EPOCHS
        )

        results.append((current_width_mult, new_params, acc_after))

        print(f"\nIteration Summary:")
        print(f"  Params: {new_params:,} ({new_params/original_params*100:.1f}% of original)")
        print(f"  Accuracy: {acc_before:.4f} → {acc_after:.4f}")

    # Final evaluation on test set
    final_test_acc = evaluate(current_model, eval_loader)
    print(f"\nFinal test set accuracy: {final_test_acc:.4f}")

    # Save the final pruned model
    save_name = f"pruned_{model_name.lower()}_{current_width_mult:.4f}.pth"
    torch.save(current_model.state_dict(), save_name)
    print(f"Saved pruned model to: {save_name}")

    return results, original_params, original_acc, current_model


def main():
    """
    Main pruning experiment comparing SimpleCNN and MobileNetV1.

    This experiment:
    1. Loads pre-trained SimpleCNN and MobileNetV1 models
    2. Applies iterative network slimming (pruning) to each
    3. Compares their compressibility and accuracy retention

    Expected Insights:
    - SimpleCNN has more parameters but may have more redundancy
    - MobileNetV1 is already efficient, may be harder to prune further
    - Different architectures respond differently to pruning
    """
    print("=" * 70)
    print("NETWORK PRUNING EXPERIMENT")
    print("Comparing SimpleCNN vs MobileNetV1 Compressibility")
    print("=" * 70)
    print(f"\nDevice: {DEVICE}")
    print(f"Pruning ratio per iteration: {PRUNE_RATIO} (keep {PRUNE_RATIO*100:.0f}%)")
    print(f"Number of pruning iterations: {NUM_PRUNE_ITERATIONS}")
    print(f"Fine-tuning epochs per iteration: {FINETUNE_EPOCHS}")

    # Check for pre-trained models
    cnn_exists = os.path.exists(SIMPLE_CNN_PATH)
    mobilenet_exists = os.path.exists(MOBILENET_PATH)

    print(f"\nPre-trained model availability:")
    print(f"  SimpleCNN ({SIMPLE_CNN_PATH}): {'Found' if cnn_exists else 'NOT FOUND'}")
    print(f"  MobileNetV1 ({MOBILENET_PATH}): {'Found' if mobilenet_exists else 'NOT FOUND'}")

    if not cnn_exists and not mobilenet_exists:
        print("\nERROR: No pre-trained models found!")
        print("Please run train_simple_cnn.py and train_mobilenet.py first.")
        return

    # Load data
    print("\nLoading datasets...")
    train_loader = get_dataloader('training', BATCH_SIZE)
    val_loader = get_dataloader('validation', BATCH_SIZE)
    eval_loader = get_dataloader('evaluation', BATCH_SIZE)
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")

    all_results = {}

    # ==================== Prune SimpleCNN ====================
    if cnn_exists:
        cnn_results, cnn_orig_params, cnn_orig_acc, _ = prune_model(
            SimpleCNN, "SimpleCNN", SIMPLE_CNN_PATH,
            network_slimming_simplecnn,
            train_loader, val_loader, eval_loader
        )
        all_results['SimpleCNN'] = (cnn_results, cnn_orig_params, cnn_orig_acc)

    # ==================== Prune MobileNetV1 ====================
    if mobilenet_exists:
        mobilenet_results, mobilenet_orig_params, mobilenet_orig_acc, _ = prune_model(
            MobileNetV1, "MobileNetV1", MOBILENET_PATH,
            network_slimming_mobilenet,
            train_loader, val_loader, eval_loader
        )
        all_results['MobileNetV1'] = (mobilenet_results, mobilenet_orig_params, mobilenet_orig_acc)

    # ==================== Final Comparison ====================
    print("\n" + "=" * 70)
    print("FINAL COMPARISON: SimpleCNN vs MobileNetV1")
    print("=" * 70)

    for model_name, (results, orig_params, orig_acc) in all_results.items():
        print(f"\n{model_name}:")
        print(f"{'Width Mult':<12} {'Parameters':>15} {'% of Original':>15} {'Val Accuracy':>12}")
        print("-" * 58)

        for width_mult, params, acc in results:
            pct = params / orig_params * 100
            print(f"{width_mult:<12.4f} {params:>15,} {pct:>14.1f}% {acc:>11.4f}")

        # Final stats
        final_width, final_params, final_acc = results[-1]
        compression = orig_params / final_params
        acc_drop = orig_acc - final_acc

        print(f"\n  Compression: {compression:.2f}x")
        print(f"  Param reduction: {(1 - final_params/orig_params)*100:.1f}%")
        print(f"  Accuracy change: {-acc_drop*100:+.2f}%")

    # Summary comparison if both models available
    if len(all_results) == 2:
        print("\n" + "=" * 70)
        print("SUMMARY")
        print("=" * 70)

        cnn_final = all_results['SimpleCNN'][0][-1]
        mobile_final = all_results['MobileNetV1'][0][-1]

        cnn_orig_params = all_results['SimpleCNN'][1]
        mobile_orig_params = all_results['MobileNetV1'][1]

        print(f"\n{'Metric':<25} {'SimpleCNN':>15} {'MobileNetV1':>15}")
        print("-" * 58)
        print(f"{'Original Parameters':<25} {cnn_orig_params:>15,} {mobile_orig_params:>15,}")
        print(f"{'Final Parameters':<25} {cnn_final[1]:>15,} {mobile_final[1]:>15,}")
        print(f"{'Compression Ratio':<25} {cnn_orig_params/cnn_final[1]:>14.2f}x {mobile_orig_params/mobile_final[1]:>14.2f}x")
        print(f"{'Final Accuracy':<25} {cnn_final[2]:>14.4f} {mobile_final[2]:>14.4f}")


if __name__ == '__main__':
    main()