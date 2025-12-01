"""
Knowledge Distillation Training Script for Food-11 Classification

=============================================================================
KNOWLEDGE DISTILLATION OVERVIEW
=============================================================================

Knowledge Distillation is a model compression technique where a smaller
"student" network learns to mimic a larger, pre-trained "teacher" network.

Key Concepts:
-------------
1. HARD LABELS: Original ground-truth labels (one-hot encoded)
   - Example: [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0] for class 2

2. SOFT LABELS: Teacher's output probabilities (after softmax)
   - Example: [0.01, 0.02, 0.85, 0.05, 0.02, 0.01, 0.01, 0.01, 0.01, 0.005, 0.005]
   - Contains "dark knowledge": relationships between classes
   - e.g., "Bread" might be slightly similar to "Dessert"

3. TEMPERATURE (T): Controls the "softness" of probability distribution
   - Higher T → softer probabilities → more information transfer
   - T=1: standard softmax
   - T=20: much softer distribution (commonly used)

Loss Function:
--------------
Loss = α * T² * KL_Divergence(soft_student || soft_teacher) + (1-α) * CE(student, hard_labels)

Where:
- α (alpha): balance between soft and hard loss (typically 0.5-0.7)
- T² scaling: compensates for gradient magnitude reduction at high T
- KL Divergence: measures how student's soft predictions differ from teacher's

Why Knowledge Distillation Works:
---------------------------------
1. Dark Knowledge: Soft labels reveal relationships between classes
2. Regularization: Teacher's smooth outputs act as a regularizer
3. Noise Reduction: Teacher filters out noisy/mislabeled samples
4. Better Generalization: Student learns decision boundaries, not just labels

Reference: "Distilling the Knowledge in a Neural Network" (Hinton et al., 2015)
=============================================================================
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from glob import glob
from PIL import Image
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# ========================== Configuration ==========================
BATCH_SIZE = 32
NUM_EPOCHS = 50
LEARNING_RATE = 1e-3
DATA_DIR = './food-11'
NUM_CLASSES = 11
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Knowledge Distillation Hyperparameters
TEMPERATURE = 20.0  # Temperature for softening probabilities
ALPHA = 0.7         # Weight for soft loss (1-alpha for hard loss)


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

class SimpleCNN(nn.Module):
    """Standard CNN - Can be used as Teacher Network."""
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(), nn.MaxPool2d(2, 2),
        )
        self.fc = nn.Sequential(
            nn.Linear(512*4*4, 1024), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, NUM_CLASSES)
        )

    def forward(self, x):
        x = self.cnn(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class DepthwiseSeparableConv(nn.Module):
    """Depthwise Separable Convolution Block."""
    def __init__(self, in_ch, out_ch):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, 1, 1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch), nn.ReLU6())
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch))

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class MobileNetV1(nn.Module):
    """MobileNet v1 - Can be used as Teacher Network."""
    def __init__(self, base=16):
        super(MobileNetV1, self).__init__()
        ch = [base * m for m in [1, 2, 4, 8, 16, 16, 16, 16]]
        self.features = nn.Sequential(
            nn.Conv2d(3, ch[0], 3, 1, 1, bias=False), nn.BatchNorm2d(ch[0]),
            nn.ReLU6(), nn.MaxPool2d(2, 2),
            DepthwiseSeparableConv(ch[0], ch[1]), nn.MaxPool2d(2, 2),
            DepthwiseSeparableConv(ch[1], ch[2]), nn.MaxPool2d(2, 2),
            DepthwiseSeparableConv(ch[2], ch[3]), nn.MaxPool2d(2, 2),
            DepthwiseSeparableConv(ch[3], ch[4]),
            DepthwiseSeparableConv(ch[4], ch[5]),
            DepthwiseSeparableConv(ch[5], ch[6]),
            DepthwiseSeparableConv(ch[6], ch[7]),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(ch[7], NUM_CLASSES)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class TinyStudentNet(nn.Module):
    """
    A very small student network for knowledge distillation.
    This network has significantly fewer parameters than both teachers.
    Uses depthwise separable convolutions with smaller channel widths.
    """
    def __init__(self, base=8):
        super(TinyStudentNet, self).__init__()
        # Smaller channel multipliers for a tiny network
        ch = [base * m for m in [1, 2, 4, 8, 8, 8]]

        self.features = nn.Sequential(
            # Initial conv layer
            nn.Conv2d(3, ch[0], 3, 1, 1, bias=False),
            nn.BatchNorm2d(ch[0]),
            nn.ReLU6(),
            nn.MaxPool2d(2, 2),

            # Depthwise separable blocks
            DepthwiseSeparableConv(ch[0], ch[1]), nn.MaxPool2d(2, 2),
            DepthwiseSeparableConv(ch[1], ch[2]), nn.MaxPool2d(2, 2),
            DepthwiseSeparableConv(ch[2], ch[3]), nn.MaxPool2d(2, 2),
            DepthwiseSeparableConv(ch[3], ch[4]),
            DepthwiseSeparableConv(ch[4], ch[5]),

            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(ch[5], NUM_CLASSES)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


# ========================== Knowledge Distillation Loss ==========================

def knowledge_distillation_loss(student_logits, hard_labels, teacher_logits,
                                 temperature=20.0, alpha=0.5):
    """
    Compute the Knowledge Distillation loss.

    This loss combines two components:
    1. HARD LOSS: Standard cross-entropy with ground truth labels
       - Forces student to learn the correct classification

    2. SOFT LOSS: KL Divergence between softened teacher and student outputs
       - Transfers "dark knowledge" from teacher to student
       - Temperature softens the probability distributions

    Mathematical Formulation:
    -------------------------
    soft_teacher = softmax(teacher_logits / T)
    soft_student = softmax(student_logits / T)

    Loss = α * T² * KL(soft_student || soft_teacher) + (1 - α) * CE(student_logits, labels)

    Why T² scaling?
    ---------------
    When we divide logits by T, gradients are scaled by 1/T.
    Since we use soft labels from both sides, total scaling is 1/T².
    Multiplying by T² compensates for this to keep gradient magnitudes similar.

    Args:
        student_logits: Raw output from student network (before softmax)
        hard_labels: Ground truth class labels
        teacher_logits: Raw output from teacher network (before softmax)
        temperature: Temperature for softening distributions (default: 20)
        alpha: Weight for soft loss, (1-alpha) for hard loss (default: 0.5)

    Returns:
        Combined loss value
    """
    # ==================== HARD LOSS ====================
    # Standard cross-entropy loss with one-hot ground truth labels
    # This ensures the student learns to classify correctly
    hard_loss = F.cross_entropy(student_logits, hard_labels)

    # ==================== SOFT LOSS ====================
    # Step 1: Soften the probability distributions using temperature
    # Higher temperature -> more uniform distribution -> more information
    soft_student = F.log_softmax(student_logits / temperature, dim=1)
    soft_teacher = F.softmax(teacher_logits / temperature, dim=1)

    # Step 2: Compute KL Divergence
    # KL(P || Q) measures how different P is from Q
    # Here P = student's soft predictions, Q = teacher's soft predictions
    # We use log_softmax for numerical stability
    soft_loss = F.kl_div(soft_student, soft_teacher, reduction='batchmean')

    # Step 3: Scale by T² to maintain gradient magnitude
    soft_loss = soft_loss * (temperature ** 2)

    # ==================== COMBINED LOSS ====================
    # Weighted combination of soft and hard losses
    total_loss = alpha * soft_loss + (1.0 - alpha) * hard_loss

    return total_loss



# ========================== Training Functions ==========================

def count_parameters(model):
    """Count the total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_epoch_with_distillation(student, teacher, dataloader, optimizer,
                                       temperature, alpha):
    """
    Train student network for one epoch using knowledge distillation.

    Process for each batch:
    1. Forward pass through teacher (no gradient needed)
    2. Forward pass through student
    3. Compute KD loss combining soft and hard targets
    4. Backpropagate and update student weights only
    """
    student.train()
    teacher.eval()  # Teacher is always in eval mode

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in dataloader:
        images = images.to(DEVICE)
        labels = torch.LongTensor(labels).to(DEVICE)

        # Step 1: Get teacher's predictions (no gradient computation)
        # Teacher provides soft labels that contain dark knowledge
        with torch.no_grad():
            teacher_logits = teacher(images)

        # Step 2: Get student's predictions
        optimizer.zero_grad()
        student_logits = student(images)

        # Step 3: Compute knowledge distillation loss
        loss = knowledge_distillation_loss(
            student_logits, labels, teacher_logits, temperature, alpha
        )

        # Step 4: Backpropagation (only updates student)
        loss.backward()
        optimizer.step()

        # Track metrics
        total_loss += loss.item() * images.size(0)
        _, predicted = student_logits.max(1)
        total_correct += predicted.eq(labels).sum().item()
        total_samples += images.size(0)

    return total_loss / total_samples, total_correct / total_samples


def evaluate(model, dataloader):
    """Evaluate model accuracy."""
    model.eval()
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(DEVICE)
            labels = torch.LongTensor(labels).to(DEVICE)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total_correct += predicted.eq(labels).sum().item()
            total_samples += images.size(0)

    return total_correct / total_samples


def train_without_distillation(model, train_loader, val_loader, num_epochs, name):
    """Train a model without knowledge distillation (baseline)."""
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    best_acc = 0.0

    print(f"\nTraining {name} (No Distillation)...")
    print("-" * 60)

    for epoch in range(num_epochs):
        model.train()
        total_loss, total_correct, total_samples = 0.0, 0, 0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = torch.LongTensor(labels).to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total_correct += predicted.eq(labels).sum().item()
            total_samples += images.size(0)

        train_acc = total_correct / total_samples
        val_acc = evaluate(model, val_loader)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), f'{name.lower().replace(" ", "_")}_best.pth')

        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1:02d}/{num_epochs}] "
                  f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    print(f"Best Validation Accuracy: {best_acc:.4f}")
    return best_acc


def train_with_distillation(student, teacher, train_loader, val_loader,
                            num_epochs, teacher_name):
    """
    Train student network using knowledge distillation from teacher.

    Key differences from standard training:
    1. Uses teacher's soft outputs as additional supervision
    2. Combines soft loss (KL div) with hard loss (cross-entropy)
    3. Temperature parameter controls knowledge transfer
    """
    optimizer = optim.Adam(student.parameters(), lr=LEARNING_RATE)
    best_acc = 0.0

    print(f"\nTraining Student with Knowledge Distillation (Teacher: {teacher_name})...")
    print(f"Temperature: {TEMPERATURE}, Alpha: {ALPHA}")
    print("-" * 60)

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch_with_distillation(
            student, teacher, train_loader, optimizer, TEMPERATURE, ALPHA
        )
        val_acc = evaluate(student, val_loader)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(student.state_dict(),
                      f'student_from_{teacher_name.lower().replace(" ", "_")}_best.pth')

        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1:02d}/{num_epochs}] "
                  f"Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    print(f"Best Validation Accuracy: {best_acc:.4f}")
    return best_acc


# ========================== Main Experiment ==========================

def main():
    """
    Main experiment comparing:
    1. Student trained without distillation (baseline)
    2. Student trained with SimpleCNN teacher
    3. Student trained with MobileNetV1 teacher

    This demonstrates the effectiveness of knowledge distillation
    in transferring knowledge from larger to smaller networks.
    """
    print("=" * 70)
    print("KNOWLEDGE DISTILLATION EXPERIMENT")
    print("=" * 70)
    print(f"Device: {DEVICE}")

    # Load data
    print("\nLoading datasets...")
    train_loader = get_dataloader('training', BATCH_SIZE)
    val_loader = get_dataloader('validation', BATCH_SIZE)
    eval_loader = get_dataloader('evaluation', BATCH_SIZE)
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Evaluation samples: {len(eval_loader.dataset)}")

    # ==================== EXPERIMENT 1: Load Pre-trained Teacher Networks ====================
    print("\n" + "=" * 70)
    print("PHASE 1: Loading Pre-trained Teacher Networks")
    print("=" * 70)

    # Load SimpleCNN Teacher (pre-trained in train_simple_cnn.py)
    teacher_cnn = SimpleCNN().to(DEVICE)
    teacher_cnn_path = 'simple_cnn_best.pth'
    if not os.path.exists(teacher_cnn_path):
        raise FileNotFoundError(
            f"Pre-trained SimpleCNN not found at {teacher_cnn_path}. "
            "Please run 'python train_simple_cnn.py' first."
        )
    teacher_cnn.load_state_dict(torch.load(teacher_cnn_path, map_location=DEVICE))
    teacher_cnn.eval()
    cnn_acc = evaluate(teacher_cnn, val_loader)
    print(f"\nSimpleCNN Teacher loaded from: {teacher_cnn_path}")
    print(f"  Parameters: {count_parameters(teacher_cnn):,}")
    print(f"  Validation Accuracy: {cnn_acc:.4f}")

    # Load MobileNetV1 Teacher (pre-trained in train_mobilenet.py)
    teacher_mobile = MobileNetV1(base=16).to(DEVICE)
    teacher_mobile_path = 'mobilenet_v1_best.pth'
    if not os.path.exists(teacher_mobile_path):
        raise FileNotFoundError(
            f"Pre-trained MobileNetV1 not found at {teacher_mobile_path}. "
            "Please run 'python train_mobilenet.py' first."
        )
    teacher_mobile.load_state_dict(torch.load(teacher_mobile_path, map_location=DEVICE))
    teacher_mobile.eval()
    mobile_acc = evaluate(teacher_mobile, val_loader)
    print(f"\nMobileNetV1 Teacher loaded from: {teacher_mobile_path}")
    print(f"  Parameters: {count_parameters(teacher_mobile):,}")
    print(f"  Validation Accuracy: {mobile_acc:.4f}")

    # ==================== EXPERIMENT 2: Baseline Student ====================
    print("\n" + "=" * 70)
    print("PHASE 2: Training Student Network (Baseline - No Distillation)")
    print("=" * 70)

    student_baseline = TinyStudentNet(base=8).to(DEVICE)
    print(f"\nTinyStudentNet Parameters: {count_parameters(student_baseline):,}")
    baseline_acc = train_without_distillation(student_baseline, train_loader, val_loader,
                                               NUM_EPOCHS, "Student Baseline")

    # ==================== EXPERIMENT 3: Knowledge Distillation ====================
    print("\n" + "=" * 70)
    print("PHASE 3: Knowledge Distillation Experiments")
    print("=" * 70)

    # Student learning from SimpleCNN Teacher
    student_from_cnn = TinyStudentNet(base=8).to(DEVICE)
    kd_cnn_acc = train_with_distillation(student_from_cnn, teacher_cnn,
                                          train_loader, val_loader,
                                          NUM_EPOCHS, "SimpleCNN")

    # Student learning from MobileNetV1 Teacher
    student_from_mobile = TinyStudentNet(base=8).to(DEVICE)
    kd_mobile_acc = train_with_distillation(student_from_mobile, teacher_mobile,
                                             train_loader, val_loader,
                                             NUM_EPOCHS, "MobileNetV1")

    # ==================== RESULTS SUMMARY ====================
    print("\n" + "=" * 70)
    print("EXPERIMENT RESULTS SUMMARY")
    print("=" * 70)

    results = [
        ("SimpleCNN Teacher", count_parameters(teacher_cnn), cnn_acc),
        ("MobileNetV1 Teacher", count_parameters(teacher_mobile), mobile_acc),
        ("Student (No Distillation)", count_parameters(student_baseline), baseline_acc),
        ("Student (from SimpleCNN)", count_parameters(student_from_cnn), kd_cnn_acc),
        ("Student (from MobileNetV1)", count_parameters(student_from_mobile), kd_mobile_acc),
    ]

    print(f"\n{'Model':<30} {'Parameters':>15} {'Val Accuracy':>15}")
    print("-" * 62)
    for name, params, acc in results:
        print(f"{name:<30} {params:>15,} {acc:>14.4f}")

    # Show improvement from distillation
    print("\n" + "-" * 62)
    print("Knowledge Distillation Improvements:")
    print(f"  - From SimpleCNN:   {(kd_cnn_acc - baseline_acc)*100:+.2f}% vs baseline")
    print(f"  - From MobileNetV1: {(kd_mobile_acc - baseline_acc)*100:+.2f}% vs baseline")

    # Compression ratio
    print("\nCompression Ratio:")
    print(f"  - SimpleCNN -> Student: {count_parameters(teacher_cnn)/count_parameters(student_baseline):.1f}x")
    print(f"  - MobileNetV1 -> Student: {count_parameters(teacher_mobile)/count_parameters(student_baseline):.1f}x")

    # Final evaluation on test set
    print("\n" + "=" * 70)
    print("FINAL EVALUATION ON TEST SET")
    print("=" * 70)

    student_from_cnn.load_state_dict(torch.load('student_from_simplecnn_best.pth'))
    student_from_mobile.load_state_dict(torch.load('student_from_mobilenetv1_best.pth'))
    student_baseline.load_state_dict(torch.load('student_baseline_best.pth'))

    print(f"Student (Baseline):       {evaluate(student_baseline, eval_loader):.4f}")
    print(f"Student (from SimpleCNN): {evaluate(student_from_cnn, eval_loader):.4f}")
    print(f"Student (from MobileNet): {evaluate(student_from_mobile, eval_loader):.4f}")


if __name__ == '__main__':
    main()