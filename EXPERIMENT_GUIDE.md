# Neural Network Compression Experiments
## A Comprehensive Guide for Food-11 Classification

---

## Table of Contents
1. [Introduction](#1-introduction)
2. [Experimental Setup](#2-experimental-setup)
3. [Experiment 1: Baseline Models](#3-experiment-1-baseline-models)
4. [Experiment 2: Knowledge Distillation](#4-experiment-2-knowledge-distillation)
5. [Experiment 3: Network Pruning](#5-experiment-3-network-pruning)
6. [Experiment 4: Weight Quantization](#6-experiment-4-weight-quantization)
7. [Results Analysis Template](#7-results-analysis-template)
8. [Conclusion Template](#8-conclusion-template)

---

## 1. Introduction

### 1.1 Background

Deep neural networks have achieved remarkable success in various tasks, but their large size and computational requirements pose challenges for deployment on resource-constrained devices (mobile phones, embedded systems, IoT devices). **Neural Network Compression** techniques address this challenge by reducing model size while maintaining acceptable accuracy.

### 1.2 Compression Techniques Overview

This experiment explores four major compression techniques:

| Technique | Principle | Compression Type |
|-----------|-----------|------------------|
| **Knowledge Distillation** | Transfer knowledge from large "teacher" to small "student" | Architecture-level |
| **Network Pruning** | Remove less important neurons/weights | Structure-level |
| **Weight Quantization** | Use fewer bits to represent weights | Precision-level |
| **Efficient Architecture** | Design inherently efficient networks (MobileNet) | Design-level |

### 1.3 Dataset: Food-11

- **Task**: 11-class food image classification
- **Classes**: Bread, Dairy, Dessert, Egg, Fried Food, Meat, Noodles, Rice, Seafood, Soup, Vegetables
- **Structure**:
  - `training/`: Training images
  - `validation/`: Validation images
  - `evaluation/`: Test images

---

## 2. Experimental Setup

### 2.1 Prerequisites

```bash
# Required packages
pip install torch torchvision numpy pillow
```

### 2.2 Directory Structure

```
compression/
├── food-11/                    # Dataset
│   ├── training/
│   ├── validation/
│   └── evaluation/
├── train_simple_cnn.py         # Baseline CNN training
├── train_mobilenet.py          # MobileNet v1 training
├── train_knowledge_distillation.py  # Knowledge distillation
├── train_network_pruning.py    # Network pruning
├── train_weight_quantization.py     # Weight quantization
└── EXPERIMENT_GUIDE.md         # This guide
```

### 2.3 Hardware Requirements

- GPU recommended (CUDA-capable)
- Minimum 8GB RAM
- ~2GB disk space for models and dataset

---

## 3. Experiment 1: Baseline Models

### 3.1 Objective

Train two baseline models with different architectures to compare:
1. **SimpleCNN**: Traditional CNN with standard convolutions (~4.7M parameters)
2. **MobileNet v1**: Efficient CNN with depthwise separable convolutions (~45K parameters)

### 3.2 Architecture Comparison

#### SimpleCNN Architecture
```
Input (3x128x128)
    ↓
[Conv 3→64 + BN + ReLU + MaxPool] × 5 blocks
    ↓
Flatten
    ↓
[FC 8192→1024 + ReLU + Dropout]
[FC 1024→512 + ReLU + Dropout]
[FC 512→11]
    ↓
Output (11 classes)
```

#### MobileNet v1 Architecture
```
Input (3x128x128)
    ↓
[Standard Conv 3→16 + BN + ReLU6 + MaxPool]
    ↓
[Depthwise Separable Conv] × 7 blocks
    ↓
Global Average Pooling
    ↓

```
Standard Convolution:        Depthwise Separable Convolution:

[Input] → [Conv] → [Output]  [Input] → [Depthwise] → [Pointwise] → [Output]

Parameters: Cin × Cout × K²   Parameters: Cin × K² + Cin × Cout
Example: 64×128×3² = 73,728   Example: 64×3² + 64×128 = 8,768 (12× fewer!)
```

### 3.3 Running the Experiments

```bash
# Step 1: Train SimpleCNN
python train_simple_cnn.py

# Step 2: Train MobileNet v1
python train_mobilenet.py
```

### 3.4 Expected Output

After training, you should see:
- `simple_cnn_best.pth` - Best SimpleCNN model
- `mobilenet_v1_best.pth` - Best MobileNet model

**Expected Results Table:**

| Model | Parameters | Model Size | Val Accuracy | Training Time |
|-------|------------|------------|--------------|---------------|
| SimpleCNN | ~4.7M | ~19 MB | ~75-85% | ~10-15 min |
| MobileNet v1 | ~45K | ~180 KB | ~70-80% | ~5-10 min |

### 3.5 Analysis Points

1. **Parameter Efficiency**: Compare parameters vs accuracy
2. **Computation Cost**: Which model trains faster?
3. **Trade-off**: Is the accuracy drop worth the 100× parameter reduction?

---

## 4. Experiment 2: Knowledge Distillation

### 4.1 Objective

Transfer knowledge from a larger "teacher" model to a smaller "student" model using soft labels.

### 4.2 Theoretical Background

#### What is Knowledge Distillation?

```
Traditional Training:          Knowledge Distillation:

[Image] → [Student] → Loss     [Image] → [Teacher] → Soft Labels
              ↓                              ↓
         [Hard Label]          [Image] → [Student] → Loss
                                              ↓
                               [Hard Label] + [Soft Labels]
```

#### Key Concepts

1. **Hard Labels**: One-hot encoded ground truth (e.g., [0,0,1,0,...])
2. **Soft Labels**: Teacher's probability distribution (e.g., [0.1,0.05,0.7,0.08,...])
3. **Dark Knowledge**: Relationships between classes encoded in soft labels

#### Temperature Scaling

```python
# Without temperature (T=1): Sharp distribution
softmax([2, 1, 0.5]) = [0.59, 0.24, 0.13]

# With temperature (T=10): Softer distribution
softmax([2/10, 1/10, 0.5/10]) = [0.37, 0.34, 0.29]
```

Higher temperature reveals more information about class relationships.

#### Loss Function

```
Total Loss = α × T² × KL_Divergence(soft_student || soft_teacher)
           + (1-α) × CrossEntropy(student, hard_labels)

Where:
- α: Balance between soft and hard loss (typically 0.5-0.7)
- T: Temperature (typically 3-20)
- T² scaling: Compensates for gradient magnitude reduction
```

### 4.3 Running the Experiment

```bash
python train_knowledge_distillation.py
```

### 4.4 Expected Output

The script will:
1. Train SimpleCNN as teacher
2. Train MobileNet as teacher
3. Train TinyStudent baseline (no distillation)
4. Train TinyStudent with SimpleCNN teacher
5. Train TinyStudent with MobileNet teacher

**Expected Results Table:**

| Student Training Method | Parameters | Val Accuracy |
|------------------------|------------|--------------|
| TinyStudent (no KD) | ~11K | ~55-65% |
| TinyStudent ← SimpleCNN | ~11K | ~60-70% |
| TinyStudent ← MobileNet | ~11K | ~58-68% |

### 4.5 Analysis Points

1. **Knowledge Transfer Effectiveness**: How much does KD improve student accuracy?
2. **Teacher Quality Impact**: Does a better teacher produce a better student?
3. **Compression Ratio**: What's the accuracy cost per parameter reduction?

---

## 5. Experiment 3: Network Pruning

### 5.1 Objective

Remove less important neurons from trained networks to reduce model size while maintaining accuracy.

### 5.2 Theoretical Background

#### Pruning Methods

```
Weight Pruning:              Neuron/Channel Pruning:

[■ ■ □ ■]                   [■ ■ ■ ■]    [■ ■ ■]
[■ □ ■ ■]  → Sparse matrix  [■ ■ ■ ■] → [■ ■ ■]  → Smaller dense matrix
[□ ■ ■ □]                   [□ □ □ □]    (removed)
                            [■ ■ ■ ■]    [■ ■ ■]
```

**This experiment uses Neuron Pruning** because:
- Produces smaller dense matrices (actual speedup)
- No special hardware needed
- Easier to implement

#### Network Slimming (ICCV 2017)

Uses **BatchNorm γ (gamma)** as importance metric:

```
BatchNorm: y = γ × (x - μ)/σ + β

If γ ≈ 0 → Output ≈ β (constant) → Neuron not contributing
If γ large → Output varies with input → Neuron is important
```

#### Pruning Process

```
Original Model (width=1.0)
         ↓
    [Rank neurons by |γ|]
         ↓
    [Remove bottom 5%]
         ↓
    [Fine-tune 5 epochs]
         ↓
    [Repeat 5 times]
         ↓
Pruned Model (width≈0.77)
```

### 5.3 Running the Experiment

```bash
# Requires pre-trained models from Experiment 1
python train_network_pruning.py
```

### 5.4 Expected Output

Output files:
- `pruned_simplecnn_0.7738.pth`
- `pruned_mobilenetv1_0.7738.pth`

**Expected Results Table:**

| Pruning Iteration | Width Mult | SimpleCNN Params | SimpleCNN Acc | MobileNet Params | MobileNet Acc |
|-------------------|------------|------------------|---------------|------------------|---------------|
| 0 (Original) | 1.0000 | ~4.7M | ~80% | ~45K | ~75% |
| 1 | 0.9500 | ~4.2M | ~79% | ~40K | ~74% |
| 2 | 0.9025 | ~3.8M | ~78% | ~36K | ~73% |
| 3 | 0.8574 | ~3.4M | ~77% | ~33K | ~72% |
| 4 | 0.8145 | ~3.1M | ~76% | ~30K | ~71% |
| 5 | 0.7738 | ~2.8M | ~75% | ~27K | ~70% |

### 5.5 Analysis Points

1. **Accuracy vs Compression**: Plot accuracy degradation vs parameter reduction
2. **Architecture Comparison**: Which architecture is more robust to pruning?
3. **Fine-tuning Importance**: How much does fine-tuning recover accuracy?
4. **Practical Limit**: At what pruning level does accuracy drop unacceptably?

---

## 6. Experiment 4: Weight Quantization

### 6.1 Objective

Reduce model size by using fewer bits to represent weights.

### 6.2 Theoretical Background

#### Bit Width Comparison

```
32-bit float: [sign|exponent(8)|mantissa(23)] = 4 bytes
16-bit float: [sign|exponent(5)|mantissa(10)] = 2 bytes
8-bit uint:   [0-255 scaled value]             = 1 byte
```

#### Quantization Methods

**16-bit (Float16):**
```python
# Direct type conversion
weight_16bit = weight_32bit.astype(np.float16)
```

**8-bit (Min-Max Quantization):**
```python
# Quantize
min_val, max_val = weight.min(), weight.max()
weight_8bit = round((weight - min_val) / (max_val - min_val) * 255)

# Dequantize
weight_restored = weight_8bit / 255 * (max_val - min_val) + min_val
```

#### Quantization Error

```
8-bit quantization introduces error:
- 256 discrete levels for entire weight range
- Error ≈ (max - min) / 512 per weight
- Accumulates through network layers
```

### 6.3 Running the Experiment

```bash
# Requires models from Experiments 1 and 3
python train_weight_quantization.py
```

### 6.4 Expected Output

Generated files:
- `simple_cnn_best_16bit.pkl`
- `simple_cnn_best_8bit.pkl`
- `mobilenet_v1_best_16bit.pkl`
- `mobilenet_v1_best_8bit.pkl`
- (Similar files for pruned models)

**Expected Results Table:**

| Model | Bit Width | Size (bytes) | Size Reduction | Accuracy |
|-------|-----------|--------------|----------------|----------|
| SimpleCNN | 32-bit | ~19 MB | 1.00× | ~80.0% |
| SimpleCNN | 16-bit | ~9.5 MB | 2.00× | ~79.9% |
| SimpleCNN | 8-bit | ~4.8 MB | 4.00× | ~79.5% |
| MobileNet | 32-bit | ~180 KB | 1.00× | ~75.0% |
| MobileNet | 16-bit | ~90 KB | 2.00× | ~74.9% |
| MobileNet | 8-bit | ~45 KB | 4.00× | ~74.2% |

**Combined Compression (Pruning + Quantization):**

| Model | Compression Method | Total Reduction | Accuracy |
|-------|-------------------|-----------------|----------|
| SimpleCNN | Original | 1× | ~80% |
| SimpleCNN | Pruned (77%) | ~1.7× | ~75% |
| SimpleCNN | Pruned + 8-bit | ~6.8× | ~74% |

### 6.5 Analysis Points

1. **Bit Width vs Accuracy**: Plot accuracy vs model size for each bit width
2. **Architecture Sensitivity**: Which model is more sensitive to quantization?
3. **Combined Compression**: Is the multiplicative effect maintained?
4. **Practical Deployment**: What's the minimum acceptable accuracy for your use case?

---

## 7. Results Analysis Template

Use this template to write your experimental analysis report.

### 7.1 Experimental Setup Summary

```markdown
## Experimental Configuration

- **Dataset**: Food-11 (11 classes, XXX training / XXX validation / XXX test images)
- **Hardware**: [GPU model] / CPU
- **Framework**: PyTorch X.X
- **Training Epochs**: XX epochs for baseline, XX for fine-tuning
- **Batch Size**: 32
- **Optimizer**: Adam (lr=1e-3)
```

### 7.2 Results Table Template

```markdown
## Comprehensive Results

| Experiment | Model | Params | Size | Val Acc | Test Acc | Compression |
|------------|-------|--------|------|---------|----------|-------------|
| Baseline | SimpleCNN | X.XM | XX MB | XX.X% | XX.X% | 1× |
| Baseline | MobileNet | XXK | XX KB | XX.X% | XX.X% | XXX× |
| KD | TinyStudent (no KD) | XXK | XX KB | XX.X% | XX.X% | XXX× |
| KD | TinyStudent←SimpleCNN | XXK | XX KB | XX.X% | XX.X% | XXX× |
| Pruning | SimpleCNN (77%) | X.XM | XX MB | XX.X% | XX.X% | X.X× |
| Pruning | MobileNet (77%) | XXK | XX KB | XX.X% | XX.X% | X.X× |
| Quantization | SimpleCNN 8-bit | X.XM | XX MB | XX.X% | XX.X% | X× |
| Combined | SimpleCNN Pruned+8bit | X.XM | XX MB | XX.X% | XX.X% | X× |
```

### 7.3 Analysis Questions to Answer

#### Architecture Design Analysis
1. How does MobileNet achieve similar accuracy with 100× fewer parameters?
2. What is the computational cost difference between standard and depthwise separable convolutions?

#### Knowledge Distillation Analysis
3. How much accuracy improvement does knowledge distillation provide?
4. Why do soft labels contain more information than hard labels?
5. What is the effect of temperature on knowledge transfer?

#### Network Pruning Analysis
6. Which layers have the most redundant neurons?
7. How does accuracy change with increasing pruning ratio?
8. Why is fine-tuning necessary after pruning?

#### Weight Quantization Analysis
9. Why does 16-bit quantization have minimal accuracy loss?
10. What causes the accuracy drop in 8-bit quantization?
11. How do different architectures respond to quantization?

#### Combined Compression Analysis
12. Is the compression effect multiplicative when combining techniques?
13. What is the optimal combination for your accuracy requirements?
14. What are the practical deployment considerations?

### 7.4 Visualization Suggestions

Create these plots for your report:

1. **Parameter vs Accuracy Scatter Plot**
   - X-axis: Number of parameters (log scale)
   - Y-axis: Accuracy
   - Points: All models from all experiments

2. **Compression Ratio vs Accuracy Trade-off**
   - X-axis: Compression ratio
   - Y-axis: Accuracy
   - Lines: Different compression methods

3. **Pruning Progression Chart**
   - X-axis: Pruning iteration
   - Y-axis: Accuracy
   - Lines: SimpleCNN vs MobileNet

4. **Quantization Comparison Bar Chart**
   - Groups: Different models
   - Bars: 32-bit, 16-bit, 8-bit accuracy

---

## 8. Conclusion Template

Use this structure for your conclusion:

```markdown
## Conclusion

### Key Findings

1. **Architecture Efficiency**:
   MobileNet v1 achieves [XX]% of SimpleCNN's accuracy with only [XX]% of the
   parameters, demonstrating the effectiveness of depthwise separable convolutions.

2. **Knowledge Distillation Effectiveness**:
   Knowledge distillation improved the tiny student model's accuracy by [XX]%
   compared to training from scratch, validating the "dark knowledge" hypothesis.

3. **Pruning Robustness**:
   Both architectures maintained [XX]% of original accuracy after removing [XX]%
   of neurons, suggesting significant redundancy in trained networks.

4. **Quantization Trade-offs**:
   - 16-bit quantization: [XX]% size reduction with <[XX]% accuracy loss
   - 8-bit quantization: [XX]% size reduction with [XX]% accuracy loss

5. **Combined Compression**:
   The combination of pruning and quantization achieved [XX]× total compression
   with only [XX]% accuracy degradation.

### Practical Recommendations

For deployment on resource-constrained devices:
- **Memory-critical**: Use MobileNet + 8-bit quantization ([XX] KB, [XX]% accuracy)
- **Accuracy-critical**: Use SimpleCNN + 16-bit quantization ([XX] MB, [XX]% accuracy)
- **Balanced**: Use Pruned SimpleCNN + 8-bit quantization ([XX] MB, [XX]% accuracy)

### Limitations and Future Work

1. Experiments conducted on Food-11 dataset; results may vary for other tasks
2. Did not explore 4-bit or mixed-precision quantization
3. Did not measure actual inference time improvements
4. Future work could explore combining knowledge distillation with pruning

### References

1. Hinton, G., et al. "Distilling the Knowledge in a Neural Network." (2015)
2. Liu, Z., et al. "Learning Efficient Convolutional Networks through Network Slimming." ICCV (2017)
3. Howard, A., et al. "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications." (2017)
4. Jacob, B., et al. "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference." CVPR (2018)
```

---

## Appendix: Quick Reference Commands

```bash
# Complete experiment pipeline
python train_simple_cnn.py              # ~15 min
python train_mobilenet.py               # ~10 min
python train_knowledge_distillation.py  # ~30 min
python train_network_pruning.py         # ~20 min
python train_weight_quantization.py     # ~5 min

# Check generated models
ls -la *.pth *.pkl

# View model sizes
du -h *.pth *.pkl
```

---

## Appendix: Troubleshooting

### Common Issues

1. **CUDA out of memory**
   - Reduce batch size in script configuration
   - Use CPU: Set `DEVICE = torch.device('cpu')`

2. **Dataset not found**
   - Ensure `food-11/` folder exists with correct structure
   - Check path in script configuration

3. **Pre-trained model not found**
   - Run baseline training scripts first
   - Check model path names match

4. **Low accuracy**
   - Increase training epochs
   - Check data augmentation settings
   - Verify dataset is correctly loaded

---

*End of Experiment Guide*

**Key Difference**: Depthwise Separable Convolution

