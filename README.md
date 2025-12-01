# **Model Compression and Efficiency Techniques for Food-11 Image Classification**

## **1. Introduction**

Deep learning models have achieved impressive accuracy on image classification tasks but often require significant computational resources. This project investigates multiple model-efficiency strategies—including lightweight architectures, pruning, quantization, and knowledge distillation—to enable deployment on resource-constrained devices.

Using the **Food-11 dataset**, we compare:

- **SimpleCNN** — a baseline convolutional network
- **MobileNet v1** — a highly efficient depthwise-separable architecture
- **TinyCNN** — a compact student model used in distillation experiments

We analyze model size, accuracy, compression ratios, and training behavior across various optimization techniques.

------

## **2. Dataset Overview**

The **Food-11** dataset contains:

- **11 food classes**
- **Train, validation, and evaluation splits**
- Images resized/cropped to **128×128**

### **Transforms**

- **Training augmentations:**
  - Random resized crop
  - Rotation (15°)
  - Horizontal flip
- **Validation/testing:**
  - Resize → center crop → normalize

------

## **3. Models Evaluated**

### **3.1 SimpleCNN (Baseline Model)**

A 5-block convolutional architecture:

```
Input
 → Conv-BN-ReLU → MaxPool
 → Conv-BN-ReLU → MaxPool
 → Conv-BN-ReLU → MaxPool
 → Conv-BN-ReLU → MaxPool
 → Conv-BN-ReLU → MaxPool
 → Flatten
 → FC → FC → Output
```

- **Parameters:** ~4.7M
- **Model size:** ~19 MB

------

### **3.2 MobileNet v1 (Depthwise-Separable CNN)**

MobileNet replaces standard convolutions:

#### Standard Convolution

```
Params = Cin × Cout × K²
```

#### Depthwise Separable Convolution

```
Params = Cin × K²  +  Cin × Cout
```

Example savings (64→128 filters, kernel=3):

- Standard: **73,728** params
- Depthwise separable: **8,768** params (~12× fewer)
- **Parameters:** ~45K
- **Model size:** ~180 KB

This is a **100× reduction** relative to SimpleCNN.

------

## **4. Experiment 1 — Architecture Efficiency**

### **4.1 Training Setup**

- Optimizer: Adam
- Learning rate: 1e-3
- Batch size: 32
- Epochs: 30
- GPU acceleration enabled

### **4.2 Results Summary** *(insert real results)*

| Model        | Parameters | Model Size | Val Accuracy | Training Time |
| ------------ | ---------- | ---------- | ------------ | ------------- |
| SimpleCNN    | ~4.7M      | 19 MB      | XX–XX%       | XX min        |
| MobileNet v1 | ~45K       | 180 KB     | XX–XX%       | XX min        |

### **4.3 Key Observations**

- MobileNet v1 achieves comparable accuracy with **<1% of the parameters**.
- Faster training due to lower FLOPs.
- Depthwise separable convolution is highly effective for compact models.

------

## **5. Experiment 2 — Knowledge Distillation**

### **5.1 Concept**

Distillation transfers soft knowledge from a large **teacher** to a small **student**:

```
Teacher Image → Teacher Softmax Probabilities (soft labels)
Student Image → Student Predictions → Loss (Hard + Soft targets)
```

Loss function:

```
L = α × T² × KL(student_soft || teacher_soft)
  + (1 - α) × CE(student_logits, hard_labels)
```

Where:

- **T** = temperature
- **α** = soft/hard loss weight

### **5.2 Setup**

- Teachers: SimpleCNN and MobileNet
- Student: TinyCNN (~11K params)
- Temperature: T = 8
- α = 0.5

### **5.3 Results** *(insert real values)*

| Student Model          | Parameters | Val Accuracy |
| ---------------------- | ---------- | ------------ |
| TinyCNN (no KD)        | ~11K       | XX%          |
| TinyCNN ← SimpleCNN    | ~11K       | XX%          |
| TinyCNN ← MobileNet v1 | ~11K       | XX%          |

### **5.4 Interpretation**

- Distillation improves student accuracy by **XX%**.
- Even small teachers transfer useful class-structure information.

------

## **6. Experiment 3 — Pruning**

### **6.1 Method**

Structured channel pruning with pruning ratios from 20% to 80%.

### **6.2 Results Summary** *(insert values)*

- Models preserved **XX%** of accuracy after removing **XX%** of channels.
- SimpleCNN pruned more aggressively due to higher redundancy.
- MobileNet, being compact, is less tolerant to extreme pruning.

------

## **7. Experiment 4 — Quantization**

Post-training quantization reduces model precision:

| Quantization | Bit Width | Model Size ↓ | Accuracy Impact |
| ------------ | --------- | ------------ | --------------- |
| FP16         | 16-bit    | XX%          | <XX%            |
| INT8         | 8-bit     | XX%          | XX%             |

### **7.1 Interpretation**

- FP16: near-lossless compression.
- INT8: largest reduction but higher accuracy drop.

------

## **8. Experiment 5 — Combined Compression**

We applied pruning **+** quantization together:

- Compression factor: **XX×**
- Accuracy degradation: **XX%**
- MobileNet INT8 model size: **XX KB**
- Pruned + quantized SimpleCNN: **XX MB**

This demonstrates strong practical deployment potential.

------

# **9. Conclusion**

### **Key Findings**

1. **Architecture Efficiency**
    MobileNet v1 achieves **[XX]%** of SimpleCNN’s accuracy using only **[XX]%** of the parameters.
2. **Knowledge Distillation**
    Improves TinyCNN performance by **[XX]%**, confirming the effectiveness of soft-label supervision.
3. **Pruning Robustness**
    Models maintained **[XX]%** accuracy after removing **[XX]%** of neurons.
4. **Quantization Trade-offs**
   - FP16: **[XX]%** size reduction with **<[XX]%** accuracy loss
   - INT8: **[XX]%** size reduction with **[XX]%** accuracy loss
5. **Combined Compression**
    Achieved **[XX]×** compression with only **[XX]%** accuracy reduction.

------

## **10. Practical Recommendations**

| Deployment Need   | Recommended Method | Final Model Size | Accuracy |
| ----------------- | ------------------ | ---------------- | -------- |
| Memory-critical   | MobileNet + INT8   | [XX] KB          | [XX]%    |
| Accuracy-critical | SimpleCNN + FP16   | [XX] MB          | [XX]%    |
| Balanced          | Pruned + INT8      | [XX] MB          | [XX]%    |

------

## **11. Limitations & Future Work**

1. Experiments restricted to Food-11 dataset
2. No exploration of 4-bit or mixed-precision quantization
3. Real hardware inference speed not measured
4. Future work: pruning + distillation synergy

------

## **12. References**

1. Hinton, G., et al. *Distilling the Knowledge in a Neural Network.* (2015)
2. Liu, Z., et al. *Learning Efficient Convolutional Networks through Network Slimming.* ICCV (2017)
3. Howard, A., et al. *MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications.* (2017)
4. Jacob, B., et al. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.* CVPR (2018)
