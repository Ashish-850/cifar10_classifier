# 🚀 CIFAR-10 Image Classification using PyTorch

A Convolutional Neural Network (CNN) built from scratch in **PyTorch** to classify images from the CIFAR-10 dataset.

The project was developed to gain a deep understanding of the complete computer vision workflow instead of relying on high-level libraries or pretrained models.

---

# 📌 Project Overview

This project covers the complete deep learning pipeline:

- Custom CNN implementation
- Data loading with `torchvision`
- Modular project structure
- Training & evaluation loops
- Experiment tracking
- Model checkpointing
- Prediction utilities
- Confusion matrix visualization
- Loss & accuracy visualization

The objective was to learn how CNNs are built, trained, evaluated, and organized in a production-like project structure.

---

# 📂 Project Structure

```text
cifar10_classifier/
│
├── data/
├── experiments/
│   └── experiments.csv
│
├── images/
│   ├── prediction.png
│   ├── confusion_matrix.png
│   └── loss_curves.png
│
├── models/
│   └── CIFAR10NN.pth
│
├── notebooks/
│   ├── train.ipynb
│   └── predict.ipynb
│
├── src/
│   ├── data_setup.py
│   ├── engine.py
│   ├── model.py
│   └── utils.py
│
├── requirements.txt
└── README.md
```

---

# 🗂 Dataset

**Dataset:** CIFAR-10

- 60,000 RGB images
- Image size: **32 × 32**
- 10 Classes

Classes:

- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

---

# 🧠 CNN Architecture

```
Input (3×32×32)

↓

Conv Block 1
├── Conv2D
├── BatchNorm
├── ReLU
├── Conv2D
├── BatchNorm
├── ReLU
└── MaxPool

↓

Conv Block 2
├── Conv2D
├── BatchNorm
├── ReLU
├── Conv2D
├── BatchNorm
├── ReLU
└── MaxPool

↓

Flatten

↓

Dropout

↓

Linear Layer

↓

10 Output Classes
```

---

# ⚙️ Training Configuration

| Parameter     |            Value |
| ------------- | ---------------: |
| Optimizer     |             Adam |
| Loss Function | CrossEntropyLoss |
| Batch Size    |               32 |
| Epochs        |               25 |
| Hidden Units  |               32 |
| Framework     |          PyTorch |

---

# 📊 Results

| Metric            |      Value |
| ----------------- | ---------: |
| Training Accuracy | **88.40%** |
| Test Accuracy     | **82.25%** |
| Training Loss     | **0.3268** |
| Test Loss         | **0.5466** |

---

# 📈 Learning Curves

_(Insert your loss and accuracy plot here.)_


![Loss Curves](images/training_Exp_2.png)


---

# 🔍 Sample Predictions

The model performs well on vehicles while occasionally confusing visually similar animals such as:

- Deer ↔ Horse
- Cat ↔ Dog
- Bird ↔ Frog


![Predictions](images/prediction.png)


---

# 📉 Confusion Matrix

The confusion matrix provides detailed insight into class-wise performance.

- Strong performance on:
  - Automobile
  - Frog
  - Truck
  - Ship

- Common confusions:
  - Cat ↔ Dog
  - Bird ↔ Frog
  - Deer ↔ Horse


![Confusion Matrix](images/confusion_matrix.png)


---

# 📋 Experiment Tracking

Experiments are automatically logged into a CSV file.

Tracked parameters include:

- Optimizer
- Learning Rate
- Epochs
- Hidden Units
- Batch Size
- Training Accuracy
- Test Accuracy
- Training Loss
- Test Loss

This makes it easy to compare different model configurations.

---

# 🛠 Utility Functions

The project includes reusable helper functions for:

- Device selection
- Seed initialization
- Model saving & loading
- Plotting loss curves
- Saving plots
- Prediction on single images
- Prediction visualization
- Confusion matrix generation
- Experiment logging

---

# 📚 Key Learnings

During this project I learned:

- Building CNNs from scratch in PyTorch
- Understanding convolutional layers and feature extraction
- Using Batch Normalization and Dropout
- Writing modular training and evaluation pipelines
- Managing experiments systematically
- Visualizing model performance using confusion matrices
- Structuring deep learning projects for maintainability

---

# 🚀 Future Improvements

- Data Augmentation
- Learning Rate Scheduler
- Early Stopping
- Hyperparameter Optimization
- Transfer Learning (ResNet/EfficientNet)
- TensorBoard Integration
- Model Deployment using TorchScript or ONNX

---

# 🛠 Installation

```bash
git clone https://github.com/Ashish-850/cifar10_classifier.git

cd cifar10_classifier

python -m venv .venv

source .venv/bin/activate     # Linux/macOS

pip install -r requirements.txt
```

---

# ▶️ Usage

Train the model:

```bash
jupyter notebook notebooks/train.ipynb
```

Run predictions:

```bash
jupyter notebook notebooks/predict.ipynb
```

---

# 📄 License

This project is released under the MIT License.
