# Brain Tumor Detection

## Project Overview
Deep learning-based brain tumor detection system using MRI images. The system uses a custom CNN model to classify brain MRI scans as tumor-positive or tumor-negative.

## Features
- **Automated Detection**: Classify MRI scans automatically
- **Deep Learning Model**: Custom CNN architecture
- **GUI Interface**: User-friendly desktop application
- **Batch Processing**: Process multiple images at once
- **Accuracy Reporting**: Detailed detection results and statistics

## Project Structure
```
├── main.py           # GUI application
├── train.py          # Model training script
├── dataset/          # MRI image dataset
│   ├── train/        # Training data
│   ├── val/          # Validation data
│   └── test/         # Test data
└── model/            # Trained model weights
```

## Key Technologies
- PyTorch
- TensorFlow
- CustomTkinter (GUI)
- OpenCV
- PIL

## Model Architecture
- Based on EfficientNet-like architecture
- Transfer learning from pre-trained weights
- Binary classification (Tumor / No Tumor)

## Requirements
- Python 3.8+
- PyTorch
- TensorFlow
- OpenCV
- CustomTkinter
- Pandas
- NumPy

## Usage
```bash
python main.py    # Launch GUI application
python train.py   # Train the model
```

## Dataset
The dataset contains MRI brain scans categorized into:
- **Yes**: Images with brain tumor
- **No**: Images without brain tumor
