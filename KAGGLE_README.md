# 🏥 Pneumonia Detection - Kaggle Version

This repository contains a Kaggle-optimized version of the pneumonia detection model using deep learning and transfer learning with DenseNet121.

## 🎯 Overview

The Kaggle version of the pneumonia detection system is specifically designed for Kaggle competition environments and notebooks. It includes automatic dataset detection, GPU optimization, and enhanced visualizations.

## 📁 Kaggle Files

### Core Files
- **`kaggle_train_model.py`** - Complete training script optimized for Kaggle
- **`kaggle_notebook_template.ipynb`** - Ready-to-use Jupyter notebook template
- **`kaggle_requirements.txt`** - Dependencies (most pre-installed in Kaggle)

### Key Features for Kaggle

#### 🚀 Optimizations
- **Automatic Dataset Detection** - Finds chest X-ray dataset automatically
- **GPU Configuration** - Optimal GPU settings with memory growth
- **Mixed Precision Training** - Faster training with float16
- **Multi-processing** - Efficient data loading

#### 📊 Enhanced Analytics
- **Dataset Analysis** - Comprehensive dataset structure analysis
- **Sample Image Display** - Visual dataset exploration
- **Real-time Progress** - Enhanced progress tracking
- **Comprehensive Metrics** - AUC, F1-score, Precision, Recall

#### 💾 Kaggle-Specific Paths
- Input: `/kaggle/input/` (auto-detected)
- Output: `/kaggle/working/` (for saved models and plots)
- Automatic path resolution for various dataset structures

## 🚀 Quick Start in Kaggle

### Method 1: Upload Script
1. Upload `kaggle_train_model.py` to your Kaggle notebook
2. Run in a cell:
```python
exec(open('../input/your-dataset/kaggle_train_model.py').read())
```

### Method 2: Copy-Paste
1. Copy the entire `KagglePneumoniaClassifier` class
2. Paste into a Kaggle notebook cell
3. Run the training:
```python
# Configure environment
configure_gpu()
set_seeds(42)

# Initialize and train
classifier = KagglePneumoniaClassifier(batch_size=32)
classifier.analyze_dataset()

# Get data generators
train_gen, val_gen, test_gen = classifier.create_data_generators()

# Two-stage training
history1 = classifier.train_stage1(train_gen, val_gen, epochs=12)
history2 = classifier.train_stage2(train_gen, val_gen, epochs=15)

# Evaluate and visualize
classifier.plot_training_history(history1, history2)
metrics = classifier.evaluate_model(test_gen)
classifier.save_model()
```

### Method 3: Use Template Notebook
1. Import `kaggle_notebook_template.ipynb` to Kaggle
2. Follow the structured cells
3. Execute step by step

## 📊 Expected Dataset Structure

The script automatically detects these common Kaggle chest X-ray dataset structures:

```
/kaggle/input/
├── chest-xray-pneumonia/
│   └── chest_xray/
│       ├── train/
│       │   ├── NORMAL/
│       │   └── PNEUMONIA/
│       ├── val/
│       │   ├── NORMAL/
│       │   └── PNEUMONIA/
│       └── test/
│           ├── NORMAL/
│           └── PNEUMONIA/
```

Or:
```
/kaggle/input/
├── chest_xray/
│   ├── train/
│   ├── val/
│   └── test/
```

## 🎯 Model Architecture

### DenseNet121 Backbone
- **Pre-trained**: ImageNet weights
- **Input Size**: 224x224x3
- **Stage 1**: Frozen backbone, train classifier head
- **Stage 2**: Partial unfreezing, fine-tuning

### Custom Classifier Head
```python
Sequential([
    DenseNet121(frozen),
    GlobalAveragePooling2D(),
    BatchNormalization(),
    Dropout(0.5),
    Dense(512, 'relu', L2 regularization),
    BatchNormalization(),
    Dropout(0.3),
    Dense(256, 'relu', L2 regularization),
    Dropout(0.2),
    Dense(1, 'sigmoid')  # Binary classification
])
```

## 📈 Training Strategy

### Two-Stage Training
1. **Stage 1** (12 epochs)
   - Frozen DenseNet121 backbone
   - Learning rate: 1e-3
   - Train only classifier head

2. **Stage 2** (15 epochs)
   - Partially unfrozen backbone (first 100 layers frozen)
   - Learning rate: 5e-6
   - Fine-tune entire network

### Data Augmentation
```python
- Rotation: ±25°
- Width/Height shift: ±15%
- Horizontal flip: Yes
- Zoom: ±15%
- Shear: ±10%
- Brightness: 0.8-1.2
```

### Callbacks
- **ModelCheckpoint**: Save best model based on validation AUC
- **EarlyStopping**: Stop training if no improvement (patience=7)
- **ReduceLROnPlateau**: Reduce learning rate when loss plateaus

## 📊 Output Files (in /kaggle/working/)

- `pneumonia_model_final.h5` - Final trained model
- `confusion_matrix.png` - Confusion matrix visualization
- `roc_curve.png` - ROC curve with AUC score
- `training_history.png` - Training/validation curves
- `test_metrics.json` - Detailed evaluation metrics

## 🎯 Expected Performance

With proper training on chest X-ray dataset:
- **Accuracy**: 85-95%
- **AUC**: 0.90-0.98
- **F1-Score**: 0.85-0.95
- **Precision**: 85-95%
- **Recall**: 85-95%

## 🔧 Kaggle-Specific Features

### Automatic Configurations
- GPU memory growth enabled
- Mixed precision training
- Optimal batch sizes for Kaggle TPUs/GPUs
- Multi-processing data loading

### Enhanced Monitoring
- Real-time training progress
- Memory usage optimization
- Comprehensive error handling
- Automatic path resolution

### Visualization Improvements
- High-quality plots (300 DPI)
- Professional styling
- Color-coded metrics
- Interactive sample display

## 💡 Tips for Kaggle Success

1. **Enable GPU**: Ensure GPU accelerator is turned on
2. **Monitor Memory**: Use batch_size=32 or 16 for large images
3. **Save Frequently**: Use ModelCheckpoint to save best models
4. **Version Control**: Commit notebook versions regularly
5. **Documentation**: Comment your modifications clearly

## 🐛 Troubleshooting

### Common Issues
- **Dataset not found**: Check dataset name in Kaggle input
- **Out of memory**: Reduce batch_size to 16 or 8
- **Slow training**: Ensure GPU is enabled
- **Import errors**: Most packages are pre-installed in Kaggle

### Performance Tips
- Use mixed precision for faster training
- Enable multi-processing for data loading  
- Monitor GPU memory usage
- Use early stopping to prevent overfitting

## 🤝 Contributing

Feel free to adapt this code for your specific Kaggle competitions or datasets. The modular design makes it easy to modify for different medical imaging tasks.

## 📜 License

This project is open source and available under the MIT License.

---

**Happy Kaggling! 🏆**