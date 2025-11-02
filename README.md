# Pneumonia Detection Using Deep Learning

A comprehensive AI-powered system for detecting pneumonia in chest X-ray images using transfer learning with DenseNet121 and Grad-CAM visualization.

## 🎯 Project Overview

This project implements a binary image classification system that can distinguish between normal chest X-rays and those showing signs of pneumonia. The system uses transfer learning with a pre-trained DenseNet121 backbone and includes interpretable AI features through Grad-CAM visualization.

## 🧠 Key Features

- **Transfer Learning**: Uses DenseNet121 pre-trained on ImageNet
- **Two-Stage Training**: Frozen backbone training followed by fine-tuning
- **Data Augmentation**: Comprehensive augmentation pipeline
- **Grad-CAM Visualization**: Interpretable AI highlighting focus areas
- **Dual Web Interface**: Both Flask and Streamlit applications
- **Real-time Inference**: Fast prediction on uploaded images
- **Comprehensive Metrics**: Accuracy, AUC, and detailed evaluation

## 📁 Project Structure

```
pneumonia_detection/
├── data/                          # Dataset directory
│   ├── train/
│   │   ├── NORMAL/
│   │   └── PNEUMONIA/
│   ├── val/
│   │   ├── NORMAL/
│   │   └── PNEUMONIA/
│   └── test/
│       ├── NORMAL/
│       └── PNEUMONIA/
├── src/                           # Source code
│   ├── train_model.py            # Main training script
│   └── gradcam_visualization.py  # Grad-CAM implementation
├── models/                        # Saved models directory
├── templates/                     # Flask HTML templates
│   ├── index.html
│   └── about.html
├── static/                        # Static files for Flask
├── app.py                        # Flask web application
├── streamlit_app.py              # Streamlit web application
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 2. Dataset Preparation

Ensure your dataset is organized in the following structure:
```
data/
├── train/
│   ├── NORMAL/      # Normal chest X-rays
│   └── PNEUMONIA/   # Pneumonia chest X-rays
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

### 3. Train the Model

```bash
python src/train_model.py
```

This will:
- Create data generators with augmentation
- Train in two stages (frozen backbone + fine-tuning)
- Save the best model based on validation AUC
- Generate training plots and evaluation metrics

### 4. Run Web Interface

#### Flask Application:
```bash
python app.py
```
Access at: http://localhost:5000

#### Streamlit Application:
```bash
streamlit run streamlit_app.py
```
Access at: http://localhost:8501

## 🏗️ Model Architecture

The model uses transfer learning with the following architecture:

1. **Base Model**: DenseNet121 (pre-trained on ImageNet)
2. **Global Average Pooling**
3. **Dense Layer**: 256 units + ReLU + Dropout(0.5)
4. **Dense Layer**: 128 units + ReLU + Dropout(0.3)
5. **Output Layer**: 1 unit + Sigmoid (binary classification)

### Training Strategy

**Stage 1**: Frozen Backbone Training
- Freeze DenseNet121 weights
- Train only the classifier head
- Learning rate: 1e-3
- Epochs: 10

**Stage 2**: Fine-tuning
- Unfreeze all layers
- Fine-tune the entire model
- Learning rate: 1e-5
- Epochs: 15

## 📊 Data Augmentation

The training pipeline includes comprehensive data augmentation:

- **Rotation**: ±20 degrees
- **Width/Height Shift**: ±20%
- **Horizontal Flip**: 50% probability
- **Zoom**: ±20%
- **Shear**: ±20%
- **Fill Mode**: Nearest neighbor

## 🔥 Grad-CAM Visualization

The system includes Gradient-weighted Class Activation Mapping (Grad-CAM) to provide interpretable results:

- Highlights regions the model focuses on
- Overlays heatmaps on original X-rays
- Helps medical professionals understand AI decisions
- Available in both web interfaces

### Using Grad-CAM Standalone:

```python
from src.gradcam_visualization import GradCAMVisualizer

visualizer = GradCAMVisualizer('models/pneumonia_classifier_final.h5')
visualizer.visualize_prediction('path/to/xray.jpg', 'output.png')
```

## 📈 Evaluation Metrics

The model is evaluated using:

- **Accuracy**: Classification accuracy
- **AUC**: Area Under the ROC Curve
- **Precision/Recall**: Per-class performance
- **Confusion Matrix**: Detailed classification results
- **ROC Curve**: Threshold analysis

Results are automatically saved to:
- `models/test_metrics.json`
- `confusion_matrix.png`
- `roc_curve.png`
- `training_history.png`

## 🌐 Web Interfaces

### Flask Application Features:
- Modern, responsive design
- Drag-and-drop file upload
- Real-time prediction with confidence scores
- Grad-CAM visualization overlay
- About page with technical details

### Streamlit Application Features:
- Interactive sidebar with model information
- Progress indicators for analysis
- Side-by-side image comparisons
- Detailed metrics display
- Educational content and disclaimers

## 🔧 Configuration Options

### Model Parameters:
```python
# In train_model.py
classifier = PneumoniaClassifier(
    data_dir='data',
    img_size=(224, 224),
    batch_size=32
)
```

### Training Parameters:
- Stage 1 epochs: 10
- Stage 2 epochs: 15
- Early stopping patience: 5-7 epochs
- Learning rate reduction factor: 0.2

## 📋 Requirements

Core dependencies:
- Python 3.8+
- TensorFlow 2.20.0
- Keras 3.11.3
- OpenCV 4.12.0
- Flask 3.1.2
- Streamlit 1.50.0
- tf-keras-vis 0.8.7

See `requirements.txt` for complete list.

## 🚨 Medical Disclaimer

**⚠️ IMPORTANT: This tool is for educational and research purposes only.**

- **DO NOT** use for actual medical diagnosis
- Always consult qualified healthcare professionals
- Results should be verified by certified radiologists
- This is a preliminary screening tool only
- Not approved for clinical use

## 📸 Usage Examples

### Training the Model:
```bash
python src/train_model.py
```

### Running Flask App:
```bash
python app.py
```

### Running Streamlit App:
```bash
streamlit run streamlit_app.py
```

### Generating Grad-CAM:
```bash
python src/gradcam_visualization.py
```

## 🔍 Troubleshooting

### Common Issues:

1. **Model not found error**:
   - Ensure you've trained the model first
   - Check that `models/pneumonia_classifier_final.h5` exists

2. **Memory issues during training**:
   - Reduce batch size in `train_model.py`
   - Use smaller image size if needed

3. **Grad-CAM visualization fails**:
   - Ensure tf-keras-vis is properly installed
   - Check image format compatibility

4. **Web interface not loading**:
   - Verify all dependencies are installed
   - Check port availability (5000 for Flask, 8501 for Streamlit)

## 📚 References

- [DenseNet Paper](https://arxiv.org/abs/1608.06993)
- [Grad-CAM Paper](https://arxiv.org/abs/1610.02391)
- [Transfer Learning Guide](https://www.tensorflow.org/guide/transfer_learning)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is for educational purposes. Please ensure compliance with medical data regulations in your jurisdiction.

## 👥 Acknowledgments

- TensorFlow/Keras team for the deep learning framework
- DenseNet authors for the architecture
- Grad-CAM authors for interpretability techniques
- Medical imaging community for datasets and research

---

**Remember**: This tool is for educational purposes only. Always consult healthcare professionals for medical diagnosis.