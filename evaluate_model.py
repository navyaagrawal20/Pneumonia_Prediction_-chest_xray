import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import os
import json

# Set random seeds for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

def create_data_generators(data_dir='data', img_size=(224, 224), batch_size=32):
    """Create data generators with augmentation for training and validation"""
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        shear_range=0.2,
        fill_mode='nearest'
    )
    
    # Only rescaling for validation and test
    val_test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Create generators
    train_generator = train_datagen.flow_from_directory(
        os.path.join(data_dir, 'train'),
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=True,
        seed=42
    )
    
    val_generator = val_test_datagen.flow_from_directory(
        os.path.join(data_dir, 'val'),
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False
    )
    
    test_generator = val_test_datagen.flow_from_directory(
        os.path.join(data_dir, 'test'),
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False
    )
    
    return train_generator, val_generator, test_generator

def evaluate_model(model, test_gen):
    """Evaluate the model on test set"""
    print("Evaluating model on test set...")
    
    # Get predictions
    test_gen.reset()
    predictions = model.predict(test_gen, verbose=1)
    y_pred = (predictions > 0.5).astype(int)
    y_true = test_gen.classes
    
    # Calculate metrics
    test_loss, test_acc, test_auc = model.evaluate(test_gen, verbose=0)
    
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test AUC: {test_auc:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    
    # Classification report
    class_names = ['NORMAL', 'PNEUMONIA']
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
               xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # ROC curve
    fpr, tpr, _ = roc_curve(y_true, predictions)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {test_auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True)
    plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Save evaluation metrics
    metrics = {
        'test_accuracy': float(test_acc),
        'test_auc': float(test_auc),
        'test_loss': float(test_loss)
    }
    
    os.makedirs('models', exist_ok=True)
    with open('models/test_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
    
    return metrics

def main():
    print("🫁 Pneumonia Detection Model Evaluation")
    print("=" * 50)
    
    # Check if we have a trained model
    stage1_model_path = 'models/pneumonia_model_stage1.h5'
    final_model_path = 'models/pneumonia_classifier_final.h5'
    
    model_path = None
    if os.path.exists(final_model_path):
        model_path = final_model_path
        print("✅ Found final trained model")
    elif os.path.exists(stage1_model_path):
        model_path = stage1_model_path
        print("✅ Found stage 1 model (will use for evaluation)")
    else:
        print("❌ No trained model found!")
        print("Please run the training first.")
        return
    
    # Load model
    print(f"📂 Loading model from: {model_path}")
    try:
        model = keras.models.load_model(model_path)
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Create data generators
    print("📊 Creating data generators...")
    train_gen, val_gen, test_gen = create_data_generators()
    
    print(f"Training samples: {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    print(f"Test samples: {test_gen.samples}")
    print(f"Class indices: {train_gen.class_indices}")
    
    # Evaluate model
    print("\n🔬 Starting model evaluation...")
    metrics = evaluate_model(model, test_gen)
    
    # Save the model as final if it was stage1
    if model_path == stage1_model_path:
        print(f"💾 Saving stage 1 model as final model...")
        model.save('models/pneumonia_classifier_final.h5')
        print("✅ Model saved as final")
    
    print("\n🎉 Evaluation completed successfully!")
    print(f"📊 Final test accuracy: {metrics['test_accuracy']:.4f}")
    print(f"📊 Final test AUC: {metrics['test_auc']:.4f}")
    
    print("\n📁 Generated files:")
    print("  - confusion_matrix.png")
    print("  - roc_curve.png") 
    print("  - models/test_metrics.json")
    print("  - models/pneumonia_classifier_final.h5")

if __name__ == "__main__":
    main()