"""
Pneumonia Detection Model Training Script for Kaggle Environment
Author: Your Name
Date: October 2025

This script is optimized for Kaggle notebooks and environments.
It includes automatic dataset detection and GPU optimization.
"""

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
import warnings
warnings.filterwarnings('ignore')

# Configure for Kaggle environment
def configure_gpu():
    """Configure GPU settings for optimal performance"""
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            # Enable memory growth
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"✓ GPU configured successfully. Found {len(gpus)} GPU(s)")
        except RuntimeError as e:
            print(f"GPU configuration error: {e}")
    else:
        print("⚠ No GPU found, using CPU")

# Set up for reproducibility
def set_seeds(seed=42):
    """Set random seeds for reproducibility"""
    tf.random.set_seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

class KagglePneumoniaClassifier:
    def __init__(self, data_dir='/kaggle/input', img_size=(224, 224), batch_size=32):
        """
        Initialize the classifier for Kaggle environment
        
        Args:
            data_dir: Path to dataset (default Kaggle input path)
            img_size: Input image dimensions
            batch_size: Training batch size
        """
        self.data_dir = data_dir
        self.img_size = img_size
        self.batch_size = batch_size
        self.model = None
        self.history = None
        
        # Auto-detect dataset structure in Kaggle
        self.dataset_path = self._find_dataset_path()
        print(f"📁 Dataset path: {self.dataset_path}")
        
    def _find_dataset_path(self):
        """Automatically find the chest X-ray dataset path in Kaggle"""
        possible_paths = [
            '/kaggle/input/chest-xray-pneumonia',
            '/kaggle/input/chest-xray-pneumonia/chest_xray',
            '/kaggle/input/chest_xray',
            '/kaggle/input/pneumonia-chest-xray',
            self.data_dir
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                # Check if it has train, val, test subdirectories
                subdirs = ['train', 'val', 'test']
                if all(os.path.exists(os.path.join(path, subdir)) for subdir in subdirs):
                    return path
                # Also check if chest_xray subdirectory exists
                chest_xray_path = os.path.join(path, 'chest_xray')
                if os.path.exists(chest_xray_path) and all(os.path.exists(os.path.join(chest_xray_path, subdir)) for subdir in subdirs):
                    return chest_xray_path
        
        print("⚠ Dataset not found in standard locations, using provided data_dir")
        return self.data_dir
        
    def analyze_dataset(self):
        """Analyze the dataset structure and class distribution"""
        print("📊 Dataset Analysis:")
        print("=" * 50)
        
        for split in ['train', 'val', 'test']:
            split_path = os.path.join(self.dataset_path, split)
            if os.path.exists(split_path):
                normal_count = len(os.listdir(os.path.join(split_path, 'NORMAL'))) if os.path.exists(os.path.join(split_path, 'NORMAL')) else 0
                pneumonia_count = len(os.listdir(os.path.join(split_path, 'PNEUMONIA'))) if os.path.exists(os.path.join(split_path, 'PNEUMONIA')) else 0
                total = normal_count + pneumonia_count
                
                print(f"{split.upper()} SET:")
                print(f"  • Normal: {normal_count} images")
                print(f"  • Pneumonia: {pneumonia_count} images")
                print(f"  • Total: {total} images")
                if total > 0:
                    print(f"  • Pneumonia ratio: {pneumonia_count/total:.2%}")
                print()
        
    def create_data_generators(self):
        """Create optimized data generators for Kaggle environment"""
        print("🔄 Creating data generators...")
        
        # Enhanced data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=25,
            width_shift_range=0.15,
            height_shift_range=0.15,
            horizontal_flip=True,
            zoom_range=0.15,
            shear_range=0.1,
            brightness_range=[0.8, 1.2],
            fill_mode='nearest'
        )
        
        # Only rescaling for validation and test
        val_test_datagen = ImageDataGenerator(rescale=1./255)
        
        # Create generators with error handling
        try:
            train_generator = train_datagen.flow_from_directory(
                os.path.join(self.dataset_path, 'train'),
                target_size=self.img_size,
                batch_size=self.batch_size,
                class_mode='binary',
                shuffle=True,
                seed=42
            )
            
            val_generator = val_test_datagen.flow_from_directory(
                os.path.join(self.dataset_path, 'val'),
                target_size=self.img_size,
                batch_size=self.batch_size,
                class_mode='binary',
                shuffle=False
            )
            
            test_generator = val_test_datagen.flow_from_directory(
                os.path.join(self.dataset_path, 'test'),
                target_size=self.img_size,
                batch_size=self.batch_size,
                class_mode='binary',
                shuffle=False
            )
            
            print("✓ Data generators created successfully")
            return train_generator, val_generator, test_generator
            
        except Exception as e:
            print(f"❌ Error creating data generators: {e}")
            raise
    
    def create_model(self, use_mixed_precision=True):
        """Create the model with DenseNet121 backbone optimized for Kaggle"""
        print("🏗 Building model architecture...")
        
        # Enable mixed precision for faster training
        if use_mixed_precision:
            policy = tf.keras.mixed_precision.Policy('mixed_float16')
            tf.keras.mixed_precision.set_global_policy(policy)
            print("✓ Mixed precision enabled")
        
        # Load pretrained DenseNet121
        base_model = DenseNet121(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )
        
        # Initially freeze base model
        base_model.trainable = False
        
        # Custom classifier head with dropout regularization
        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(512, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(256, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)),
            layers.Dropout(0.2),
            layers.Dense(1, activation='sigmoid', dtype='float32')  # Ensure float32 for mixed precision
        ])
        
        print(f"✓ Model created with {model.count_params():,} parameters")
        return model
    
    def compile_model(self, model, learning_rate=1e-3):
        """Compile the model with appropriate metrics and optimizer"""
        optimizer = keras.optimizers.Adam(
            learning_rate=learning_rate,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-07
        )
        
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                tf.keras.metrics.AUC(name='auc'),
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall')
            ]
        )
        print("✓ Model compiled successfully")
        return model
    
    def get_callbacks(self, stage='stage1'):
        """Get optimized callbacks for Kaggle environment"""
        callbacks = []
        
        # Model checkpoint
        if stage == 'stage1':
            filepath = '/kaggle/working/pneumonia_model_stage1.h5'
        else:
            filepath = '/kaggle/working/pneumonia_model_final.h5'
            
        callbacks.append(
            ModelCheckpoint(
                filepath,
                monitor='val_auc',
                save_best_only=True,
                mode='max',
                verbose=1,
                save_weights_only=False
            )
        )
        
        # Early stopping
        callbacks.append(
            EarlyStopping(
                monitor='val_loss',
                patience=7 if stage == 'stage2' else 5,
                restore_best_weights=True,
                verbose=1
            )
        )
        
        # Learning rate reduction
        callbacks.append(
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.3,
                patience=3,
                min_lr=1e-8,
                verbose=1,
                cooldown=2
            )
        )
        
        return callbacks
    
    def train_stage1(self, train_gen, val_gen, epochs=12):
        """Stage 1: Train classifier head with frozen backbone"""
        print("\n" + "="*60)
        print("🚀 STAGE 1: Training classifier head (frozen backbone)")
        print("="*60)
        
        self.model = self.create_model()
        self.model = self.compile_model(self.model, learning_rate=1e-3)
        
        callbacks = self.get_callbacks('stage1')
        
        history1 = self.model.fit(
            train_gen,
            epochs=epochs,
            validation_data=val_gen,
            callbacks=callbacks,
            verbose=1,
            workers=4,
            use_multiprocessing=True
        )
        
        print("✓ Stage 1 completed successfully")
        return history1
    
    def train_stage2(self, train_gen, val_gen, epochs=15):
        """Stage 2: Fine-tune with unfrozen backbone"""
        print("\n" + "="*60)
        print("🔥 STAGE 2: Fine-tuning (unfrozen backbone)")
        print("="*60)
        
        # Unfreeze the base model gradually
        self.model.layers[0].trainable = True
        
        # Freeze first few layers to prevent overfitting
        for layer in self.model.layers[0].layers[:100]:
            layer.trainable = False
        
        # Recompile with lower learning rate
        self.model = self.compile_model(self.model, learning_rate=5e-6)
        
        callbacks = self.get_callbacks('stage2')
        
        history2 = self.model.fit(
            train_gen,
            epochs=epochs,
            validation_data=val_gen,
            callbacks=callbacks,
            verbose=1,
            workers=4,
            use_multiprocessing=True
        )
        
        print("✓ Stage 2 completed successfully")
        return history2
    
    def evaluate_model(self, test_gen):
        """Comprehensive model evaluation"""
        print("\n" + "="*60)
        print("📊 MODEL EVALUATION")
        print("="*60)
        
        # Get predictions
        test_gen.reset()
        print("Generating predictions...")
        predictions = self.model.predict(test_gen, verbose=1)
        y_pred = (predictions > 0.5).astype(int)
        y_true = test_gen.classes
        
        # Calculate metrics
        test_loss, test_acc, test_auc, test_precision, test_recall = self.model.evaluate(test_gen, verbose=0)
        f1_score = 2 * (test_precision * test_recall) / (test_precision + test_recall)
        
        # Print results
        print(f"\n📈 TEST RESULTS:")
        print(f"  • Accuracy:  {test_acc:.4f}")
        print(f"  • AUC:       {test_auc:.4f}")
        print(f"  • Precision: {test_precision:.4f}")
        print(f"  • Recall:    {test_recall:.4f}")
        print(f"  • F1-Score:  {f1_score:.4f}")
        print(f"  • Loss:      {test_loss:.4f}")
        
        # Classification report
        class_names = ['NORMAL', 'PNEUMONIA']
        print("\n📋 CLASSIFICATION REPORT:")
        print(classification_report(y_true, y_pred, target_names=class_names))
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names,
                   cbar_kws={'label': 'Count'})
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=14)
        plt.xlabel('Predicted Label', fontsize=14)
        plt.tight_layout()
        plt.savefig('/kaggle/working/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # ROC curve
        fpr, tpr, _ = roc_curve(y_true, predictions)
        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, linewidth=3, label=f'ROC Curve (AUC = {test_auc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier')
        plt.xlabel('False Positive Rate', fontsize=14)
        plt.ylabel('True Positive Rate', fontsize=14)
        plt.title('ROC Curve', fontsize=16, fontweight='bold')
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('/kaggle/working/roc_curve.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Save metrics
        metrics = {
            'test_accuracy': float(test_acc),
            'test_auc': float(test_auc),
            'test_precision': float(test_precision),
            'test_recall': float(test_recall),
            'test_f1_score': float(f1_score),
            'test_loss': float(test_loss)
        }
        
        with open('/kaggle/working/test_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=4)
        
        return metrics
    
    def plot_training_history(self, history1, history2):
        """Plot comprehensive training history"""
        print("\n📊 Plotting training history...")
        
        # Combine histories
        metrics = ['accuracy', 'val_accuracy', 'loss', 'val_loss', 'auc', 'val_auc']
        combined_history = {}
        
        for metric in metrics:
            combined_history[metric] = history1.history[metric] + history2.history[metric]
        
        epochs_range = range(len(combined_history['accuracy']))
        stage1_epochs = len(history1.history['accuracy'])
        
        # Create comprehensive plot
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Training History', fontsize=20, fontweight='bold')
        
        # Accuracy
        axes[0,0].plot(epochs_range, combined_history['accuracy'], 'b-', linewidth=2, label='Training')
        axes[0,0].plot(epochs_range, combined_history['val_accuracy'], 'r-', linewidth=2, label='Validation')
        axes[0,0].axvline(x=stage1_epochs-0.5, color='green', linestyle='--', linewidth=2, label='Fine-tuning starts')
        axes[0,0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[0,0].set_xlabel('Epoch')
        axes[0,0].set_ylabel('Accuracy')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        
        # Loss
        axes[0,1].plot(epochs_range, combined_history['loss'], 'b-', linewidth=2, label='Training')
        axes[0,1].plot(epochs_range, combined_history['val_loss'], 'r-', linewidth=2, label='Validation')
        axes[0,1].axvline(x=stage1_epochs-0.5, color='green', linestyle='--', linewidth=2, label='Fine-tuning starts')
        axes[0,1].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[0,1].set_xlabel('Epoch')
        axes[0,1].set_ylabel('Loss')
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)
        
        # AUC
        axes[1,0].plot(epochs_range, combined_history['auc'], 'b-', linewidth=2, label='Training')
        axes[1,0].plot(epochs_range, combined_history['val_auc'], 'r-', linewidth=2, label='Validation')
        axes[1,0].axvline(x=stage1_epochs-0.5, color='green', linestyle='--', linewidth=2, label='Fine-tuning starts')
        axes[1,0].set_title('Model AUC', fontsize=14, fontweight='bold')
        axes[1,0].set_xlabel('Epoch')
        axes[1,0].set_ylabel('AUC')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
        
        # Learning rate (if available)
        axes[1,1].axis('off')
        
        plt.tight_layout()
        plt.savefig('/kaggle/working/training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, filepath='/kaggle/working/pneumonia_classifier_final.h5'):
        """Save the trained model"""
        self.model.save(filepath)
        print(f"✓ Model saved to {filepath}")


def main():
    """Main training pipeline for Kaggle environment"""
    print("🏥 PNEUMONIA DETECTION MODEL TRAINING")
    print("="*70)
    print("Optimized for Kaggle Environment")
    print("="*70)
    
    # Configure environment
    configure_gpu()
    set_seeds(42)
    
    # Initialize classifier (will auto-detect dataset)
    classifier = KagglePneumoniaClassifier(batch_size=32)
    
    # Analyze dataset
    classifier.analyze_dataset()
    
    # Create data generators
    train_gen, val_gen, test_gen = classifier.create_data_generators()
    
    print(f"\n📊 DATASET SUMMARY:")
    print(f"  • Training samples: {train_gen.samples}")
    print(f"  • Validation samples: {val_gen.samples}")
    print(f"  • Test samples: {test_gen.samples}")
    print(f"  • Class indices: {train_gen.class_indices}")
    
    # Training pipeline
    try:
        # Stage 1: Train classifier head
        history1 = classifier.train_stage1(train_gen, val_gen, epochs=12)
        
        # Stage 2: Fine-tune entire model
        history2 = classifier.train_stage2(train_gen, val_gen, epochs=15)
        
        # Plot training history
        classifier.plot_training_history(history1, history2)
        
        # Evaluate model
        metrics = classifier.evaluate_model(test_gen)
        
        # Save final model
        classifier.save_model()
        
        print("\n" + "="*70)
        print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
        print("="*70)
        print(f"📊 Final Results:")
        print(f"  • Test Accuracy: {metrics['test_accuracy']:.4f}")
        print(f"  • Test AUC:      {metrics['test_auc']:.4f}")
        print(f"  • Test F1-Score: {metrics['test_f1_score']:.4f}")
        print("="*70)
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        raise


# Kaggle notebook utilities
def display_sample_images(data_dir='/kaggle/input', n_samples=8):
    """Display sample images from the dataset"""
    import random
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle('Sample Images from Dataset', fontsize=16, fontweight='bold')
    
    classes = ['NORMAL', 'PNEUMONIA']
    colors = ['green', 'red']
    
    for i in range(n_samples):
        row = i // 4
        col = i % 4
        
        # Randomly select class and image
        class_name = random.choice(classes)
        class_color = colors[classes.index(class_name)]
        
        # Find a sample image
        class_path = None
        for split in ['train', 'val', 'test']:
            potential_path = os.path.join(data_dir, 'chest_xray', split, class_name)
            if os.path.exists(potential_path):
                class_path = potential_path
                break
        
        if class_path and os.listdir(class_path):
            img_name = random.choice(os.listdir(class_path))
            img_path = os.path.join(class_path, img_name)
            
            # Load and display image
            img = plt.imread(img_path)
            axes[row, col].imshow(img, cmap='gray' if len(img.shape) == 2 else None)
            axes[row, col].set_title(f'{class_name}', color=class_color, fontweight='bold')
            axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # For Kaggle notebooks, you might want to display sample images first
    # display_sample_images()
    
    # Run main training pipeline
    main()