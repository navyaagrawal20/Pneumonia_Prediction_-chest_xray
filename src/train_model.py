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

class PneumoniaClassifier:
    def __init__(self, data_dir, img_size=(224, 224), batch_size=32):
        self.data_dir = data_dir
        self.img_size = img_size
        self.batch_size = batch_size
        self.model = None
        self.history = None
        
    def create_data_generators(self):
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
            os.path.join(self.data_dir, 'train'),
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            shuffle=True,
            seed=42
        )
        
        val_generator = val_test_datagen.flow_from_directory(
            os.path.join(self.data_dir, 'val'),
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            shuffle=False
        )
        
        test_generator = val_test_datagen.flow_from_directory(
            os.path.join(self.data_dir, 'test'),
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            shuffle=False
        )
        
        return train_generator, val_generator, test_generator
    
    def create_model(self):
        """Create the model with DenseNet121 backbone"""
        # Load pretrained DenseNet121
        base_model = DenseNet121(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )
        
        # Freeze base model initially
        base_model.trainable = False
        
        # Add custom classifier head
        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(1, activation='sigmoid')  # Binary classification
        ])
        
        return model
    
    def compile_model(self, model, learning_rate=1e-3):
        """Compile the model with appropriate metrics"""
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        return model
    
    def train_stage1(self, train_gen, val_gen, epochs=10):
        """Stage 1: Train with frozen backbone"""
        print("Stage 1: Training classifier head with frozen backbone...")
        
        self.model = self.create_model()
        self.model = self.compile_model(self.model, learning_rate=1e-3)
        
        callbacks = [
            ModelCheckpoint(
                'models/pneumonia_model_stage1.h5',
                monitor='val_auc',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=3,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        history1 = self.model.fit(
            train_gen,
            epochs=epochs,
            validation_data=val_gen,
            callbacks=callbacks,
            verbose=1
        )
        
        return history1
    
    def train_stage2(self, train_gen, val_gen, epochs=10):
        """Stage 2: Fine-tune with unfrozen backbone"""
        print("Stage 2: Fine-tuning with unfrozen backbone...")
        
        # Unfreeze the base model
        self.model.layers[0].trainable = True
        
        # Recompile with lower learning rate
        self.model = self.compile_model(self.model, learning_rate=1e-5)
        
        callbacks = [
            ModelCheckpoint(
                'models/pneumonia_model_final.h5',
                monitor='val_auc',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=7,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=3,
                min_lr=1e-8,
                verbose=1
            )
        ]
        
        history2 = self.model.fit(
            train_gen,
            epochs=epochs,
            validation_data=val_gen,
            callbacks=callbacks,
            verbose=1
        )
        
        return history2
    
    def evaluate_model(self, test_gen):
        """Evaluate the model on test set"""
        print("Evaluating model on test set...")
        
        # Get predictions
        test_gen.reset()
        predictions = self.model.predict(test_gen)
        y_pred = (predictions > 0.5).astype(int)
        y_true = test_gen.classes
        
        # Calculate metrics
        test_loss, test_acc, test_auc = self.model.evaluate(test_gen, verbose=0)
        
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
        
        with open('models/test_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=4)
        
        return metrics
    
    def plot_training_history(self, history1, history2):
        """Plot training history"""
        # Combine histories
        acc = history1.history['accuracy'] + history2.history['accuracy']
        val_acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
        loss = history1.history['loss'] + history2.history['loss']
        val_loss = history1.history['val_loss'] + history2.history['val_loss']
        auc = history1.history['auc'] + history2.history['auc']
        val_auc = history1.history['val_auc'] + history2.history['val_auc']
        
        epochs_range = range(len(acc))
        stage1_epochs = len(history1.history['accuracy'])
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0,0].plot(epochs_range, acc, 'bo-', label='Training Accuracy')
        axes[0,0].plot(epochs_range, val_acc, 'ro-', label='Validation Accuracy')
        axes[0,0].axvline(x=stage1_epochs-0.5, color='g', linestyle='--', label='Fine-tuning starts')
        axes[0,0].set_title('Training and Validation Accuracy')
        axes[0,0].set_xlabel('Epochs')
        axes[0,0].set_ylabel('Accuracy')
        axes[0,0].legend()
        axes[0,0].grid(True)
        
        # Loss
        axes[0,1].plot(epochs_range, loss, 'bo-', label='Training Loss')
        axes[0,1].plot(epochs_range, val_loss, 'ro-', label='Validation Loss')
        axes[0,1].axvline(x=stage1_epochs-0.5, color='g', linestyle='--', label='Fine-tuning starts')
        axes[0,1].set_title('Training and Validation Loss')
        axes[0,1].set_xlabel('Epochs')
        axes[0,1].set_ylabel('Loss')
        axes[0,1].legend()
        axes[0,1].grid(True)
        
        # AUC
        axes[1,0].plot(epochs_range, auc, 'bo-', label='Training AUC')
        axes[1,0].plot(epochs_range, val_auc, 'ro-', label='Validation AUC')
        axes[1,0].axvline(x=stage1_epochs-0.5, color='g', linestyle='--', label='Fine-tuning starts')
        axes[1,0].set_title('Training and Validation AUC')
        axes[1,0].set_xlabel('Epochs')
        axes[1,0].set_ylabel('AUC')
        axes[1,0].legend()
        axes[1,0].grid(True)
        
        # Remove empty subplot
        axes[1,1].remove()
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, filepath):
        """Save the trained model"""
        self.model.save(filepath)
        print(f"Model saved to {filepath}")


def main():
    # Create directories if they don't exist
    os.makedirs('models', exist_ok=True)
    
    # Initialize classifier
    classifier = PneumoniaClassifier(data_dir='data', batch_size=32)
    
    # Create data generators
    train_gen, val_gen, test_gen = classifier.create_data_generators()
    
    print(f"Training samples: {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    print(f"Test samples: {test_gen.samples}")
    print(f"Class indices: {train_gen.class_indices}")
    
    # Stage 1: Train classifier head
    history1 = classifier.train_stage1(train_gen, val_gen, epochs=10)
    
    # Stage 2: Fine-tune entire model
    history2 = classifier.train_stage2(train_gen, val_gen, epochs=15)
    
    # Plot training history
    classifier.plot_training_history(history1, history2)
    
    # Evaluate model
    metrics = classifier.evaluate_model(test_gen)
    
    # Save final model 
    classifier.save_model('models/pneumonia_classifier_final.h5')
    
    print("Training completed successfully!")
    print(f"Final test accuracy: {metrics['test_accuracy']:.4f}")
    print(f"Final test AUC: {metrics['test_auc']:.4f}")


if __name__ == "__main__":
    main()