# train_cnn_pneumonia.py
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import os
import json
from collections import Counter

# Reproducibility
tf.random.set_seed(42)
np.random.seed(42)


class PneumoniaCNNClassifier:
    def __init__(self, data_dir, img_size=(224, 224), batch_size=32):
        self.data_dir = data_dir
        self.img_size = img_size
        self.batch_size = batch_size
        self.model = None
        self.history = None

    def create_data_generators(self):
        """Create data generators with augmentation for training and simple rescaling for val/test"""
        train_datagen = ImageDataGenerator(
            rescale=1.0 / 255.0,
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.05,
            zoom_range=0.1,
            brightness_range=(0.8, 1.2),
            horizontal_flip=True,
            fill_mode='nearest'
        )

        val_test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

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

    def compute_class_weights(self, train_generator):
        """Compute class weights to mitigate class imbalance."""
        counter = Counter(train_generator.classes)
        # classes are 0 and 1
        max_count = float(max(counter.values()))
        class_weight = {cls: max_count / count for cls, count in counter.items()}
        print(f"Class distribution: {counter}, class_weight: {class_weight}")
        return class_weight

    def conv_block(self, x, filters, kernel_size=3, strides=1, use_se=False):
        """A conv -> BN -> ReLU block with optional residual downsample (if strides>1)."""
        x = layers.Conv2D(filters, kernel_size, padding='same', strides=strides, use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.Conv2D(filters, kernel_size, padding='same', strides=1, use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        return x

    def create_model(self):
        """Create a compact but expressive CNN for chest X-ray classification."""
        input_shape = (*self.img_size, 3)
        inputs = keras.Input(shape=input_shape)

        # Stem
        x = layers.Conv2D(32, 3, padding='same', strides=1, use_bias=False)(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)

        # Block 1
        b1 = self.conv_block(x, 32)
        x = layers.Add()([x, b1])
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.15)(x)

        # Block 2
        b2 = self.conv_block(x, 64)
        shortcut = layers.Conv2D(64, 1, padding='same', use_bias=False)(x)
        shortcut = layers.BatchNormalization()(shortcut)
        x = layers.Add()([shortcut, b2])
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.2)(x)

        # Block 3
        b3 = self.conv_block(x, 128)
        shortcut = layers.Conv2D(128, 1, padding='same', use_bias=False)(x)
        shortcut = layers.BatchNormalization()(shortcut)
        x = layers.Add()([shortcut, b3])
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.25)(x)

        # Block 4
        b4 = self.conv_block(x, 256)
        shortcut = layers.Conv2D(256, 1, padding='same', use_bias=False)(x)
        shortcut = layers.BatchNormalization()(shortcut)
        x = layers.Add()([shortcut, b4])
        x = layers.GlobalAveragePooling2D()(x)

        # Head
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(1, activation='sigmoid')(x)  # Binary

        model = keras.Model(inputs, outputs, name='custom_cxr_cnn')
        return model

    def compile_model(self, model, learning_rate=1e-3):
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        return model

    def train(self, train_gen, val_gen, epochs_stage1=15, epochs_stage2=10):
        """Full training pipeline with optional fine-tuning (here fine-tuning means lower LR runs)"""
        # Build model
        self.model = self.create_model()
        self.model = self.compile_model(self.model, learning_rate=1e-3)

        # Print model summary for debugging
        self.model.summary()

        # compute class weights to handle imbalance
        class_weight = self.compute_class_weights(train_gen)

        # callbacks
        os.makedirs('models', exist_ok=True)
        cb_stage1 = [
            ModelCheckpoint('models/pneumonia_cnn_stage1.h5', monitor='val_auc', mode='max', save_best_only=True, verbose=1),
            EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-7, verbose=1)
        ]

        print("Starting Stage 1 training (higher LR)...")
        history1 = self.model.fit(
            train_gen,
            epochs=epochs_stage1,
            validation_data=val_gen,
            class_weight=class_weight,
            callbacks=cb_stage1,
            verbose=1
        )

        # Stage 2: continue training with lower learning rate to refine
        self.model = self.compile_model(self.model, learning_rate=1e-5)
        cb_stage2 = [
            ModelCheckpoint('models/pneumonia_cnn_final.h5', monitor='val_auc', mode='max', save_best_only=True, verbose=1),
            EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-8, verbose=1)
        ]

        print("Starting Stage 2 training (lower LR fine-tuning)...")
        history2 = self.model.fit(
            train_gen,
            epochs=epochs_stage2,
            validation_data=val_gen,
            class_weight=class_weight,
            callbacks=cb_stage2,
            verbose=1
        )

        # Save history for plotting
        self.history = (history1, history2)
        return history1, history2

    def evaluate_model(self, test_gen):
        """Evaluate and produce metrics + plots (confusion matrix + ROC)"""
        print("Evaluating on test set...")
        test_gen.reset()
        predictions = self.model.predict(test_gen, verbose=0)
        y_pred = (predictions > 0.5).astype(int).reshape(-1)
        y_true = test_gen.classes

        # Evaluate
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
        plt.figure(figsize=(7, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig('confusion_matrix_cnn.png', dpi=300, bbox_inches='tight')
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
        plt.savefig('roc_curve_cnn.png', dpi=300, bbox_inches='tight')
        plt.show()

        metrics = {'test_accuracy': float(test_acc), 'test_auc': float(test_auc), 'test_loss': float(test_loss)}
        with open('models/test_metrics_cnn.json', 'w') as f:
            json.dump(metrics, f, indent=4)

        return metrics

    def save_model(self, filepath='models/pneumonia_cnn_saved.h5'):
        self.model.save(filepath)
        print(f"Model saved to {filepath}")


def main():
    os.makedirs('models', exist_ok=True)
    classifier = PneumoniaCNNClassifier(data_dir='data', batch_size=32, img_size=(224, 224))

    train_gen, val_gen, test_gen = classifier.create_data_generators()
    print(f"Train samples: {train_gen.samples}, Val samples: {val_gen.samples}, Test samples: {test_gen.samples}")
    print(f"Class indices: {train_gen.class_indices}")

    # Train
    history1, history2 = classifier.train(train_gen, val_gen, epochs_stage1=15, epochs_stage2=10)

    # Evaluate
    metrics = classifier.evaluate_model(test_gen)

    # Save final model
    classifier.save_model('models/pneumonia_cnn_final.h5')

    print("Finished training.")
    print(f"Final test accuracy: {metrics['test_accuracy']:.4f}")
    print(f"Final test AUC: {metrics['test_auc']:.4f}")


if __name__ == "__main__":
    main()
