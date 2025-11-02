"""
CNN training script for Chest X-Ray Pneumonia dataset.
- Supports Kaggle (/kaggle/input/...) and local `data/` path
- Builds a small, effective CNN suitable for CPU/GPU training
- Two-stage training: optional (simple fine-tune)
- Saves model and evaluation artifacts (confusion matrix, ROC, metrics JSON)

Usage examples:
    python src/cnn_train.py --data_dir /kaggle/input/chest-xray-pneumonia/chest_xray --batch_size 32 --epochs 20
    python src/cnn_train.py --data_dir data/chest_xray --batch_size 16 --epochs 10

"""

import os
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc


def find_dataset_path(data_dir):
    # Accept explicit path or try common locations
    candidates = [data_dir, '/kaggle/input/chest-xray-pneumonia/chest_xray', '/kaggle/input/chest-xray-pneumonia', 'data', './data']
    for p in candidates:
        if p and os.path.exists(p):
            # Expect train/val/test
            if all(os.path.exists(os.path.join(p, s)) for s in ('train', 'val', 'test')):
                return p
            # Maybe the chest_xray subfolder
            cx = os.path.join(p, 'chest_xray')
            if os.path.exists(cx) and all(os.path.exists(os.path.join(cx, s)) for s in ('train', 'val', 'test')):
                return cx
    # Fallback
    return data_dir


def build_cnn(input_shape=(224,224,3)):
    """Build a moderately deep CNN for binary classification"""
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, (3,3), activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)

    x = layers.Conv2D(64, (3,3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)

    x = layers.Conv2D(128, (3,3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)

    x = layers.Conv2D(256, (3,3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(1, activation='sigmoid')(x)

    model = models.Model(inputs, outputs, name='simple_cnn')
    return model


def create_generators(dataset_path, img_size=(224,224), batch_size=32):
    # Augmentation for train
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.12,
        height_shift_range=0.12,
        shear_range=0.08,
        zoom_range=0.12,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    val_test_datagen = ImageDataGenerator(rescale=1./255)

    train_gen = train_datagen.flow_from_directory(
        os.path.join(dataset_path, 'train'),
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=True
    )

    val_gen = val_test_datagen.flow_from_directory(
        os.path.join(dataset_path, 'val'),
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False
    )

    test_gen = val_test_datagen.flow_from_directory(
        os.path.join(dataset_path, 'test'),
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False
    )

    return train_gen, val_gen, test_gen


def compile_model(model, lr=1e-3):
    opt = optimizers.Adam(learning_rate=lr)
    model.compile(optimizer=opt,
                  loss='binary_crossentropy',
                  metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
    return model


def get_callbacks(out_dir, stage='final'):
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, f'cnn_{stage}_best.h5')
    callbacks = [
        ModelCheckpoint(ckpt_path, monitor='val_auc', save_best_only=True, mode='max', verbose=1),
        EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-8, verbose=1)
    ]
    return callbacks


def evaluate_and_save(model, test_gen, out_dir):
    test_gen.reset()
    preds = model.predict(test_gen, verbose=1)
    y_pred = (preds > 0.5).astype(int).flatten()
    y_true = test_gen.classes

    loss, acc, auc_score = model.evaluate(test_gen, verbose=0)
    report = classification_report(y_true, y_pred, target_names=['NORMAL', 'PNEUMONIA'], output_dict=True)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['NORMAL','PNEUMONIA'], yticklabels=['NORMAL','PNEUMONIA'])
    plt.title('Confusion Matrix')
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'confusion_matrix.png'))
    plt.close()

    # ROC
    fpr, tpr, _ = roc_curve(y_true, preds)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6,6))
    plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.4f}')
    plt.plot([0,1],[0,1],'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'roc_curve.png'))
    plt.close()

    metrics = {
        'loss': float(loss),
        'accuracy': float(acc),
        'auc': float(auc_score),
        'classification_report': report
    }

    with open(os.path.join(out_dir, 'cnn_test_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    return metrics


def plot_history(history, out_dir):
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(history.history['accuracy'], label='train_acc')
    plt.plot(history.history['val_accuracy'], label='val_acc')
    plt.legend(); plt.title('Accuracy')

    plt.subplot(1,2,2)
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.legend(); plt.title('Loss')

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'training_history.png'))
    plt.close()


def main(args):
    dataset_path = find_dataset_path(args.data_dir)
    print(f"Using dataset at: {dataset_path}")

    out_dir = args.output_dir or ('/kaggle/working' if '/kaggle/' in dataset_path else 'models')
    os.makedirs(out_dir, exist_ok=True)

    train_gen, val_gen, test_gen = create_generators(dataset_path, img_size=(args.img_size, args.img_size), batch_size=args.batch_size)

    model = build_cnn(input_shape=(args.img_size, args.img_size, 3))
    print(model.summary())

    model = compile_model(model, lr=args.lr)

    callbacks = get_callbacks(out_dir, stage='final')

    print('\nStarting training...')
    history = model.fit(
        train_gen,
        epochs=args.epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )

    plot_history(history, out_dir)

    print('\nEvaluating on test set...')
    metrics = evaluate_and_save(model, test_gen, out_dir)
    print('Test metrics:', metrics)

    # Save final model
    final_path = os.path.join(out_dir, 'cnn_final_model.h5')
    model.save(final_path)
    print('Saved model to', final_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a simple CNN on Chest X-Ray dataset')
    parser.add_argument('--data_dir', type=str, default='data', help='Path to dataset root (train/val/test)')
    parser.add_argument('--img_size', type=int, default=224, help='Image size (square)')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--output_dir', type=str, default=None, help='Directory to save models and outputs')

    args = parser.parse_args()
    main(args)
