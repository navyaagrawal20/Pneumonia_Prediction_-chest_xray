import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import cv2
from tf_keras_vis.gradcam import Gradcam
from tf_keras_vis.utils.model_modifiers import ReplaceToLinear
from tf_keras_vis.utils.scores import CategoricalScore
import os

class GradCAMVisualizer:
    def __init__(self, model_path):
        self.model = keras.models.load_model(model_path)
        self.gradcam = None
        self._setup_gradcam()
        self.last_conv_layer = None
    
    def _setup_gradcam(self):
        """Setup Grad-CAM with the loaded model"""
        # Replace the final activation to linear for better gradients
        def model_modifier(m):
            m.layers[-1].activation = tf.keras.activations.linear
            return m
        
        # Create Grad-CAM instance
        self.gradcam = Gradcam(self.model, model_modifier=model_modifier)
        
        # Find and store the last convolutional layer
        self._find_last_conv_layer()
    
    def _find_last_conv_layer(self):
        """Find the last convolutional layer in the model"""
        # Try to find in the main model first
        for layer in reversed(self.model.layers):
            try:
                # Check if it's a Conv2D layer by class name
                if 'Conv2D' in type(layer).__name__ or 'conv' in layer.name.lower():
                    self.last_conv_layer = layer.name
                    print(f"✅ Found last conv layer: {self.last_conv_layer}")
                    return
            except Exception as e:
                pass
        
        # If not found, look in nested models (e.g., DenseNet, ResNet base)
        for layer in self.model.layers:
            if hasattr(layer, 'layers'):  # It's a nested model
                for nested_layer in reversed(layer.layers):
                    try:
                        if 'Conv2D' in type(nested_layer).__name__ or 'conv' in nested_layer.name.lower():
                            self.last_conv_layer = nested_layer.name
                            print(f"✅ Found last conv layer in nested model: {self.last_conv_layer}")
                            return
                    except Exception as e:
                        pass
        
        print("⚠️ Warning: No convolutional layer found!")
    
    def preprocess_image(self, image_path, target_size=(224, 224)):
        """Preprocess image for model input"""
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize image
        image_resized = cv2.resize(image, target_size)
        
        # Normalize
        image_normalized = image_resized.astype(np.float32) / 255.0
        
        # Add batch dimension
        image_batch = np.expand_dims(image_normalized, axis=0)
        
        return image_batch, image_resized
    
    def generate_gradcam(self, image_path, class_index=None, layer_name=None):
        """Generate Grad-CAM heatmap for given image with enhanced visibility"""
        # Preprocess image
        image_batch, original_image = self.preprocess_image(image_path)
        
        # Get prediction
        prediction = self.model.predict(image_batch, verbose=0)[0][0]
        predicted_class = 1 if prediction > 0.5 else 0
        
        # Use predicted class if not specified
        if class_index is None:
            class_index = predicted_class
        
        # Define score function for the predicted class
        def score_function(output):
            # For binary classification with sigmoid output
            # If predicting pneumonia (class 1), maximize the output
            # If predicting normal (class 0), minimize the output
            if class_index == 1:
                return output[:, 0]  # Pneumonia - maximize
            else:
                return 1.0 - output[:, 0]  # Normal - minimize
        
        # Use the pre-found layer or specified layer
        if layer_name is None:
            layer_name = self.last_conv_layer
        
        # If still no layer found, try to detect it again
        if layer_name is None:
            print("⚠️ Last conv layer was None, attempting to re-detect...")
            self._find_last_conv_layer()
            layer_name = self.last_conv_layer
        
        if layer_name is None:
            print("❌ Error: No convolutional layer found in the model!")
            # Return a blank heatmap instead of raising an error
            heatmap = np.zeros((224, 224))
            return heatmap, original_image, prediction, predicted_class
        
        print(f"Using layer: {layer_name} for class: {class_index} ({['NORMAL', 'PNEUMONIA'][class_index]})")
        
        try:
            # Generate Grad-CAM
            cam = self.gradcam(score_function, image_batch, penultimate_layer=layer_name)
            heatmap = cam[0]
            
            # Enhance the heatmap for better visibility
            heatmap = self._enhance_heatmap(heatmap)
            
        except Exception as e:
            print(f"Error generating Grad-CAM: {e}")
            # Fallback: create empty heatmap
            heatmap = np.zeros((7, 7))
        
        return heatmap, original_image, prediction, predicted_class
    
    def _enhance_heatmap(self, heatmap):
        """Enhance heatmap visibility using various techniques"""
        # Apply gamma correction for better contrast
        gamma = 0.5  # Lower gamma = more contrast in highlights
        heatmap_enhanced = np.power(heatmap, gamma)
        
        # Apply histogram equalization
        heatmap_uint8 = (heatmap_enhanced * 255).astype(np.uint8)
        heatmap_equalized = cv2.equalizeHist(heatmap_uint8)
        heatmap_enhanced = heatmap_equalized.astype(np.float32) / 255.0
        
        # Apply slight sharpening
        kernel = np.array([[-0.5, -0.5, -0.5],
                          [-0.5,  5.0, -0.5],
                          [-0.5, -0.5, -0.5]])
        heatmap_sharp = cv2.filter2D(heatmap_enhanced, -1, kernel)
        heatmap_sharp = np.clip(heatmap_sharp, 0, 1)
        
        return heatmap_sharp
    
    def overlay_heatmap(self, heatmap, original_image, alpha=0.6, use_custom_colormap=True):
        """Overlay heatmap on original image with enhanced visibility"""
        # Resize heatmap to match image size using cubic interpolation for smoother result
        heatmap_resized = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]), 
                                     interpolation=cv2.INTER_CUBIC)
        
        # Normalize heatmap with better contrast
        heatmap_min = heatmap_resized.min()
        heatmap_max = heatmap_resized.max()
        
        if heatmap_max - heatmap_min > 0:
            heatmap_normalized = (heatmap_resized - heatmap_min) / (heatmap_max - heatmap_min)
        else:
            heatmap_normalized = heatmap_resized
        
        # Apply threshold to focus on important areas (top 30%)
        threshold = np.percentile(heatmap_normalized, 70)
        heatmap_focused = np.where(heatmap_normalized > threshold, heatmap_normalized, 0)
        
        # Renormalize after thresholding
        if heatmap_focused.max() > 0:
            heatmap_focused = (heatmap_focused - heatmap_focused.min()) / (heatmap_focused.max() - heatmap_focused.min())
        
        if use_custom_colormap:
            # Create custom colormap: blue -> cyan -> yellow -> red
            # This provides better contrast than standard jet
            heatmap_colored = self._apply_custom_colormap(heatmap_focused)
        else:
            # Use standard jet colormap
            heatmap_colored = plt.cm.jet(heatmap_focused)[:, :, :3]
            heatmap_colored = (heatmap_colored * 255).astype(np.uint8)
        
        # Create a mask for high-attention areas
        mask = (heatmap_focused > 0.3).astype(np.float32)
        
        # Blend with variable alpha based on heatmap intensity
        # Higher intensity areas get more opacity
        alpha_map = alpha * heatmap_focused
        alpha_map = np.expand_dims(alpha_map, axis=2)
        
        # Overlay with intensity-based blending
        overlaid = (original_image * (1 - alpha_map) + heatmap_colored * alpha_map).astype(np.uint8)
        
        return overlaid, heatmap_normalized
    
    def _apply_custom_colormap(self, heatmap):
        """Apply custom colormap for better disease visibility"""
        # Create RGB heatmap
        heatmap_colored = np.zeros((*heatmap.shape, 3), dtype=np.uint8)
        
        # Blue to Cyan to Yellow to Red gradient
        # Low values: Blue (0, 0, 255)
        # Mid-low values: Cyan (0, 255, 255)
        # Mid-high values: Yellow (255, 255, 0)
        # High values: Red (255, 0, 0)
        
        for i in range(heatmap.shape[0]):
            for j in range(heatmap.shape[1]):
                val = heatmap[i, j]
                
                if val < 0.25:
                    # Blue to Cyan
                    t = val / 0.25
                    heatmap_colored[i, j] = [0, int(255 * t), 255]
                elif val < 0.5:
                    # Cyan to Green
                    t = (val - 0.25) / 0.25
                    heatmap_colored[i, j] = [0, 255, int(255 * (1 - t))]
                elif val < 0.75:
                    # Green to Yellow
                    t = (val - 0.5) / 0.25
                    heatmap_colored[i, j] = [int(255 * t), 255, 0]
                else:
                    # Yellow to Red
                    t = (val - 0.75) / 0.25
                    heatmap_colored[i, j] = [255, int(255 * (1 - t)), 0]
        
        return heatmap_colored
    
    def visualize_prediction(self, image_path, save_path=None, show_plot=True):
        """Create comprehensive visualization of prediction and Grad-CAM with enhanced visibility"""
        try:
            # Generate Grad-CAM
            heatmap, original_image, prediction, predicted_class = self.generate_gradcam(image_path)
            
            # Create overlay with enhanced visibility
            overlaid, heatmap_normalized = self.overlay_heatmap(heatmap, original_image, alpha=0.6, use_custom_colormap=True)
            
            # Create a second overlay with higher alpha for clearer visibility
            overlaid_strong, _ = self.overlay_heatmap(heatmap, original_image, alpha=0.8, use_custom_colormap=True)
            
            # Class names
            class_names = ['NORMAL', 'PNEUMONIA']
            predicted_label = class_names[predicted_class]
            confidence = prediction if predicted_class == 1 else 1 - prediction
            
            # Create comprehensive visualization with 2x3 grid
            fig = plt.figure(figsize=(16, 10))
            gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
            
            # Original image
            ax1 = fig.add_subplot(gs[0, 0])
            ax1.imshow(original_image)
            ax1.set_title('Original X-ray', fontsize=14, fontweight='bold')
            ax1.axis('off')
            
            # Pure Heatmap with custom colormap
            ax2 = fig.add_subplot(gs[0, 1])
            im = ax2.imshow(heatmap_normalized, cmap='hot', interpolation='bilinear')
            ax2.set_title('Attention Heatmap (Hot)', fontsize=14, fontweight='bold')
            ax2.axis('off')
            cbar = plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
            cbar.set_label('Attention Intensity', rotation=270, labelpad=20)
            
            # Moderate overlay
            ax3 = fig.add_subplot(gs[0, 2])
            ax3.imshow(overlaid)
            ax3.set_title('Overlay (60% blend)', fontsize=14, fontweight='bold')
            ax3.axis('off')
            
            # Strong overlay for clear visibility
            ax4 = fig.add_subplot(gs[1, 0])
            ax4.imshow(overlaid_strong)
            ax4.set_title('Enhanced Overlay (80% blend)', fontsize=14, fontweight='bold')
            ax4.axis('off')
            
            # Thresholded heatmap showing only high-attention areas
            ax5 = fig.add_subplot(gs[1, 1])
            threshold = np.percentile(heatmap_normalized, 80)
            heatmap_thresholded = np.where(heatmap_normalized > threshold, heatmap_normalized, 0)
            ax5.imshow(heatmap_thresholded, cmap='Reds', interpolation='bilinear')
            ax5.set_title('High Attention Areas (Top 20%)', fontsize=14, fontweight='bold')
            ax5.axis('off')
            
            # Prediction info with detailed statistics
            ax6 = fig.add_subplot(gs[1, 2])
            ax6.axis('off')
            
            # Add prediction details
            info_text = f"""
PREDICTION RESULTS

Class: {predicted_label}
Confidence: {confidence:.1%}
Raw Score: {prediction:.6f}
Threshold: 0.5

HEATMAP STATISTICS

Max Attention: {heatmap_normalized.max():.3f}
Mean Attention: {heatmap_normalized.mean():.3f}
Std Dev: {heatmap_normalized.std():.3f}

INTERPRETATION

{"⚠️ Model detected pneumonia patterns" if predicted_class == 1 else "✓ No pneumonia patterns detected"}

Red areas = High attention
Yellow areas = Moderate attention
Blue/Dark areas = Low attention
            """
            
            ax6.text(0.1, 0.95, info_text, transform=ax6.transAxes,
                    fontsize=11, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                    family='monospace')
            
            # Main title
            fig.suptitle(f'Pneumonia Detection - Grad-CAM Analysis\n{os.path.basename(image_path)}', 
                        fontsize=18, fontweight='bold', y=0.98)
            
            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
                print(f"✅ Enhanced visualization saved to {save_path}")
            
            if show_plot:
                plt.show()
            else:
                plt.close()
            
            return {
                'prediction': predicted_label,
                'confidence': float(confidence),
                'raw_score': float(prediction),
                'heatmap': heatmap_normalized,
                'overlay': overlaid,
                'heatmap_stats': {
                    'max': float(heatmap_normalized.max()),
                    'mean': float(heatmap_normalized.mean()),
                    'std': float(heatmap_normalized.std())
                }
            }
            
        except Exception as e:
            print(f"❌ Error visualizing {image_path}: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
    
    def batch_visualize(self, image_folder, output_folder, max_images=10):
        """Visualize multiple images and save results"""
        os.makedirs(output_folder, exist_ok=True)
        
        # Get image files
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            image_files.extend(glob.glob(os.path.join(image_folder, ext)))
        
        image_files = image_files[:max_images]
        
        results = []
        for i, image_path in enumerate(image_files):
            print(f"Processing {i+1}/{len(image_files)}: {os.path.basename(image_path)}")
            
            save_path = os.path.join(output_folder, f"gradcam_{i+1}_{os.path.basename(image_path)}")
            result = self.visualize_prediction(image_path, save_path, show_plot=False)
            
            if result:
                result['image_path'] = image_path
                results.append(result)
        
        return results


def main():
    """Example usage of GradCAM visualizer"""
    model_path = 'models/pneumonia_classifier_final.h5'
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Please train the model first using train_model.py")
        return
    
    # Initialize visualizer
    visualizer = GradCAMVisualizer(model_path)
    
    # Example: visualize a few test images
    test_normal_dir = 'data/test/NORMAL'
    test_pneumonia_dir = 'data/test/PNEUMONIA'
    
    # Visualize a normal case
    if os.path.exists(test_normal_dir):
        normal_images = [f for f in os.listdir(test_normal_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if normal_images:
            normal_path = os.path.join(test_normal_dir, normal_images[0])
            print("Analyzing NORMAL case:")
            visualizer.visualize_prediction(normal_path, 'gradcam_normal_example.png')
    
    # Visualize a pneumonia case
    if os.path.exists(test_pneumonia_dir):
        pneumonia_images = [f for f in os.listdir(test_pneumonia_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if pneumonia_images:
            pneumonia_path = os.path.join(test_pneumonia_dir, pneumonia_images[0])
            print("Analyzing PNEUMONIA case:")
            visualizer.visualize_prediction(pneumonia_path, 'gradcam_pneumonia_example.png')


if __name__ == "__main__":
    import glob
    main()