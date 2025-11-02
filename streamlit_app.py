import streamlit as st
import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image
import os
import json
from io import BytesIO
import base64

# Import our custom modules
from src.gradcam_visualization import GradCAMVisualizer

# Set page config
st.set_page_config(
    page_title="Pneumonia Detection System",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-card {
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        background-color: #f8f9fa;
        margin: 1rem 0;
    }
    .normal-prediction {
        border-left-color: #28a745;
        background-color: #d4edda;
    }
    .pneumonia-prediction {
        border-left-color: #dc3545;
        background-color: #f8d7da;
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

class StreamlitPneumoniaDetector:
    def __init__(self):
        self.model = None
        self.gradcam_visualizer = None
        self.model_loaded = False
        self.load_model()
    
    @st.cache_resource
    def load_model(_self):
        """Load the trained model"""
        model_path = 'models/pneumonia_cnn_best.h5'
        
        if os.path.exists(model_path):
            try:
                _self.model = keras.models.load_model(model_path)
                _self.gradcam_visualizer = GradCAMVisualizer(model_path)
                _self.model_loaded = True
                return True
            except Exception as e:
                st.error(f"Error loading model: {e}")
                return False
        else:
            st.warning("Model not found. Please train the model first.")
            return False
    
    def preprocess_image(self, image):
        """Preprocess uploaded image"""
        # Convert PIL image to numpy array
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Convert to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 4:  # RGBA
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        elif len(image.shape) == 3 and image.shape[2] == 3:  # RGB
            pass  # Already RGB
        else:  # Grayscale
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        # Resize to model input size
        image_resized = cv2.resize(image, (224, 224))
        
        # Normalize
        image_normalized = image_resized.astype(np.float32) / 255.0
        
        # Add batch dimension
        image_batch = np.expand_dims(image_normalized, axis=0)
        
        return image_batch, image_resized
    
    def predict(self, image):
        """Make prediction on image"""
        if not self.model_loaded:
            return None
        
        try:
            # Preprocess image
            processed_image, original_image = self.preprocess_image(image)
            
            # Get prediction
            prediction = self.model.predict(processed_image, verbose=0)[0][0]
            
            # Determine class
            predicted_class = 1 if prediction > 0.5 else 0
            class_names = ['NORMAL', 'PNEUMONIA']
            predicted_label = class_names[predicted_class]
            
            # Calculate confidence
            confidence = prediction if predicted_class == 1 else 1 - prediction
            
            return {
                'prediction': predicted_label,
                'confidence': float(confidence),
                'raw_score': float(prediction),
                'processed_image': original_image
            }
        except Exception as e:
            st.error(f"Prediction error: {e}")
            return None
    
    def generate_gradcam_visualization(self, image_path):
        """Generate Grad-CAM visualization"""
        if not self.model_loaded or not self.gradcam_visualizer:
            st.warning("Model or Grad-CAM visualizer not loaded")
            return None
        
        try:
            result = self.gradcam_visualizer.visualize_prediction(
                image_path, 
                save_path=None, 
                show_plot=False
            )
            if result is None:
                st.warning("Grad-CAM visualization returned None")
            return result
        except Exception as e:
            st.error(f"Grad-CAM error: {e}")
            import traceback
            st.code(traceback.format_exc())
            return None

# Initialize the detector
@st.cache_resource
def get_detector():
    return StreamlitPneumoniaDetector()

detector = get_detector()

# Main app
def main():
    # Header
    st.markdown('<h1 class="main-header">🫁 Pneumonia Detection System</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Controls")
        
        # Model status
        if detector.model_loaded:
            st.success("✅ Model Loaded Successfully")
            
            # Model info
            with st.expander("📊 Model Information"):
                if detector.model:
                    st.write(f"**Input Shape:** {detector.model.input_shape}")
                    st.write(f"**Output Shape:** {detector.model.output_shape}")
                    st.write(f"**Total Parameters:** {detector.model.count_params():,}")
                    st.write("**Architecture:** DenseNet121 + Custom Classifier")
        else:
            st.error("❌ Model Not Loaded")
            st.info("Please train the model first by running `python src/train_model.py`")
        
        st.divider()
        
        # Instructions
        st.header("📋 Instructions")
        st.markdown("""
        1. Upload a chest X-ray image
        2. Click 'Analyze Image'
        3. Review the prediction results
        4. Examine Grad-CAM visualization
        5. Consult healthcare professionals
        """)
        
        st.divider()
        
        # Disclaimer
        st.warning("""
        ⚠️ **Medical Disclaimer**
        
        This tool is for educational purposes only. 
        Do not use for actual medical diagnosis. 
        Always consult qualified healthcare professionals.
        """)
    
    # Main content
    if not detector.model_loaded:
        st.error("🚫 Model not available. Please train the model first.")
        st.code("python src/train_model.py", language="bash")
        return
    
    # File upload
    st.header("📤 Upload Chest X-Ray Image")
    uploaded_file = st.file_uploader(
        "Choose an X-ray image...",
        type=['png', 'jpg', 'jpeg'],
        help="Upload a chest X-ray image in PNG, JPG, or JPEG format"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📷 Uploaded Image")
            image = Image.open(uploaded_file)
            st.image(image, caption="Original X-Ray", use_column_width=True)
        
        # Analyze button
        if st.button("🔬 Analyze Image", type="primary"):
            with st.spinner("Analyzing image... Please wait"):
                # Make prediction
                result = detector.predict(image)
                
                if result:
                    with col2:
                        st.subheader("📊 Analysis Results")
                        
                        # Prediction result
                        prediction_class = "normal-prediction" if result['prediction'] == 'NORMAL' else "pneumonia-prediction"
                        
                        st.markdown(f"""
                        <div class="prediction-card {prediction_class}">
                            <h3>🎯 Prediction: {result['prediction']}</h3>
                            <p><strong>Confidence:</strong> {result['confidence']:.1%}</p>
                            <p><strong>Raw Score:</strong> {result['raw_score']:.6f}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Confidence meter
                        st.subheader("📈 Confidence Score")
                        confidence_percent = result['confidence']
                        st.progress(confidence_percent)
                        st.write(f"**{confidence_percent:.1%}** confidence in prediction")
                    
                    # Metrics in columns
                    st.subheader("📋 Detailed Metrics")
                    metric_col1, metric_col2, metric_col3 = st.columns(3)
                    
                    with metric_col1:
                        st.metric(
                            label="Prediction",
                            value=result['prediction'],
                            delta=None
                        )
                    
                    with metric_col2:
                        st.metric(
                            label="Confidence",
                            value=f"{result['confidence']:.1%}",
                            delta=None
                        )
                    
                    with metric_col3:
                        st.metric(
                            label="Raw Score",
                            value=f"{result['raw_score']:.3f}",
                            delta=None
                        )
                    
                    # Grad-CAM Visualization
                    st.subheader("🔥 Grad-CAM Visualization")
                    st.info("This heatmap shows which areas the AI focused on for its decision.")
                    
                    # Save temporary file for Grad-CAM
                    temp_path = "temp_upload.jpg"
                    image.save(temp_path)

                    try:
                        gradcam_result = detector.generate_gradcam_visualization(temp_path)

                        if not gradcam_result:
                            st.warning("Could not generate Grad-CAM visualization.")
                        else:
                            # Read original image from temp file
                            orig_bgr = cv2.imread(temp_path)
                            if orig_bgr is None:
                                st.warning("Could not read saved uploaded image for visualization.")
                            else:
                                orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)

                                # Prepare heatmap (assumes heatmap in range [0,1] or [0,255])
                                heatmap = gradcam_result.get('heatmap')
                                if heatmap is None:
                                    st.warning("Heatmap not available.")
                                else:
                                    # normalize heatmap to uint8 0-255
                                    hm = heatmap.copy()
                                    if hm.dtype != np.uint8:
                                        hm = np.uint8(255 * np.clip(hm, 0, 1))
                                    # colorize heatmap and convert to RGB
                                    hm_color = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
                                    hm_rgb = cv2.cvtColor(hm_color, cv2.COLOR_BGR2RGB)

                                    # Resize heatmap to match original if needed
                                    if hm_rgb.shape[:2] != orig_rgb.shape[:2]:
                                        hm_rgb = cv2.resize(hm_rgb, (orig_rgb.shape[1], orig_rgb.shape[0]))

                                    # UI: show original, heatmap, and dynamic overlay with alpha slider
                                    st.write("**Grad-CAM Visualizations (Interactive)**")
                                    slider_alpha = st.slider("Overlay intensity (heatmap)", 0.0, 1.0, 0.5, step=0.05)

                                    col_orig, col_hm, col_overlay = st.columns(3)

                                    with col_orig:
                                        st.caption("Original X-ray")
                                        st.image(orig_rgb, use_column_width=True)
                                        # download button for original
                                        orig_pil = Image.fromarray(orig_rgb)
                                        buf = BytesIO()
                                        orig_pil.save(buf, format="PNG")
                                        buf.seek(0)
                                        st.download_button("Download original", data=buf, file_name="xray_original.png", mime="image/png")

                                    with col_hm:
                                        st.caption("Grad-CAM Heatmap (Jet)")
                                        st.image(hm_rgb, use_column_width=True)
                                        # download heatmap
                                        hm_pil = Image.fromarray(hm_rgb)
                                        buf_hm = BytesIO()
                                        hm_pil.save(buf_hm, format="PNG")
                                        buf_hm.seek(0)
                                        st.download_button("Download heatmap", data=buf_hm, file_name="gradcam_heatmap.png", mime="image/png")

                                    with col_overlay:
                                        st.caption("Overlay (Original + Heatmap)")
                                        # create overlay dynamically
                                        overlay = cv2.addWeighted(orig_rgb.astype(np.uint8), 1.0 - slider_alpha,
                                                                  hm_rgb.astype(np.uint8), slider_alpha, 0)
                                        st.image(overlay, use_column_width=True)
                                        # download overlay
                                        overlay_pil = Image.fromarray(overlay)
                                        buf_ov = BytesIO()
                                        overlay_pil.save(buf_ov, format="PNG")
                                        buf_ov.seek(0)
                                        st.download_button("Download overlay", data=buf_ov, file_name="gradcam_overlay.png", mime="image/png")

                                    # Optional: show the static precomputed overlay if provided
                                    pre_overlay = gradcam_result.get('overlay')
                                    if pre_overlay is not None:
                                        st.markdown("**Note:** precomputed overlay provided by the visualizer (below).")
                                        st.image(pre_overlay, caption="Precomputed Overlay", use_column_width=True)

                    except Exception as e:
                        st.warning(f"Grad-CAM visualization failed: {e}")
                    finally:
                        # Clean up temporary file
                        if os.path.exists(temp_path):
                            os.remove(temp_path)
                    
                    # Additional information
                    st.subheader("ℹ️ Understanding the Results")
                    
                    if result['prediction'] == 'NORMAL':
                        st.success("""
                        **Normal Classification**
                        - The AI detected no signs of pneumonia in this X-ray
                        - The lung fields appear clear based on the model's analysis
                        - This does not rule out other conditions
                        """)
                    else:
                        st.error("""
                        **Pneumonia Detected**
                        - The AI detected potential signs of pneumonia
                        - The Grad-CAM heatmap shows areas of concern
                        - Immediate medical consultation is recommended
                        """)
                    
                    st.info("""
                    **Important Notes:**
                    - This is a preliminary AI analysis only
                    - Results should be confirmed by qualified radiologists
                    - The Grad-CAM visualization shows AI focus areas
                    - Always seek professional medical advice
                    """)
                
                else:
                    st.error("Failed to analyze the image. Please try again.")

# About page
def show_about():
    st.title("ℹ️ About Pneumonia Detection System")
    
    st.markdown("""
    ## 🔬 Overview
    This AI-powered system uses deep learning to analyze chest X-ray images and detect signs of pneumonia. 
    Built with state-of-the-art computer vision techniques, it provides rapid preliminary analysis.
    
    ## 🧠 Technology Stack
    - **Deep Learning Framework:** TensorFlow/Keras
    - **Architecture:** DenseNet121 with transfer learning
    - **Visualization:** Grad-CAM for interpretability
    - **Web Interface:** Streamlit
    - **Image Processing:** OpenCV, PIL
    
    ## 🎯 Features
    - **Binary Classification:** Normal vs Pneumonia
    - **Transfer Learning:** Pre-trained DenseNet121 backbone
    - **Two-stage Training:** Frozen backbone + fine-tuning
    - **Data Augmentation:** Rotation, shift, zoom, flip
    - **Grad-CAM Visualization:** Interpretable AI results
    - **Real-time Inference:** Fast prediction on uploaded images
    
    ## 📊 Model Architecture
    1. **Base Model:** DenseNet121 (ImageNet pre-trained)
    2. **Global Average Pooling**
    3. **Dense Layer (256 units) + Dropout**
    4. **Dense Layer (128 units) + Dropout**
    5. **Output Layer (1 unit, sigmoid activation)**
    
    ## ⚠️ Important Disclaimer
    **This tool is for educational and research purposes only.**
    - Do NOT use for actual medical diagnosis
    - Always consult qualified healthcare professionals
    - Results should be verified by radiologists
    - This is a preliminary screening tool only
    
    ## 📈 Performance Metrics
    The model is trained to optimize:
    - **Binary Cross-entropy Loss**
    - **Accuracy**
    - **AUC (Area Under Curve)**
    
    ## 🔥 Grad-CAM Visualization
    Gradient-weighted Class Activation Mapping helps understand:
    - Which regions the model focuses on
    - How the AI makes decisions
    - Potential areas of concern in X-rays
    """)

# Navigation
def main_app():
    # Page selection
    page = st.sidebar.selectbox("Navigate", ["🏠 Home", "ℹ️ About"])
    
    if page == "🏠 Home":
        main()
    else:
        show_about()

if __name__ == "__main__":
    main_app()