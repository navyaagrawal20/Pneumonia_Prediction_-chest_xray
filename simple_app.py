from flask import Flask, request, render_template, jsonify, send_from_directory
import os
import base64
from io import BytesIO
from PIL import Image
import numpy as np
import cv2

# Only import TensorFlow when needed to avoid conflicts
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create upload directory
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables for model loading
model = None
model_loaded = False

def load_model_lazy():
    """Load model only when needed"""
    global model, model_loaded
    
    if model is not None:
        return True
    
    try:
        import tensorflow as tf
        from tensorflow import keras
        
        model_path = 'models/pneumonia_classifier_final.h5'
        if os.path.exists(model_path):
            model = keras.models.load_model(model_path)
            model_loaded = True
            print("✅ Model loaded successfully")
            return True
        else:
            print("❌ Model file not found")
            return False
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

def preprocess_image(image_path):
    """Preprocess image for prediction"""
    try:
        # Read and convert image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("Could not load image")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (224, 224))
        image = image.astype(np.float32) / 255.0
        image = np.expand_dims(image, axis=0)
        
        return image
    except Exception as e:
        raise ValueError(f"Image preprocessing failed: {e}")

def predict_image(image_path):
    """Make prediction on image"""
    try:
        if not load_model_lazy():
            return {'error': 'Model not available', 'success': False}
        
        # Preprocess image
        processed_image = preprocess_image(image_path)
        
        # Get prediction
        prediction = model.predict(processed_image, verbose=0)[0][0]
        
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
            'success': True
        }
    except Exception as e:
        return {
            'error': str(e),
            'success': False
        }

@app.route('/')
def index():
    """Main page"""
    # Check if model exists
    model_exists = os.path.exists('models/pneumonia_classifier_final.h5')
    return render_template('index.html', model_loaded=model_exists)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request"""
    try:
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No file uploaded'
            })
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'No file selected'
            })
        
        # Validate file type
        allowed_extensions = {'png', 'jpg', 'jpeg'}
        if not ('.' in file.filename and 
                file.filename.rsplit('.', 1)[1].lower() in allowed_extensions):
            return jsonify({
                'success': False,
                'error': 'Invalid file type. Please upload PNG, JPG, or JPEG files.'
            })
        
        # Save uploaded file
        filename = f"upload_{len(os.listdir(app.config['UPLOAD_FOLDER']))}_{file.filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Make prediction
        result = predict_image(filepath)
        
        if result['success']:
            return jsonify({
                'success': True,
                'prediction': result['prediction'],
                'confidence': result['confidence'],
                'raw_score': result['raw_score'],
                'image_url': f'/static/uploads/{filename}',
                'gradcam_url': None,  # Disable Grad-CAM for now to avoid conflicts
                'gradcam_available': False
            })
        else:
            return jsonify(result)
            
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Server error: {str(e)}'
        })

@app.route('/static/uploads/<filename>')
def uploaded_file(filename):
    """Serve uploaded files"""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/about')
def about():
    """About page with model information"""
    model_info = {}
    model_exists = os.path.exists('models/pneumonia_classifier_final.h5')
    
    if model_exists:
        model_info = {
            'input_shape': '(None, 224, 224, 3)',
            'output_shape': '(None, 1)',
            'architecture': 'DenseNet121 + Custom Classifier'
        }
    
    return render_template('about.html', model_info=model_info, model_loaded=model_exists)

if __name__ == '__main__':
    print("🫁 Starting Pneumonia Detection Flask App...")
    model_exists = os.path.exists('models/pneumonia_classifier_final.h5')
    print(f"Model available: {model_exists}")
    
    # Run with simplified configuration to avoid reloading issues
    app.run(debug=False, host='127.0.0.1', port=5000, threaded=True)