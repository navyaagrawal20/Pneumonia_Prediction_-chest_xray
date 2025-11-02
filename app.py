from flask import Flask, request, render_template, jsonify, send_from_directory
import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2
import os
import base64
from io import BytesIO
from PIL import Image
import matplotlib.pyplot as plt
from src.gradcam_visualization import GradCAMVisualizer
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create upload directory
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

class PneumoniaPredictor:
    def __init__(self, model_path):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}")
        
        self.model = keras.models.load_model(model_path)
        self.gradcam_visualizer = GradCAMVisualizer(model_path)
        
    def is_probably_xray(self, image_path):
        """Quick heuristic to determine whether an image looks like a chest X-ray.

        Heuristics used:
        - Image must be large enough (>100px in both dims)
        - Image should be largely grayscale (most pixels have low channel differences)
        - Grayscale image should have reasonable contrast (std dev > threshold)

        Returns: (True, None) if likely X-ray else (False, reason_string)
        """
        try:
            img = cv2.imread(image_path)
            if img is None:
                return False, "Could not read image"

            h, w = img.shape[:2]
            if min(h, w) < 100:
                return False, "Image is too small to be a chest X-ray"

            # Compute per-pixel channel difference (max-min across channels)
            diff = img.max(axis=2).astype(np.int16) - img.min(axis=2).astype(np.int16)
            gray_like_ratio = np.mean(diff < 15)

            # If less than 60% of pixels are near-gray, it's likely a color photo
            if gray_like_ratio < 0.6:
                return False, "Uploaded image appears to be a color photo (not a grayscale X-ray)"

            # Compute grayscale contrast
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            std = float(np.std(gray))
            if std < 18:
                return False, "Image has very low contrast and looks unlike a radiograph"

            # Aspect ratio check: chest X-rays are often portrait orientation
            aspect = h / float(w)
            if aspect < 0.6 or aspect > 2.0:
                # not a strict failure; warn if extreme
                return False, "Image aspect ratio is unusual for a chest X-ray"

            return True, None
        except Exception as e:
            return False, f"Validation error: {e}"
        
    def preprocess_image(self, image_path):
        """Preprocess image for prediction"""
        # Read and convert image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("Could not load image")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (224, 224))
        image = image.astype(np.float32) / 255.0
        image = np.expand_dims(image, axis=0)
        
        return image
    
    def predict(self, image_path):
        """Make prediction on image"""
        try:
            # Preprocess image
            processed_image = self.preprocess_image(image_path)
            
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
                'success': True
            }
        except Exception as e:
            return {
                'error': str(e),
                'success': False
            }
    
    def generate_gradcam(self, image_path, output_path):
        """Generate Grad-CAM visualization"""
        try:
            result = self.gradcam_visualizer.visualize_prediction(
                image_path, 
                save_path=output_path, 
                show_plot=False
            )
            return result is not None
        except Exception as e:
            print(f"Grad-CAM error: {e}")
            return False

    def get_suggestions(self, prediction_label, confidence):
        """Return template-based health suggestions based on prediction.

        This is a rules/templated 'NLP' approach (no external LLM).
        """
        suggestions = {
            'NORMAL': {
                'title': 'No pneumonia detected — general lung health tips',
                'summary': 'No signs of pneumonia were detected in the image. Maintain healthy lungs with the following measures.',
                'measures': [
                    'Avoid smoking and exposure to second-hand smoke',
                    'Practice good hand hygiene to reduce infection risk',
                    'Maintain up-to-date vaccinations (influenza, pneumococcal where appropriate)',
                    'Stay physically active and maintain a balanced diet rich in antioxidants',
                    'Seek medical advice if respiratory symptoms (fever, cough, breathlessness) develop'
                ],
                'dietary_recommendations': {
                    'goal': 'Maintain lung and immune health',
                    'focus_on': [
                        'Fruits and vegetables high in vitamin C and antioxidants (citrus, berries, leafy greens)',
                        'Lean proteins to support immune function (chicken, fish, legumes)',
                        'Whole grains for sustained energy (brown rice, oats, quinoa)',
                        'Healthy fats (olive oil, nuts, seeds) and omega-3 sources (fatty fish)'
                    ],
                    'avoid': ['Excessive processed foods, high-sugar drinks, and heavy fried foods']
                },
                'sample_meal_plan': {
                    'day_1': ['Oat porridge with berries and walnuts', 'Grilled chicken salad with mixed greens', 'Steamed fish with quinoa and roasted vegetables'],
                    'day_2': ['Greek yogurt with fruit and honey', 'Lentil soup and wholegrain bread', 'Stir-fried vegetables with tofu and brown rice']
                },
                'detailed': 'Your image looked clear of pneumonia signs. Continue routine preventive care and consult your physician for any new symptoms.'
            },
            'PNEUMONIA': {
                'title': 'Pneumonia detected — suggested next steps',
                'summary': 'Signs consistent with pneumonia were detected. Please use the following guidance and consult a healthcare professional immediately.',
                'measures': [
                    'Seek immediate medical evaluation — imaging and a physical exam are needed',
                    'Follow prescribed antibiotics if a bacterial cause is suspected',
                    'Rest, stay hydrated, and monitor oxygen saturation if available',
                    'Hospitalization may be required for severe cases (difficulty breathing, low oxygen)',
                    'Avoid self-medicating — follow a clinician\'s guidance'
                ],
                'dietary_recommendations': {
                    'goal': 'Support recovery, maintain energy and hydration, and provide immune-supporting nutrients',
                    'focus_on': [
                        'High-quality protein (eggs, lean poultry, fish, legumes) to help tissue repair',
                        'Easily digestible carbohydrates (soft rice, porridge) to provide energy',
                        'Hydrating foods and fluids (broths, soups, oral rehydration solutions)',
                        'Foods rich in vitamin C, zinc, and vitamin D where appropriate (citrus, nuts, fortified dairy)'
                    ],
                    'avoid': ['Alcohol, heavy fried meals, and overly spicy foods that may irritate the throat or stomach']
                },
                'sample_meal_plan': {
                    'recovery_day_1': ['Clear chicken broth, mashed banana, plain toast'],
                    'recovery_day_2': ['Vegetable soup with soft-cooked lentils, yogurt', 'Baked fish and steamed carrots (small portions)']
                },
                'detailed': 'This automated tool indicates possible pneumonia. Confirmatory clinical evaluation including chest X-ray review by a radiologist, blood tests, and possibly sputum cultures are recommended. Treatment depends on cause (bacterial vs viral) and severity.'
            }
        }

        label = prediction_label.upper() if prediction_label else 'NORMAL'
        chosen = suggestions.get(label, suggestions['NORMAL'])
        # Add confidence context
        chosen['confidence'] = float(confidence)
        # Generate a simple textual suggestion (templated)
        chosen['advice_text'] = f"{chosen['summary']} Confidence: {chosen['confidence']:.2%}. {chosen['detailed']}"
        return chosen

    def answer_question(self, question):
        """Very small keyword-based Q&A helper for common patient questions.

        This is NOT an LLM. It matches keywords to canned answers.
        """
        q = question.lower().strip()
        if not q:
            return 'Please ask a question about pneumonia prevention, treatment, or symptoms.'

        if 'fever' in q or 'temperature' in q:
            return 'Fever can accompany pneumonia. Control fever with paracetamol/acetaminophen per dosing guidance and seek care if high or prolonged.'
        if 'antibiotic' in q or 'antibiotics' in q:
            return 'Antibiotics are used for suspected bacterial pneumonia and should only be taken if prescribed by a physician after evaluation.'
        if 'oxygen' in q or 'saturation' in q:
            return 'If you have access to a pulse oximeter, seek care if oxygen saturation falls below 92% or if you experience severe breathlessness.'
        if 'vaccine' in q or 'vaccination' in q:
            return 'Vaccination against influenza and pneumococcus reduces risk of serious respiratory infections; discuss eligibility with your doctor.'
        if 'diet' in q or 'meal' in q or 'nutrition' in q or 'food' in q:
            return ('Good nutrition supports recovery and immune function. Focus on high-quality proteins (eggs, fish, lean poultry, legumes), ' \
                    'plenty of fruits and vegetables for vitamins and antioxidants, adequate fluids (water, broths), and small frequent meals if appetite is low.')
        if 'protein' in q:
            return 'Aim for easy-to-digest protein sources such as eggs, yogurt, poultry, fish, and legumes. Protein supports healing and immune function.'
        if 'hydrate' in q or 'hydration' in q or 'fluids' in q:
            return 'Hydration is key during respiratory infections. Drink water, oral rehydration solutions, and warm broths. Avoid excessive caffeine and alcohol.'
        if 'vitamin d' in q or 'vitamin' in q or 'supplement' in q:
            return 'Supplements (vitamin D, zinc, vitamin C) may be helpful in some cases but should be used under medical advice—discuss with your healthcare provider.'
        if 'home' in q or 'rest' in q or 'isolation' in q:
            return 'Rest, fluids, and limit contact with others while symptomatic are reasonable; seek medical advice to determine need for isolation or testing.'

        # Fallback
        return 'I can help with basic guidance on symptoms, prevention, vaccination, and treatment—please ask about one of those topics.'

# Initialize predictor
try:
    # Use a portable path to avoid backslash escape issues on Windows
    # First try the specific model in the models directory relative to this file
    default_model_path = os.path.join(os.path.dirname(__file__), 'models', 'pneumonia_cnn_best.h5')
    # Fallback to a common relative path
    if os.path.exists(default_model_path):
        model_path_to_load = default_model_path
    else:
        model_path_to_load = os.path.join(os.path.dirname(__file__), 'models', 'pneumonia_classifier_final.h5')

    predictor = PneumoniaPredictor(model_path_to_load)
    model_loaded = True
except Exception as e:
    print(f"Error loading model: {e}")
    model_loaded = False
    predictor = None

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html', model_loaded=model_loaded)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request"""
    if not model_loaded:
        return jsonify({
            'success': False,
            'error': 'Model not loaded. Please train the model first.'
        })
    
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
        
        # Validate that the uploaded image resembles a chest X-ray
        is_xray, reason = predictor.is_probably_xray(filepath)
        if not is_xray:
            # Remove the uploaded file (optional)
            try:
                os.remove(filepath)
            except Exception:
                pass

            return jsonify({
                'success': False,
                'error': 'Uploaded image does not appear to be a chest X-ray.',
                'reason': reason
            })
        
        # Make prediction
        result = predictor.predict(filepath)
        
        if result['success']:
            # Generate Grad-CAM visualization
            gradcam_filename = f"gradcam_{filename}"
            gradcam_path = os.path.join(app.config['UPLOAD_FOLDER'], gradcam_filename)
            
            gradcam_success = predictor.generate_gradcam(filepath, gradcam_path)
            # Add NLP-like suggestions
            suggestions = predictor.get_suggestions(result['prediction'], result['confidence'])

            # Optional user question from form data
            user_question = request.form.get('question', '')
            answer = predictor.answer_question(user_question) if user_question else None

            return jsonify({
                'success': True,
                'prediction': result['prediction'],
                'confidence': result['confidence'],
                'raw_score': result['raw_score'],
                'image_url': f'/static/uploads/{filename}',
                'gradcam_url': f'/static/uploads/{gradcam_filename}' if gradcam_success else None,
                'gradcam_available': gradcam_success,
                'suggestions': suggestions,
                'qa_answer': answer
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
    if model_loaded and predictor:
        try:
            model_info = {
                'input_shape': predictor.model.input_shape,
                'output_shape': predictor.model.output_shape,
                'total_params': predictor.model.count_params(),
                'architecture': 'DenseNet121 + Custom Classifier'
            }
        except:
            pass
    
    return render_template('about.html', model_info=model_info, model_loaded=model_loaded)

if __name__ == '__main__':
    print("Starting Pneumonia Detection Flask App...")
    print(f"Model loaded: {model_loaded}")
    app.run(debug=True, host='0.0.0.0', port=5000)