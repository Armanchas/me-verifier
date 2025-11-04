"""
Flask API for face verification.
Endpoints: /healthz, /verify
"""

import os
import time
import json
import logging
from pathlib import Path
from io import BytesIO

import numpy as np
import torch
from flask import Flask, request, jsonify
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1
import joblib
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Setup paths
PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

# Configuration
MODEL_PATH = os.getenv('MODEL_PATH', str(MODELS_DIR / "model.joblib"))
SCALER_PATH = os.getenv('SCALER_PATH', str(MODELS_DIR / "scaler.joblib"))
THRESHOLD = float(os.getenv('THRESHOLD', 0.75))
MODEL_VERSION = os.getenv('MODEL_VERSION', 'me-verifier-v1')
MAX_MB = int(os.getenv('MAX_MB', 10))

# Initialize Flask app
app = Flask(__name__)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize models (loaded once at startup)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
mtcnn = None
resnet = None
classifier = None
scaler = None

def load_models():
    """Load face detection, embedding, and classification models."""
    global mtcnn, resnet, classifier, scaler
    
    logger.info(f"Loading models on device: {device}")
    
    # Initialize face detection
    mtcnn = MTCNN(image_size=160, margin=0, min_face_size=20, device=device)
    
    # Initialize embedding model
    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
    
    # Load classifier and scaler
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not Path(SCALER_PATH).exists():
        raise FileNotFoundError(f"Scaler file not found: {SCALER_PATH}")
    
    classifier = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    
    logger.info("Models loaded successfully")

def validate_image(image_file):
    """
    Validate uploaded image.
    
    Returns:
        tuple: (is_valid, error_message, image)
    """
    # Check file size
    image_file.seek(0, os.SEEK_END)
    file_size = image_file.tell()
    image_file.seek(0)
    
    if file_size > MAX_MB * 1024 * 1024:
        return False, f"File size exceeds {MAX_MB}MB limit", None
    
    # Check content type
    content_type = image_file.content_type
    if content_type not in ['image/jpeg', 'image/png', 'image/jpg']:
        return False, "solo image/jpeg o image/png", None
    
    # Try to load image
    try:
        image = Image.open(image_file).convert('RGB')
        return True, None, image
    except Exception as e:
        return False, f"Invalid image file: {str(e)}", None

def detect_and_crop_face(image):
    """
    Detect and crop face from image.
    
    Returns:
        tuple: (face_tensor, probability)
    """
    face, prob = mtcnn(image, return_prob=True)
    return face, prob

def generate_embedding(face_tensor):
    """
    Generate embedding from face tensor.
    
    Returns:
        numpy array of shape (512,)
    """
    # Normalize tensor
    face_tensor = face_tensor.unsqueeze(0).to(device)
    
    # Normalize to [-1, 1]
    face_tensor = face_tensor.float() / 255.0
    face_tensor = (face_tensor - 0.5) / 0.5
    
    # Generate embedding
    with torch.no_grad():
        embedding = resnet(face_tensor)
        embedding = embedding.cpu().numpy().flatten()
    
    return embedding

def verify_face(embedding):
    """
    Verify if face belongs to "me" using classifier.
    
    Returns:
        tuple: (is_me, score)
    """
    # Scale embedding
    embedding_scaled = scaler.transform(embedding.reshape(1, -1))
    
    # Predict
    prediction = classifier.predict(embedding_scaled)[0]
    probability = classifier.predict_proba(embedding_scaled)[0, 1]
    
    # Apply threshold
    is_me = (prediction == 1) and (probability >= THRESHOLD)
    
    return is_me, float(probability)

@app.route('/healthz', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_version': MODEL_VERSION,
        'device': str(device)
    }), 200

@app.route('/verify', methods=['POST'])
def verify():
    """
    Verify if uploaded image contains "me".
    
    Expected: multipart/form-data with 'image' field
    Returns: JSON with verification result
    """
    start_time = time.time()
    
    # Check if models are loaded
    if classifier is None or scaler is None or mtcnn is None or resnet is None:
        return jsonify({
            'error': 'Models not loaded. Please train the model first.'
        }), 503
    
    # Check if image file is present
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400
    
    image_file = request.files['image']
    
    if image_file.filename == '':
        return jsonify({'error': 'No image file selected'}), 400
    
    # Validate image
    is_valid, error_msg, image = validate_image(image_file)
    if not is_valid:
        return jsonify({'error': error_msg}), 400
    
    try:
        # Detect face
        face, prob = detect_and_crop_face(image)
        
        if face is None:
            return jsonify({
                'error': 'No face detected in image',
                'detection_confidence': float(prob) if prob is not None else 0.0
            }), 400
        
        if prob < 0.9:
            logger.warning(f"Low face detection confidence: {prob:.3f}")
        
        # Generate embedding
        embedding = generate_embedding(face)
        
        # Verify
        is_me, score = verify_face(embedding)
        
        # Calculate timing
        timing_ms = (time.time() - start_time) * 1000
        
        # Log result
        logger.info(json.dumps({
            'timing_ms': timing_ms,
            'file_size': len(image_file.read()),
            'is_me': is_me,
            'score': score,
            'threshold': THRESHOLD
        }))
        image_file.seek(0)  # Reset file pointer
        
        # Return result
        return jsonify({
            'model_version': MODEL_VERSION,
            'is_me': is_me,
            'score': score,
            'threshold': THRESHOLD,
            'timing_ms': round(timing_ms, 2)
        }), 200
        
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}", exc_info=True)
        return jsonify({
            'error': f'Internal server error: {str(e)}'
        }), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

# Load models at module import time (for gunicorn)
try:
    load_models()
except FileNotFoundError as e:
    logger.warning(f"Models not found: {e}")
    logger.warning("API will start but /verify endpoint will fail until models are trained.")
except Exception as e:
    logger.error(f"Error loading models: {e}", exc_info=True)
    raise

if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    host = os.getenv('HOST', '0.0.0.0')
    logger.info(f"Starting server on {host}:{port}")
    app.run(host=host, port=port, debug=False)

