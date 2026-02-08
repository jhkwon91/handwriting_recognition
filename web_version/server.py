#!/usr/bin/env python3
"""
Web version server for handwriting recognition system.
This file serves as the Flask server for the web application.
"""

import os
import sys
import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

# Add the src directory to the path so we can import modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.recognition_model import RecognitionModel
from src.preprocessing import Preprocessor
import cv2
import base64
from io import BytesIO

# Initialize Flask app
app = Flask(__name__)

# Configure upload folder
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Create upload folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Initialize model and preprocessor
model = RecognitionModel()
preprocessor = Preprocessor()

# Try to load a pre-trained model
model_path = 'web_version/model/mnist_model.h5'
print(f"Attempting to load model from: {model_path}")
try:
    model.load_model(model_path)
    print("Pre-trained model loaded successfully!")
except Exception as e:
    print(f"Could not load pre-trained model from web version path: {e}")
    # Try alternative path - relative to current working directory
    model_path = 'handwriting_recognition/web_version/model/mnist_model.h5'
    print(f"Attempting to load model from alternative path: {model_path}")
    try:
        model.load_model(model_path)
        print("Pre-trained model loaded successfully from alternative path!")
    except Exception as e2:
        print(f"Could not load pre-trained model from alternative path: {e2}")
        print("Using untrained model - recognition may not work properly")
        # Print the model structure to verify it's properly initialized
        print("Model structure:")
        model.model.summary()

@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request"""
    try:
        # Get the image data from the request
        data = request.json
        image_data = data['image']
        
        print(f"Received image data type: {type(image_data)}")
        print(f"Received image data length: {len(image_data) if isinstance(image_data, str) else 'N/A'}")
        
        # Remove the data URL prefix if present
        if image_data.startswith('data:image'):
            header, image_data = image_data.split(',', 1)
            print(f"Removed data URL header: {header}")
        
        # Decode base64 image data
        image_bytes = base64.b64decode(image_data)
        
        # Convert bytes to numpy array
        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        
        # Debug: Print some information about the decoded data
        print(f"Decoded image array shape: {image_array.shape}")
        print(f"Decoded image array dtype: {image_array.dtype}")
        print(f"First 10 values of array: {image_array[:10]}")
        
        # Check if we have valid image data
        if len(image_array) == 0:
            raise ValueError("No image data received")
        
        # Decode image with OpenCV - use IMREAD_GRAYSCALE for better compatibility
        try:
            image = cv2.imdecode(image_array, cv2.IMREAD_GRAYSCALE)
        except Exception as e:
            print(f"Error decoding image: {e}")
            raise e
        
        # Debug: Check if image was decoded properly
        if image is None:
            print("Error: Decoded image is None")
            raise ValueError("Could not decode image from base64 data")
        
        # Debug: Print image shape and type
        print(f"Image shape after decoding: {image.shape}")
        print(f"Image dtype after decoding: {image.dtype}")
        
        # Ensure image is the right size (280x280) and type
        if image.shape != (280, 280):
            print(f"Warning: Image shape {image.shape} is not 280x280")
            # Resize to 280x280 if needed
            image = cv2.resize(image, (280, 280))
        
        # Preprocess the image for recognition
        processed_image = preprocessor.preprocess_image(image)
        
        # Debug: Print final processed image shape
        print(f"Processed image shape: {processed_image.shape}")
        print(f"Processed image dtype: {processed_image.dtype}")
        
        # Additional debug: Check if processed image is valid
        if processed_image is None:
            raise ValueError("Processed image is None")
        
        # Debug: Print image shape and type
        print(f"Image shape: {image.shape}")
        print(f"Image dtype: {image.dtype}")
        
        # Debug: Print some values from the processed image
        print(f"Processed image min value: {np.min(processed_image)}")
        print(f"Processed image max value: {np.max(processed_image)}")
        
        # Make prediction
        prediction = model.predict(processed_image)
        
        # Debug: Print prediction result
        print(f"Prediction result: {prediction}")
        
        return jsonify({'prediction': int(prediction)})
        
    except Exception as e:
        print(f"Error in prediction: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
