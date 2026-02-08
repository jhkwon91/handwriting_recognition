#!/usr/bin/env python3
"""
Debug script to understand what's happening in the web version
"""
import os
import sys
import numpy as np
import cv2
import base64
from io import BytesIO

# Add the src directory to the path so we can import modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.recognition_model import RecognitionModel
from src.preprocessing import Preprocessor

def debug_web_version():
    """Debug the web version processing"""
    
    # Initialize model and preprocessor
    model = RecognitionModel()
    preprocessor = Preprocessor()
    
    print("=== Debugging Web Version ===")
    
    # Create a test image that simulates what comes from the web canvas
    # This is a 280x280 grayscale image with a digit drawn on it
    test_image = np.zeros((280, 280), dtype=np.uint8)
    
    # Draw a simple digit (e.g., a 1) to test with
    cv2.line(test_image, (100, 50), (100, 200), 255, 10)
    cv2.line(test_image, (100, 50), (150, 100), 255, 10)
    
    print(f"Original test image shape: {test_image.shape}")
    print(f"Original test image dtype: {test_image.dtype}")
    
    # Simulate what happens in the web version
    # Convert to base64 like the web version does
    _, buffer = cv2.imencode('.png', test_image)
    image_data = base64.b64encode(buffer).decode('utf-8')
    
    print(f"Base64 image data length: {len(image_data)}")
    
    # Simulate decoding from base64 like the web version does
    image_bytes = base64.b64decode(image_data)
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    
    print(f"Decoded image array shape: {image_array.shape}")
    print(f"Decoded image array dtype: {image_array.dtype}")
    
    # Decode image with OpenCV
    try:
        image = cv2.imdecode(image_array, cv2.IMREAD_GRAYSCALE)
        print(f"Decoded image shape: {image.shape}")
        print(f"Decoded image dtype: {image.dtype}")
        
        if image is None:
            print("ERROR: Decoded image is None!")
            return False
            
    except Exception as e:
        print(f"Error decoding image: {e}")
        return False
    
    # Preprocess the image for recognition
    try:
        processed_image = preprocessor.preprocess_image(image)
        print(f"Processed image shape: {processed_image.shape}")
        print(f"Processed image dtype: {processed_image.dtype}")
        print(f"Processed image min value: {np.min(processed_image)}")
        print(f"Processed image max value: {np.max(processed_image)}")
        
        # Make prediction
        prediction = model.predict(processed_image)
        print(f"Prediction: {prediction}")
        
        print("Web version debug completed successfully!")
        return True
        
    except Exception as e:
        print(f"Error in processing: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    debug_web_version()