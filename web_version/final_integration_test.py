#!/usr/bin/env python3
"""
Final integration test to verify the complete system works
"""
import os
import sys
import numpy as np
import cv2
import base64

# Add the src directory to the path so we can import modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.recognition_model import RecognitionModel
from src.preprocessing import Preprocessor

def test_complete_pipeline():
    """Test the complete pipeline from image to prediction"""
    
    print("=== Testing Complete Pipeline ===")
    
    try:
        # Initialize model and preprocessor
        model = RecognitionModel()
        preprocessor = Preprocessor()
        print("Model and preprocessor initialized successfully")
        
        # Create a simple test image (simulate what would come from canvas)
        test_image = np.ones((280, 280), dtype=np.uint8) * 255  # White background
        # Draw a simple pattern
        cv2.rectangle(test_image, (50, 50), (200, 200), 0, -1)  # Black rectangle
        
        print(f"Test image shape: {test_image.shape}")
        print(f"Test image dtype: {test_image.dtype}")
        
        # Preprocess the image
        processed_image = preprocessor.preprocess_image(test_image)
        print(f"Processed image shape: {processed_image.shape}")
        print(f"Processed image dtype: {processed_image.dtype}")
        
        # Make prediction
        prediction = model.predict(processed_image)
        print(f"Prediction result: {prediction}")
        
        print("Complete pipeline test completed successfully!")
        return True
        
    except Exception as e:
        print(f"Error in complete pipeline test: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_complete_pipeline()