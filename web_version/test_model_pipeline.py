#!/usr/bin/env python3
"""
Simple test to verify the model pipeline works correctly
"""
import os
import sys
import numpy as np
import cv2

# Add the src directory to the path so we can import modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.recognition_model import RecognitionModel
from src.preprocessing import Preprocessor

def test_model_pipeline():
    """Test the complete model pipeline"""
    
    # Initialize model and preprocessor
    model = RecognitionModel()
    preprocessor = Preprocessor()
    
    # Create a simple test image (280x280) with a clear digit
    test_image = np.zeros((280, 280), dtype=np.uint8)
    
    # Draw a simple digit (e.g., a 1) to test with
    cv2.line(test_image, (100, 50), (100, 200), 255, 10)
    cv2.line(test_image, (100, 50), (150, 100), 255, 10)
    
    print(f"Original image shape: {test_image.shape}")
    print(f"Original image dtype: {test_image.dtype}")
    
    # Preprocess the image for recognition
    try:
        processed_image = preprocessor.preprocess_image(test_image)
        print(f"Processed image shape: {processed_image.shape}")
        print(f"Processed image dtype: {processed_image.dtype}")
        print(f"Processed image min value: {np.min(processed_image)}")
        print(f"Processed image max value: {np.max(processed_image)}")
        
        # Make prediction
        prediction = model.predict(processed_image)
        print(f"Prediction: {prediction}")
        
        print("Model pipeline test completed successfully!")
        return True
        
    except Exception as e:
        print(f"Error in processing: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_model_pipeline()