#!/usr/bin/env python3
"""
Test script to verify model loading works correctly
"""
import os
import sys
import numpy as np

# Add the src directory to the path so we can import modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.recognition_model import RecognitionModel

def test_model_loading():
    """Test if model can be loaded"""
    
    # Initialize model
    model = RecognitionModel()
    
    print("Model initialized successfully")
    print("Model summary:")
    model.model.summary()
    
    # Try to load model if it exists
    try:
        model.load_model('handwriting_recognition/web_version/model/mnist_model.h5')
        print("Model loaded successfully from web version path")
    except Exception as e:
        print(f"Could not load model from web version path: {e}")
        try:
            model.load_model('handwriting_recognition/models/mnist_model.h5')
            print("Model loaded successfully from main path")
        except Exception as e2:
            print(f"Could not load model from main path: {e2}")
            print("Using untrained model")

if __name__ == "__main__":
    test_model_loading()