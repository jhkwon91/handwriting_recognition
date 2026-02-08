#!/usr/bin/env python3
"""
Test script to verify model loading works correctly
"""
import os
import sys
import numpy as np

# Add the src directory to the path so we can import modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.recognition_model import RecognitionModel

def test_model_loading():
    """Test that the model loads correctly"""
    
    print("=== Testing Model Loading ===")
    
    try:
        # Initialize model
        model = RecognitionModel()
        print("Model initialized successfully")
        
        # Check if model has been built
        if model.model is not None:
            print("Model structure:")
            model.model.summary()
            
            # Test with a dummy input to make sure it works
            dummy_input = np.random.rand(1, 28, 28, 1).astype(np.float32)
            prediction = model.model.predict(dummy_input)
            print(f"Dummy prediction shape: {prediction.shape}")
            print(f"Dummy prediction values: {prediction[0]}")
            print("Model loading and prediction test completed successfully!")
            return True
        else:
            print("ERROR: Model was not initialized properly")
            return False
            
    except Exception as e:
        print(f"Error in model loading test: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_model_loading()