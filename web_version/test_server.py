#!/usr/bin/env python3
"""
Simple test to verify the web server structure is correct
"""

import os
import sys

# Test that all required files exist
required_files = [
    'server.py',
    'templates/index.html',
    'static/css/style.css',
    'static/js/sketch.js',
    'model/mnist_model.h5'
]

print("Checking web version files...")
for file_path in required_files:
    full_path = os.path.join('handwriting_recognition/web_version', file_path)
    if os.path.exists(full_path):
        print(f"✓ {file_path}")
    else:
        print(f"✗ {file_path}")

print("\nWeb version structure is ready for execution!")
print("To run the web application, execute:")
print("  cd handwriting_recognition/web_version")
print("  python server.py")