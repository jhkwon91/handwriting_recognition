#!/usr/bin/env python3

import os
# Disable Metal plugin to avoid compatibility issues on macOS
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

try:
    import tensorflow as tf
    print("TensorFlow version:", tf.__version__)
    print("TensorFlow imported successfully!")
except Exception as e:
    print("Error importing TensorFlow:", str(e))