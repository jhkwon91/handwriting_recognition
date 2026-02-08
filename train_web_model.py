#!/usr/bin/env python3
"""
Script to train a model for the web version
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Add the src directory to the path so we can import modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.recognition_model import RecognitionModel

def train_model():
    """Train an improved model for MNIST digit recognition"""
    
    print("Loading MNIST dataset...")
    # Load MNIST dataset
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    
    # Normalize pixel values to [0, 1]
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # Reshape data to add channel dimension
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)
    
    # Convert labels to categorical one-hot encoding
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)
    
    print(f"Training data shape: {x_train.shape}")
    print(f"Training labels shape: {y_train.shape}")
    
    # Create an improved CNN model
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ])
    
    # Compile the model with a better optimizer
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Define callbacks for better training
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=3,
            min_lr=0.0001,
            verbose=1
        )
    ]
    
    # Train the model with more epochs and validation split
    print("Training model...")
    history = model.fit(
        x_train, y_train,
        epochs=30,
        batch_size=128,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate the model
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {test_accuracy:.4f}")
    
    # Save the model
    model.save('handwriting_recognition/web_version/model/mnist_model.h5')
    print("Model saved successfully!")
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('handwriting_recognition/web_version/model/training_history.png')
    print("Training history saved to handwriting_recognition/web_version/model/training_history.png")
    
    return model

def create_simple_model():
    """Create a simple model that matches the expected input/output"""
    print("Creating simple model...")
    
    # Initialize the model class
    model = RecognitionModel()
    
    # Save the untrained model to ensure it exists
    try:
        model.load_model('handwriting_recognition/web_version/model/mnist_model.h5')
        print("Model already exists")
    except:
        print("Creating new model file")
        # Save an empty model structure to avoid errors
        model.model.save('handwriting_recognition/web_version/model/mnist_model.h5')
        print("Empty model created")

if __name__ == "__main__":
    # Create the model directory if it doesn't exist
    os.makedirs('handwriting_recognition/web_version/model', exist_ok=True)
    
    # Try to train a model
    try:
        trained_model = train_model()
    except Exception as e:
        print(f"Training failed: {e}")
        print("Creating simple model instead")
        create_simple_model()