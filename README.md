# Handwriting Recognition System

This is a handwriting recognition system that allows users to draw digits and recognize them using a CNN model.

## System Components

1. **Drawing Interface** (`drawing_app.py`) - Handles user input through mouse events
2. **Preprocessing** (`preprocessing.py`) - Processes the drawn image for recognition
3. **Recognition Model** (`recognition_model.py`) - CNN model for digit recognition
4. **Main System** (`main.py`) - Orchestrates the entire system

## How to Run

### Prerequisites
- Python 3.6 or higher
- Required packages (install with: `pip install -r requirements.txt`)

### Running the System
1. Install dependencies: `pip install -r requirements.txt`
2. Train the model: `python train_model.py` (this will download MNIST data and train the model)
3. Run the main application: `python src/main.py`

### Usage
- Draw digits in the window
- Press 'c' to clear the drawing
- Press 'r' to recognize the drawn digit
- Press ESC to exit

### Running with Python Script
You can also run the system using:
```bash
python -m handwriting_recognition.src.main
```

## Model Architecture
The system uses a CNN with:
- 3 Conv2D layers with ReLU activation
- 2 MaxPooling2D layers
- 1 Dense layer with 64 neurons and dropout
- Output layer with 10 neurons (for digits 0-9) using softmax activation

## Note
The system builds the model from scratch during runtime. For better performance, you should train the model on a dataset like MNIST and save it for future use. The training script `train_model.py` will automatically download MNIST data and train the model.