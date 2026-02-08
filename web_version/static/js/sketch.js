// JavaScript for the handwriting recognition web application

const canvas = document.getElementById('drawingCanvas');
const ctx = canvas.getContext('2d');
const clearBtn = document.getElementById('clearBtn');
const recognizeBtn = document.getElementById('recognizeBtn');
const predictionSpan = document.getElementById('prediction');

// Set canvas background to white
ctx.fillStyle = 'white';
ctx.fillRect(0, 0, canvas.width, canvas.height);

// Drawing state
let isDrawing = false;
let lastX = 0;
let lastY = 0;

// Set initial drawing styles
ctx.strokeStyle = '#000000';
ctx.lineWidth = 20;
ctx.lineJoin = 'round';
ctx.lineCap = 'round';

// Drawing functions
function startDrawing(e) {
    isDrawing = true;
    [lastX, lastY] = [e.offsetX, e.offsetY];
}

function draw(e) {
    if (!isDrawing) return;
    
    ctx.beginPath();
    ctx.moveTo(lastX, lastY);
    ctx.lineTo(e.offsetX, e.offsetY);
    ctx.stroke();
    
    [lastX, lastY] = [e.offsetX, e.offsetY];
}

function stopDrawing() {
    isDrawing = false;
}

// Event listeners for drawing
canvas.addEventListener('mousedown', startDrawing);
canvas.addEventListener('mousemove', draw);
canvas.addEventListener('mouseup', stopDrawing);
canvas.addEventListener('mouseout', stopDrawing);

// Touch events for mobile devices
canvas.addEventListener('touchstart', function(e) {
    const touch = e.touches[0];
    const mouseEvent = new MouseEvent('mousedown', {
        clientX: touch.clientX,
        clientY: touch.clientY
    });
    canvas.dispatchEvent(mouseEvent);
    e.preventDefault();
});

canvas.addEventListener('touchmove', function(e) {
    const touch = e.touches[0];
    const mouseEvent = new MouseEvent('mousemove', {
        clientX: touch.clientX,
        clientY: touch.clientY
    });
    canvas.dispatchEvent(mouseEvent);
    e.preventDefault();
});

canvas.addEventListener('touchend', function(e) {
    const mouseEvent = new MouseEvent('mouseup', {});
    canvas.dispatchEvent(mouseEvent);
    e.preventDefault();
});

// Clear canvas
clearBtn.addEventListener('click', function() {
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    predictionSpan.textContent = '-';
});

// Recognize button
recognizeBtn.addEventListener('click', async function() {
    // Get image data from canvas
    const imageData = canvas.toDataURL('image/png');
    
    try {
        // Send to server for recognition
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                image: imageData
            })
        });
        
        console.log('Sending image data to server');
        
        const result = await response.json();
        
        if (result.error) {
            predictionSpan.textContent = 'Error';
            console.error('Recognition error:', result.error);
        } else {
            predictionSpan.textContent = result.prediction;
        }
    } catch (error) {
        predictionSpan.textContent = 'Error';
        console.error('Recognition error:', error);
    }
});