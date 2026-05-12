"""
This module uses FastAPI to create a web server.
It loads our trained model into memory and exposes a web endpoint (/predict) 
that allows users to upload images and get predictions back.
"""

from fastapi import FastAPI, UploadFile, File
import torch
from src.models.architectures.cnn import SimpleCNN
import io

# Initialize the FastAPI application instance
app = FastAPI(title="DL MLOps API", description="Production API for DL Model")

# 1. Load the model globally on server startup
model = SimpleCNN()

try:
    # We use map_location='cpu' because production servers often don't have GPUs.
    # We load the weights (.pth file) that our training script saved.
    model.load_state_dict(torch.load("models/model.pth", map_location=torch.device('cpu')))
    
    # model.eval() sets the model to evaluation/testing mode. 
    # This turns off training-specific features like Dropout or BatchNorm.
    model.eval() 
except Exception as e:
    print("Model not found. Please run the training pipeline first.")

# 2. Define a simple health-check endpoint
@app.get("/")
def home():
    """Returns a simple message to verify the API is running."""
    return {"message": "Welcome to the Deep Learning MLOps API. Health Status: OK"}

# 3. Define the Prediction Endpoint
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Receives an uploaded image file, processes it, and returns the model's prediction.
    
    Args:
        file (UploadFile): The image file uploaded by the user via HTTP request.
    """
    
    # Step A: Read the image file into memory
    image_bytes = await file.read()
    
    # Step B: Preprocess the data 
    # (Mocked for this demo. Normally you'd use PIL to open the image and transform it to a 28x28 tensor)
    tensor = torch.randn(1, 1, 28, 28) 
    
    # Step C: Make the prediction
    # torch.no_grad() tells PyTorch NOT to track gradients. 
    # This saves memory and speeds up inference since we aren't training anymore.
    with torch.no_grad():
        outputs = model(tensor) # Get raw scores for all 10 classes
        
        # torch.max returns the highest score and its index (which represents the predicted class)
        _, predicted = torch.max(outputs.data, 1)
        
    # Step D: Return the result as a JSON response
    return {
        "filename": file.filename,
        "predicted_class": int(predicted.item()) # Convert PyTorch tensor scalar to a standard Python integer
    }