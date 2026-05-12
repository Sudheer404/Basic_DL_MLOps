"""
This script handles the training of our Deep Learning model.
It reads configurations, trains the model, and logs metrics (like loss) to MLflow 
so we can compare different training runs over time.
"""

import yaml
import torch
import torch.optim as optim
import torch.nn as nn
import mlflow
import os
import sys
from pathlib import Path

# Dynamically find the project root and add it to Python's search path
current_file_path = Path(__file__).resolve()
project_root = current_file_path.parent.parent.parent

# Add the project root to sys.path if it's not already there
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))
# ------------------------------------------------

# NOW Python knows where "src" is, so this import will work!
from src.models.architectures.cnn import SimpleCNN

def train():
    """
    Executes the model training loop, tracks parameters/metrics with MLflow, 
    and saves the final trained model weights to disk.
    """
    
    # 1. Load Parameters from our configuration file
    # This prevents hardcoding values in our code.
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)
    
    lr = params["training"]["learning_rate"]
    epochs = params["training"]["epochs"]
    save_path = params["training"]["model_save_path"]

    # 2. Initialize Model, Loss Function, and Optimizer
    model = SimpleCNN(num_classes=params["data"]["num_classes"])
    
    # CrossEntropyLoss is the standard loss function for classification tasks
    criterion = nn.CrossEntropyLoss() 
    
    # Adam is a popular optimization algorithm that updates the model's weights to minimize loss
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # 3. Start MLflow tracking
    mlflow.set_experiment("DL_MLOps_Experiment") # Group runs under this name
    
    with mlflow.start_run(): # Start a new tracking session
        # Log our hyperparameters so we know what settings generated these results
        mlflow.log_params({"lr": lr, "epochs": epochs})

        print("Starting training loop...")
        
        # 4. The Training Loop (Iterating over the dataset multiple times)
        for epoch in range(epochs):
            
            # --- DUMMY DATA FOR BEGINNER DEMO ---
            # In real life, you would load batches of real images here.
            # torch.randn creates fake images (batch_size=32, channels=1, height=28, width=28)
            dummy_inputs = torch.randn(32, 1, 28, 28) 
            # torch.randint creates fake labels (32 random numbers between 0 and 9)
            dummy_labels = torch.randint(0, 10, (32,))

            # A. Clear old gradients (PyTorch accumulates gradients by default, we must reset them)
            optimizer.zero_grad()
            
            # B. Forward Pass: Ask the model to predict based on the input
            outputs = model(dummy_inputs)
            
            # C. Calculate the Loss (How wrong was the model?)
            loss = criterion(outputs, dummy_labels)
            
            # D. Backward Pass: Calculate the gradients (how much to change each weight)
            loss.backward()
            
            # E. Optimizer Step: Actually update the model's weights
            optimizer.step()

            # Log the loss for this epoch to MLflow to visualize a graph later
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")
            mlflow.log_metric("loss", loss.item(), step=epoch)

        # 5. Save the final trained model
        os.makedirs(os.path.dirname(save_path), exist_ok=True) # Ensure the folder exists
        torch.save(model.state_dict(), save_path) # Save the PyTorch weights locally
        mlflow.pytorch.log_model(model, "model")  # Save the model inside MLflow's registry
        
        print(f"Model saved to {save_path}")

if __name__ == "__main__":
    train()