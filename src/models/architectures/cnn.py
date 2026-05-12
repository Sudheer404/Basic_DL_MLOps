"""
This module defines the architecture of our Deep Learning model.
We are using PyTorch to build a Convolutional Neural Network (CNN), 
which is highly effective for image classification tasks (like reading handwritten digits).
"""

import torch.nn as nn

class SimpleCNN(nn.Module):
    """
    A simple Convolutional Neural Network (CNN) architecture.
    
    Inherits from:
        nn.Module: The base class for all neural network modules in PyTorch.
    """
    
    def __init__(self, num_classes=10):
        """
        Initializes the layers of the neural network.
        
        Args:
            num_classes (int): The number of output categories (e.g., 10 for digits 0-9).
        """
        super(SimpleCNN, self).__init__() # Initialize the parent class
        
        # 1. Convolutional Layer: Extracts features (like edges, textures) from the image.
        # in_channels=1 (Grayscale image), out_channels=32 (number of filters)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        
        # 2. Activation Function: Introduces non-linearity so the model can learn complex patterns.
        self.relu = nn.ReLU()
        
        # 3. Flatten Layer: Converts the 2D image arrays into a 1D list so it can be fed into a standard neural network layer.
        self.flatten = nn.Flatten()
        
        # 4. Fully Connected (Linear) Layer: Makes the final classification decision.
        # The input size is 32 (filters) * 28 (width) * 28 (height) because we didn't use a pooling layer to shrink the image.
        self.fc = nn.Linear(in_features=32 * 28 * 28, out_features=num_classes)

    def forward(self, x):
        """
        Defines the forward pass of the network (how data flows through the layers).
        
        Args:
            x (torch.Tensor): The input data (e.g., a batch of images).
            
        Returns:
            torch.Tensor: The raw output predictions (logits) for each class.
        """
        x = self.conv1(x)    # Pass image through convolutional layer
        x = self.relu(x)     # Apply ReLU activation
        x = self.flatten(x)  # Flatten the 2D data into 1D
        x = self.fc(x)       # Pass through the final linear layer to get predictions
        return x