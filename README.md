🎯 Project Goal
The primary goal of this project is to bridge the gap between experimental Data Science and real-world Software Engineering.

If you have ever trained a model in a Jupyter Notebook and wondered, "How do I actually get this onto a server so people can use it?" — this project is the answer.

By following this guide, you will build a Production-Grade Deep Learning Pipeline that automatically:

1. Trains a neural network using PyTorch.

2. Tracks performance metrics and model versions using MLflow.

3. Versions large datasets and model files using DVC (Data Version Control).

4. Serves the model as a live web application using FastAPI.

5. Packages the entire system into an isolated environment using Docker.

📋 Prerequisites
Before diving in, ensure you have the following tools installed on your system.

1. Python (3.10 or newer): The core programming language for our pipeline.

2. Git: To track changes to our code and scripts.

3. Docker Desktop: To containerize and run our API. Ensure the Docker daemon is actively running in the background.

4. Code Editor: A professional IDE like PyCharm or VS Code (highly recommended for managing the integrated terminal and file structures).

🛠️ Setup Instructions
Follow these steps carefully to establish your local development environment without interfering with your computer's global settings.

1. Prepare Your Workspace
Open your terminal (or IDE terminal) and ensure you are at the absolute root of the project directory:

Bash
cd Basic_DL_MLOps_project1

2. Create a Virtual Environment
A virtual environment acts as an isolated bubble for this project, ensuring our specific library versions don't conflict with other Python projects on your computer.

Bash
# Create the environment (we will name it 'venv')
python -m venv venv

3. Activate the Virtual Environment
You must activate this bubble every time you work on the project.

For Windows:

Bash
venv\Scripts\activate
For macOS / Linux:

Bash
source venv/bin/activate
(You will know it worked if you see (venv) appear at the start of your terminal prompt).

4. Install Project Dependencies
With the environment activated, install all the required Python libraries (PyTorch, FastAPI, MLflow, etc.) defined in our setup file:

Bash
pip install -r requirements.txt

🛠️ Step-by-Step Setup & Execution
Step 1: Clone the Repository & Setup Environment
First, we need to create an isolated Python environment so our project dependencies don't interfere with your system.

Bash
# 1. Navigate to your project folder
cd Basic_DL_MLOps_project1

# 2. Create a virtual environment named 'venv'
python -m venv venv

# 3. Activate the virtual environment
# On Windows:
venv\\Scripts\\activate
# On macOS/Linux:
source venv/bin/activate

# 4. Install required libraries
pip install -r requirements.txt
Step 2: Initialize Version Control & Tracking
We use Git to track our code (small files) and DVC to track our models/data (large files).

Bash
# 1. Initialize Git
git init

# 2. Initialize DVC
dvc init

# 3. Commit the initial DVC setup to Git
git commit -m "Initialize DVC"
Step 3: Train the Model (DVC & MLflow)
Instead of running the Python script directly, we use DVC. DVC will read dvc.yaml, run the training script, save the model, and track the output.

Bash
# 1. Run the DVC pipeline
dvc repro
What happens? The script trains the model, MLflow tracks the loss metrics, and a new models/model.pth file is generated.

View MLflow: To see your training graphs, run mlflow ui in your terminal and open http://localhost:5000 in your web browser.

A Note on Git vs. DVC Conflicts:
If DVC complains that Git is already tracking model.pth, force Git to forget it:

Bash
git rm -r --cached -f "models/model.pth"
git commit -m "Stop tracking model with Git"
dvc repro
Step 4: Serve the Model Locally (FastAPI)
Now let's test if our trained model can accept requests via a web API.

Bash
# 1. Start the API server
uvicorn api.main:app --reload
How to test: Open your browser and go to http://localhost:8000/docs. Click POST /predict, upload an image, and click "Execute" to get a prediction!

Step 5: Containerize the Application (Docker)
Finally, we package the app so it can run on any server in the world without setup.

Bash
# 1. Build the Docker Image (Make sure Docker Desktop is running!)
# The '.' at the end is required!
docker build -t dl-mlops-api -f docker/Dockerfile .

# 2. Run the Docker Container
docker run -p 8000:8000 dl-mlops-api
Success! Your API is now running securely inside a Docker container. You can test it again at http://localhost:8000/docs.

🐛 Common Debugging Tips
FileNotFoundError: params.yaml: Ensure you are running your terminal commands from the root directory (Basic_DL_MLOps_project1/), not from inside the src/ folder.

ModuleNotFoundError: No module named 'src': Make sure your training_pipeline.py includes the sys.path.append logic to find the project root dynamically.

Docker Build Fails: Double-check that your Dockerfile copies requirements.txt correctly and that your project has no hidden environment files blocking the build.

Happy Coding! 🚀
