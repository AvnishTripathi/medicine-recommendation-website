#!/bin/bash

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Install requirements
echo "Installing dependencies..."
pip install -r requirements.txt

# Initialize Database and Model
echo "Initializing Database and Model..."
python3 database.py
python3 train_model.py

echo "Setup Complete! You can now run 'bash run.sh' to start the application."
