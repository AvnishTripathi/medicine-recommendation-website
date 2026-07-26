# Medicine Recommendation System

A simple Flask-based web application that recommends potential diseases, medicines, and precautions based on user-inputted symptoms.

## Features
- **Symptom Checker**: Select multiple symptoms to get a prediction.
- **Machine Learning**: Uses a Naive Bayes model trained on a symptom-disease dataset.
- **Admin Panel**: Manage diseases, medicines, and precautions (Admin credentials: `admin` / `admin123`).
- **Responsive Design**: Built with Bootstrap for a clean UI.

## Quick Start (Automated)
You can set up and run the project easily using the provided scripts:

1. **Setup Environment**:
   ```bash
   bash setup.sh
   ```
2. **Run Application**:
   ```bash
   bash run.sh
   ```

## Manual Setup Instructions

### 1. Prerequisites
- Python 3.8+
- pip

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Initialize Database
Create the SQLite database and populate it with initial data:
```bash
python database.py
```

### 4. Train Model
Train the Machine Learning model and save the artifacts (`model.pkl`, `symptoms.pkl`):
```bash
python train_model.py
```

### 5. Run the Application
```bash
python app.py
```
The application will start at `http://localhost:5000`.

## Project Structure
- `app.py`: Main Flask application.
- `database.py`: Database initialization and schema.
- `train_model.py`: ML model training script.
- `templates/`: HTML templates.
- `static/`: Static assets (CSS/JS).
- `data/`: CSV datasets for training and database population.

## Disclaimer
This project is for educational purposes only. The predictions are based on a dataset and may not be accurate. Always consult a professional doctor for medical advice.
