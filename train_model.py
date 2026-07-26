import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle
import os
import sqlite3
import random
import hashlib
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

def train_all_models():
    print("Starting Model Training...")
    
    # --- Part 1: Disease Prediction Model ---
    
    # Load dataset
    df = pd.read_csv('data/Training.csv')

    # Unique symptoms from CSV
    symptoms = set()
    for col in df.columns[1:]:
        unique_vals = df[col].unique()
        for val in unique_vals:
            if isinstance(val, str):
                symptoms.add(val.strip())

    symptoms = list(symptoms)
    symptoms.sort()

    # Create a new dataframe with 0s
    new_df = pd.DataFrame(0, index=np.arange(len(df)), columns=symptoms)
    new_df['prognosis'] = df['disease']

    # Fill 1s from CSV
    for i, row in df.iterrows():
        for col in df.columns[1:]:
            symptom = row[col]
            if isinstance(symptom, str):
                symptom_clean = symptom.strip()
                if symptom_clean in symptoms:
                    new_df.at[i, symptom_clean] = 1

    # --- NEW: Fetch Doctor Overrides for Continuous Learning ---
    try:
        conn = sqlite3.connect('database.db')
        conn.row_factory = sqlite3.Row
        
        # Fetch consultations where doctor overrode the diagnosis
        overrides = conn.execute("SELECT symptoms, doctor_override FROM consultations WHERE doctor_override IS NOT NULL AND doctor_override != ''").fetchall()
        
        print(f"Found {len(overrides)} doctor overrides to learn from.")
        
        # Parse and append to training data
        new_samples = []
        for row in overrides:
            symptoms_str = row['symptoms']
            correct_disease = row['doctor_override']
            
            if symptoms_str and correct_disease:
                # Create a zero vector
                sample = {s: 0 for s in symptoms}
                sample['prognosis'] = correct_disease
                
                # split symptoms
                s_list = [s.strip() for s in symptoms_str.split(',')]
                
                valid_sample = False
                for s in s_list:
                    if s in symptoms:
                        sample[s] = 1
                        valid_sample = True
                
                if valid_sample:
                    new_samples.append(sample)
        
        if new_samples:
            override_df = pd.DataFrame(new_samples)
            # Concat with new_df
            new_df = pd.concat([new_df, override_df], ignore_index=True)
            print(f"Added {len(new_samples)} verified samples to training set.")
            
        conn.close()
    except Exception as e:
        print(f"Error fetching overrides: {e}")

    X = new_df[symptoms]
    y = new_df['prognosis']

    # Train Model (Naive Bayes)
    mnb = MultinomialNB()
    mnb.fit(X, y)

    # Save Model
    with open('model.pkl', 'wb') as f:
        pickle.dump(mnb, f)

    # Save Symptoms list
    with open('symptoms.pkl', 'wb') as f:
        pickle.dump(symptoms, f)


    print("Disease Prediction Model trained and saved.")
    print(f"Total symptoms: {len(symptoms)}")


    # --- Part 2: Effectiveness Score Model ---

    print("\nTraining Effectiveness Score Model...")

    # 1. Fetch Real Data from DB
    conn = sqlite3.connect('database.db')
    conn.row_factory = sqlite3.Row

    # Get all diseases and their medicines
    query = '''
        SELECT d.name as disease_name, m.name as medicine_name 
        FROM medicines m
        JOIN diseases d ON m.disease_id = d.id
    '''
    real_pairs = conn.execute(query).fetchall()
    conn.close()

    if not real_pairs:
        print("Warning: No medicines found in DB. Using mock data.")
        mock_meds = ['Paracetamol', 'Ibuprofen']
        # Use diseases from our training data
        diseases_list = new_df['prognosis'].unique()
        real_pairs = []
        for d in diseases_list:
            real_pairs.append({'disease_name': d, 'medicine_name': random.choice(mock_meds)})

    print(f"Found {len(real_pairs)} Disease-Medicine pairs for training.")

    # 1.5 Fetch Feedback Data
    feedback_map = {} # (disease, medicine) -> score_modifier
    try:
        conn = sqlite3.connect('database.db')
        conn.row_factory = sqlite3.Row
        feedbacks = conn.execute("SELECT disease, medicine_name, worked, rating FROM patient_feedback").fetchall()
        conn.close()
        
        for fb in feedbacks:
            key = (fb['disease'], fb['medicine_name'])
            if key not in feedback_map:
                feedback_map[key] = 0
            
            # Logic: 
            # Rating 1-5: 1=-5, 2=-2, 3=0, 4=+2, 5=+5
            # Worked Yes/No: Yes=+2, No=-5
            
            rating_mod = 0
            if fb['rating'] == 1: rating_mod = -5
            elif fb['rating'] == 2: rating_mod = -2
            elif fb['rating'] == 4: rating_mod = 2
            elif fb['rating'] == 5: rating_mod = 5
            
            worked_mod = 2 if fb['worked'] == 'Yes' else -5
            
            feedback_map[key] += (rating_mod + worked_mod)
            
        print(f"Loaded feedback for {len(feedback_map)} pairs.")
        
    except Exception as e:
        print(f"Warning: Could not load feedback: {e}")

    # 2. Generate Synthetic Data (Semi-Deterministic + Feedback)
    synthetic_data = []

    def get_base_score(disease, medicine):
        # Create a deterministic seed from strings
        s = f"{disease.lower()}{medicine.lower()}"
        hash_val = int(hashlib.sha256(s.encode('utf-8')).hexdigest(), 16)
        # Map hash to range 75-95
        return 75 + (hash_val % 21)

    for _ in range(2000): # Increased dataset size
        # Pick a real pair
        pair = random.choice(real_pairs)
        disease = pair['disease_name']
        medicine = pair['medicine_name']
        

        age = random.randint(1, 100)
        
        # Severity: 0=Mild, 1=Moderate, 2=Severe
        severity = random.choice([0, 1, 2])
        
        # Base score derived from the specific pair
        base_score = get_base_score(disease, medicine)
        
        # Apply Feedback Modifier
        modifier = feedback_map.get((disease, medicine), 0)
        # Cap modifier to avoid breaking the scale completely (e.g., +/- 15 max)
        modifier = max(-15, min(15, modifier))
        
        base_score += modifier
        
        # Adjust for Age (Younger/Older might have slightly lower effectiveness)
        age_penalty = 0
        if age > 70:
            age_penalty = random.randint(2, 8)
        elif age < 10:
            age_penalty = random.randint(1, 5)
            
        # Adjust for Severity
        sev_penalty = 0
        if severity == 0: # Mild
            sev_penalty = -5 # Boost score
        elif severity == 1: # Moderate
            sev_penalty = 0
        elif severity == 2: # Severe
            sev_penalty = random.randint(5, 12) # Decrease score
            
        final_score = base_score - age_penalty - sev_penalty
        
        # Add some small random noise (variance)
        final_score += random.randint(-2, 2)
        
        # Clip
        final_score = max(0, min(100, final_score))
            
        synthetic_data.append({
            'Age': age,
            'Disease': disease,
            'Medicine': medicine,
            'Severity': severity,
            'Effectiveness': final_score
        })

    eff_df = pd.DataFrame(synthetic_data)

    # 3. Encode Categorical Data
    le_disease = LabelEncoder()
    le_medicine = LabelEncoder()

    # Fit on ALL possible values (training data covers all DB pairs now)
    eff_df['Disease_Encoded'] = le_disease.fit_transform(eff_df['Disease'])
    eff_df['Medicine_Encoded'] = le_medicine.fit_transform(eff_df['Medicine'])

    X_eff = eff_df[['Age', 'Disease_Encoded', 'Medicine_Encoded', 'Severity']]
    y_eff = eff_df['Effectiveness']

    # 4. Train Model
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_eff, y_eff)

    # 5. Save Resources
    with open('effectiveness_model.pkl', 'wb') as f:
        pickle.dump(rf_model, f)
        
    with open('label_encoders.pkl', 'wb') as f:
        pickle.dump({'disease': le_disease, 'medicine': le_medicine}, f)

    print("Effectiveness model trained and saved.")

if __name__ == "__main__":
    train_all_models()
