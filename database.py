import sqlite3
import pandas as pd

def init_db():
    conn = sqlite3.connect('database.db')
    c = conn.cursor()

    # Create tables
    c.execute('''CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    password TEXT NOT NULL,
                    role TEXT DEFAULT 'patient'
                )''')

    # ... (other tables) ...

    # Insert default users with Hashed Passwords
    try:
        from werkzeug.security import generate_password_hash
        
        # Admin
        c.execute("SELECT * FROM users WHERE username='admin'")
        if not c.fetchone():
            c.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)", 
                      ('admin', generate_password_hash('admin123'), 'admin'))
            
        # Doctor
        c.execute("SELECT * FROM users WHERE username='doctor'")
        if not c.fetchone():
            c.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)", 
                      ('doctor', generate_password_hash('doctor123'), 'doctor'))
                      
    except Exception as e:
        print(f"Error creating default users: {e}")

    c.execute('''CREATE TABLE IF NOT EXISTS diseases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    description TEXT
                )''')

    c.execute('''CREATE TABLE IF NOT EXISTS medicines (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    disease_id INTEGER,
                    name TEXT,
                    dosage TEXT,
                    dosage_mild TEXT,
                    dosage_moderate TEXT,
                    dosage_severe TEXT,
                    min_age INTEGER,
                    contraindications TEXT,
                    FOREIGN KEY(disease_id) REFERENCES diseases(id)
                )''')
    
    c.execute('''CREATE TABLE IF NOT EXISTS patients (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT,
                    age TEXT,
                    gender TEXT,
                    address TEXT,
                    phone TEXT,
                    disease TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )''')

    c.execute('''CREATE TABLE IF NOT EXISTS precautions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    disease_id INTEGER,
                    precaution_1 TEXT,
                    precaution_2 TEXT,
                    precaution_3 TEXT,
                    precaution_4 TEXT,
                    FOREIGN KEY(disease_id) REFERENCES diseases(id)
                )''')

    c.execute('''CREATE TABLE IF NOT EXISTS patient_profile (
                    patient_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    age INTEGER,
                    gender TEXT,
                    weight REAL,
                    allergies TEXT,
                    medical_history TEXT,
                    past_medicines TEXT
                )''')

    c.execute('''CREATE TABLE IF NOT EXISTS patient_symptoms (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id INTEGER,
                    symptom_name TEXT,
                    FOREIGN KEY(patient_id) REFERENCES patient_profile(patient_id)
                )''')

    c.execute('''CREATE TABLE IF NOT EXISTS side_effects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    medicine_name TEXT,
                    side_effect TEXT,
                    risk_level TEXT
                )''')

    c.execute('''CREATE TABLE IF NOT EXISTS patient_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id INTEGER,
                    medicine_name TEXT,
                    disease TEXT,
                    worked TEXT,
                    side_effects TEXT,
                    rating INTEGER,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )''')

    c.execute('''CREATE TABLE IF NOT EXISTS consultations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id INTEGER,
                    symptoms TEXT,
                    predicted_disease TEXT,
                    ai_medicines TEXT,
                    doctor_override TEXT,
                    doctor_notes TEXT,
                    status TEXT DEFAULT 'Pending',
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )''')

    c.execute('''CREATE TABLE IF NOT EXISTS medicine_interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    medicine_1 TEXT,
                    medicine_2 TEXT,
                    risk_level TEXT
                )''')

    c.execute('''CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id INTEGER,
                    medicine_name TEXT,
                    reminder_time TEXT,
                    method TEXT DEFAULT 'Notification',
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(patient_id) REFERENCES users(id)
                )''')
    
    # Populate Interaction Data (Sample)
    c.execute("SELECT count(*) FROM medicine_interactions")
    if c.fetchone()[0] == 0:
        # Some sample interactions relevant to common meds
        interactions = [
            ("Aspirin", "Ibuprofen", "Moderate - Increased bleeding risk"),
            ("Aspirin", "Warfarin", "High - Severe bleeding risk"),
            ("Paracetamol", "Alcohol", "High - Liver damage risk"),
            ("Metformin", "Insulin", "Moderate - Hypoglycemia risk adjustment needed"),
            ("Amoxicillin", "Methotrexate", "Moderate - Increased toxicity"),
            ("Prednisone", "Aspirin", "Moderate - Increased ulcer risk"),
            ("Ciprofloxacin", "Antacids", "Moderate - Reduced absorption")
        ]
        for m1, m2, risk in interactions:
            c.execute("INSERT INTO medicine_interactions (medicine_1, medicine_2, risk_level) VALUES (?, ?, ?)", (m1, m2, risk))

    # Insert default admin
    # In a real app, hash the password. For this demo, simple string or hash.
    # Let's keep it simple as requested, but maybe add basic hashing for good practice later if needed.
    # User requested "Simple and understandable", so I will store plain text or simple hash. 
    # I'll stick to plain text for simplicity as per "educational purposes" but add a comment.
    try:
        c.execute("INSERT INTO users (username, password) VALUES (?, ?)", ('admin', 'admin123'))
    except sqlite3.IntegrityError:
        pass # Admin already exists

    # Populate data from CSVs if tables are empty
    # Check if we have data
    c.execute("SELECT count(*) FROM diseases")
    if c.fetchone()[0] == 0:
        print("Populating database from CSVs...")
        
        # Load descriptions
        desc_df = pd.read_csv('data/symptom_description.csv')
        for index, row in desc_df.iterrows():
            c.execute("INSERT OR IGNORE INTO diseases (name, description) VALUES (?, ?)", (row['Disease'].strip(), row['Description']))
        
        # Load medicines
        med_df = pd.read_csv('data/medicine.csv')
        for index, row in med_df.iterrows():
            disease_name = row['Disease'].strip()
            # Get disease ID
            c.execute("SELECT id FROM diseases WHERE name=?", (disease_name,))
            res = c.fetchone()
            if res:
                disease_id = res[0]
                # Default values for now, can be updated by admin or more detailed CSV later
                dosage = "As prescribed by doctor"
                min_age = 0
                contraindications = ""
                
                # Add specific logic for demo purposes
                med_name = row['Medicine']
                if "Aspirin" in med_name:
                    min_age = 16
                    contraindications = "Stomach Ulcers, Bleeding Disorders"
                if "Paracetamol" in med_name:
                    dosage = "500mg every 6 hours"
                
                # Generate severity-based dosages
                dosage_mild = "Low Dose/Frequency: " + dosage
                dosage_moderate = "Standard Dose: " + dosage
                dosage_severe = "High Dose/Close Monitoring: " + dosage
                
                c.execute("INSERT INTO medicines (disease_id, name, dosage, dosage_mild, dosage_moderate, dosage_severe, min_age, contraindications) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", 
                          (disease_id, med_name, dosage, dosage_mild, dosage_moderate, dosage_severe, min_age, contraindications))

        
        # Populate Side Effects (Sample Data)
        side_effects_data = [
            ("Aspirin", "Nausea", "Low"),
            ("Aspirin", "Gastric Bleeding", "High"),
            ("Paracetamol", "Liver Damage (high dose)", "High"),
            ("Paracetamol", "Rash", "Low"),
            ("Ibuprofen", "Stomach Pain", "Moderate"),
            ("Amoxicillin", "Diarrhea", "moderate"),
            ("Metformin", "Lactic Acidosis", "High"),
            ("Insulin", "Hypoglycemia", "High"),
            ("Prednisone", "Weight Gain", "Moderate"),
            ("Prednisone", "Mood Changes", "Moderate"),
        ]
        
        for med, effect, risk in side_effects_data:
             c.execute("INSERT INTO side_effects (medicine_name, side_effect, risk_level) VALUES (?, ?, ?)", (med, effect, risk))

        # Load precautions

        # Load precautions
        prec_df = pd.read_csv('data/symptom_precaution.csv')
        for index, row in prec_df.iterrows():
            disease_name = row['Disease'].strip()
            c.execute("SELECT id FROM diseases WHERE name=?", (disease_name,))
            res = c.fetchone()
            if res:
                disease_id = res[0]
                c.execute("INSERT INTO precautions (disease_id, precaution_1, precaution_2, precaution_3, precaution_4) VALUES (?, ?, ?, ?, ?)", 
                          (disease_id, row['Precaution_1'], row['Precaution_2'], row['Precaution_3'], row['Precaution_4']))

    conn.commit()
    conn.close()
    print("Database initialized.")

if __name__ == '__main__':
    init_db()
