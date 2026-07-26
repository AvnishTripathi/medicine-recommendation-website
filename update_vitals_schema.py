import sqlite3

def update_schema():
    print("--- Updating Schema for Vitals ---")
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    
    try:
        c.execute('''CREATE TABLE IF NOT EXISTS patient_vitals (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        patient_id INTEGER,
                        heart_rate INTEGER,
                        sugar_level INTEGER,
                        bp_systolic INTEGER,
                        bp_diastolic INTEGER,
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY(patient_id) REFERENCES patient_profile(patient_id)
                    )''')
        print("✅ Created 'patient_vitals' table.")
    except Exception as e:
        print(f"❌ Error creating table: {e}")

    conn.commit()
    conn.close()
    print("--- Schema Update Complete ---")

if __name__ == "__main__":
    update_schema()
