import sqlite3

def update_schema():
    print("--- Updating Schema for Appointments ---")
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    
    try:
        c.execute('''CREATE TABLE IF NOT EXISTS appointments (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        patient_id INTEGER,
                        doctor_name TEXT,
                        appointment_time DATETIME,
                        status TEXT DEFAULT 'Scheduled',
                        meeting_link TEXT,
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY(patient_id) REFERENCES patient_profile(patient_id)
                    )''')
        print("✅ Created 'appointments' table.")
    except Exception as e:
        print(f"❌ Error creating table: {e}")

    conn.commit()
    conn.close()
    print("--- Schema Update Complete ---")

if __name__ == "__main__":
    update_schema()
