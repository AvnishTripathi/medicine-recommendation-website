import sqlite3
from werkzeug.security import generate_password_hash

def seed_users():
    print("--- Seeding Users & Updating Schema ---")
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    
    # 1. Update Schema: Add user_id to patient_profile if it doesn't leave
    try:
        c.execute("ALTER TABLE patient_profile ADD COLUMN user_id INTEGER")
        print("✅ Added 'user_id' column to patient_profile table.")
    except sqlite3.OperationalError:
        print("ℹ️ 'user_id' column likely already exists in patient_profile.")

    # 2. Seed Users
    users = [
        ('admin', 'admin123', 'admin'),
        ('doctor', 'doctor123', 'doctor'),
        ('patient', 'patient123', 'patient')
    ]
    
    for username, password, role in users:
        # Check if exists
        exists = c.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        if not exists:
            pwd_hash = generate_password_hash(password)
            c.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)", (username, pwd_hash, role))
            print(f"✅ Created user: {username} ({role})")
        else:
            print(f"ℹ️ User {username} already exists.")
            
    conn.commit()
    conn.close()
    print("--- Seeding Complete ---")

if __name__ == "__main__":
    seed_users()
