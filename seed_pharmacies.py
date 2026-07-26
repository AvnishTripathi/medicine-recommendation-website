import sqlite3
import random

def seed_pharmacies():
    print("--- Seeding Pharmacies & Stock ---")
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    
    # 1. Create Tables
    c.execute('''CREATE TABLE IF NOT EXISTS pharmacies (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    address TEXT,
                    phone TEXT,
                    rating REAL DEFAULT 4.0
                )''')

    c.execute('''CREATE TABLE IF NOT EXISTS pharmacy_stock (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pharmacy_id INTEGER,
                    medicine_name TEXT,
                    stock_count INTEGER,
                    price REAL,
                    FOREIGN KEY(pharmacy_id) REFERENCES pharmacies(id)
                )''')
    print("✅ Created tables.")

    # 2. Insert Pharmacies (if empty)
    check = c.execute("SELECT count(*) FROM pharmacies").fetchone()[0]
    if check == 0:
        pharmacies = [
            ("City Care Pharmacy", "123 Main St, Central Market", "+91 98765 43210", 4.5),
            ("Green Cross Meds", "45 Park Avenue, North Block", "+91 87654 32109", 4.2),
            ("Wellness 24x7", "88 Station Road, West End", "+91 76543 21098", 4.8),
            ("Apollo Diagnostics & Meds", "Sector 14, Tech Park", "+91 65432 10987", 4.6),
            ("Discount Pharma", "Old City, Bazaar St", "+91 54321 09876", 3.9)
        ]
        c.executemany("INSERT INTO pharmacies (name, address, phone, rating) VALUES (?, ?, ?, ?)", pharmacies)
        print(f"✅ inserted {len(pharmacies)} pharmacies.")
    else:
        print("ℹ️ Pharmacies already exist.")

    # 3. Seed Stock (Link to existing medicines)
    # Get all medicine names from the main medicines table or just use a mock list if table is empty/complex
    # We will try to fetch from 'medicines' table if it exists, else use mock.
    try:
        meds = c.execute("SELECT name FROM medicines").fetchall()
        med_names = [m[0] for m in meds]
    except:
        med_names = []
    
    if not med_names:
        print("⚠️ 'medicines' table empty or missing. Using mock medicine list.")
        med_names = ["Paracetamol", "Amoxicillin", "Ibuprofen", "Cetirizine", "Aspirin", "Metformin"]

    # Clear old stock to re-seed cleanly if needed, or just append. Let's clear to ensure coverage.
    c.execute("DELETE FROM pharmacy_stock")
    
    pharm_ids = c.execute("SELECT id FROM pharmacies").fetchall()
    pharm_ids = [p[0] for p in pharm_ids]

    count = 0
    for m in med_names:
        # Each medicine is available in random 3-5 pharmacies
        avail_in = random.sample(pharm_ids, k=random.randint(min(len(pharm_ids), 3), len(pharm_ids)))
        for pid in avail_in:
            stock = random.randint(0, 50) # Some might be 0 to show out of stock? No, let's keep 0 separate.
            if random.random() > 0.1: # 90% chance to be in stock
                 stock = random.randint(5, 100)
            else:
                 stock = 0
            
            price = round(random.uniform(50, 500), 2)
            c.execute("INSERT INTO pharmacy_stock (pharmacy_id, medicine_name, stock_count, price) VALUES (?, ?, ?, ?)",
                      (pid, m, stock, price))
            count += 1
            
    print(f"✅ Seeded {count} stock entries.")

    conn.commit()
    conn.close()
    print("--- Seeding Complete ---")

if __name__ == "__main__":
    seed_pharmacies()
