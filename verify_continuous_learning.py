import sqlite3
import subprocess
import sys
import re

def verify_continuous_learning():
    print("--- Starting Continuous Learning Verification ---")
    
    conn = sqlite3.connect('database.db')
    cursor = conn.cursor()
    
    # 1. Setup Test Data
    print("[1/4] Inserting Test Data...")
    
    # Insert a Doctor Override
    # Scenario: User has 'itching', 'skin_rash' -> Model says 'Fungal infection' -> Doctor Overrides to 'Allergy'
    cursor.execute("""
        INSERT INTO consultations (symptoms, predicted_disease, doctor_override, status) 
        VALUES ('itching,skin_rash', 'Fungal infection', 'TEST_DISEASE_OVERRIDE', 'Completed')
    """)
    
    # Insert Patient Feedback
    # Scenario: Medicine 'Paracetamol' for 'Common Cold' -> Worked 'Yes', Rating 5
    cursor.execute("""
        INSERT INTO patient_feedback (medicine_name, disease, worked, rating)
        VALUES ('TEST_MEDICINE', 'TEST_DISEASE', 'Yes', 5)
    """)
    
    conn.commit()
    conn.close()
    print("Test data inserted.")
    
    # 2. Run Training Script
    print("[2/4] Running Model Retraining...")
    try:
        result = subprocess.run(
            [sys.executable, 'train_model.py'], 
            capture_output=True, 
            text=True, 
            check=True
        )
        output = result.stdout
        print(output)
        
    except subprocess.CalledProcessError as e:
        print(f"Error running training script: {e}")
        print(e.stdout)
        print(e.stderr)
        return

    # 3. Verify Output Logs
    print("[3/4] Verifying Output Logs...")
    
    # Check for Doctor Override
    override_match = re.search(r"Found (\d+) doctor overrides", output)
    if override_match and int(override_match.group(1)) >= 1:
        print("✅ SUCCESS: Training script detected doctor overrides.")
    else:
        print("❌ FAILURE: Training script did NOT detect doctor overrides.")
        
    # Check for Feedback
    feedback_match = re.search(r"Loaded feedback for (\d+) pairs", output)
    if feedback_match and int(feedback_match.group(1)) >= 1:
        print("✅ SUCCESS: Training script detected patient feedback.")
    else:
        print("❌ FAILURE: Training script did NOT detect patient feedback.")

    # 4. Verify Model Knowledge (Optional, relying on logs for now)
    # Ideally we would load the model and predict 'itching,skin_rash' to see if 'TEST_DISEASE_OVERRIDE' probability increased,
    # but that depends on the volume of training data vs 1 sample. 
    
    print("--- Verification Complete ---")

if __name__ == "__main__":
    verify_continuous_learning()
