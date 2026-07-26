from flask import Flask, request, render_template, redirect, url_for, flash, session, abort
from utils import cipher_suite
import pickle
import numpy as np
import pandas as pd
import sqlite3
import os
from deep_translator import GoogleTranslator
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import logging
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps

# Configure logging
logging.basicConfig(filename='app.log', level=logging.DEBUG, 
                    format='%(asctime)s - %(levelname)s - %(message)s')

app = Flask(__name__)
app.secret_key = 'superdev_secret_key'  # Change this for production


# --- Security Decorators ---
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login', next=request.url))
        return f(*args, **kwargs)
    return decorated_function

def role_required(allowed_roles):
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if 'user_id' not in session:
                 return redirect(url_for('login'))
            
            # Default to patient if no role (shouldn't happen with new DB)
            user_role = session.get('role', 'patient')
            if user_role not in allowed_roles:
                abort(403) # Forbidden
            return f(*args, **kwargs)
        return decorated_function
    return decorator

# Load Model and Symptoms
model = None
symptoms_list = None
effectiveness_model = None
label_encoders = None

def load_resources():
    global model, symptoms_list, effectiveness_model, label_encoders
    try:
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('symptoms.pkl', 'rb') as f:
            symptoms_list = pickle.load(f)
        with open('effectiveness_model.pkl', 'rb') as f:
            effectiveness_model = pickle.load(f)
        with open('label_encoders.pkl', 'rb') as f:
            label_encoders = pickle.load(f)
    except FileNotFoundError:
        print("Model or symptoms file not found. Please run train_model.py first.")

def get_db_connection():
    conn = sqlite3.connect('database.db')
    conn.row_factory = sqlite3.Row
    return conn

@app.route('/')
def index():
    if symptoms_list is None:
        load_resources()
    return render_template('index.html', symptoms=symptoms_list)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or symptoms_list is None or effectiveness_model is None:
        load_resources()
        if model is None:
            flash("Model not loaded. Please contact admin.", "danger")
            return redirect(url_for('index'))

    if request.method == 'POST':
        user_symptoms = request.form.getlist('symptoms')
        severity = request.form.get('severity', 'moderate')
        
        # Prepare input vector
        input_vector = np.zeros(len(symptoms_list))
        for symptom in user_symptoms:
            if symptom in symptoms_list:
                index = symptoms_list.index(symptom)
                input_vector[index] = 1
        
        # Predict
        # Fix: UserWarning: X does not have valid feature names, but MultinomialNB was fitted with feature names
        input_df = pd.DataFrame([input_vector], columns=symptoms_list)
        prediction = model.predict(input_df)[0]
        
        # Save symptoms to DB
        patient_id = session.get('patient_id')
        logging.info(f"Predict Route: Retrieved patient_id from session: {patient_id}")
        
        conn = get_db_connection()
        if patient_id:
            try:
                for symptom in user_symptoms:
                    conn.execute("INSERT INTO patient_symptoms (patient_id, symptom_name) VALUES (?, ?)", (patient_id, symptom))
                conn.commit()
                logging.info(f"Predict Route: Successfully saved {len(user_symptoms)} symptoms for patient {patient_id}")
            except Exception as e:
                logging.error(f"Predict Route: Error saving symptoms: {e}")
        else:
            logging.warning("Predict Route: No patient_id in session, skipping symptom save.")
        
        # Fetch details from DB
        disease_info = conn.execute('SELECT * FROM diseases WHERE name = ?', (prediction,)).fetchone()
        
        if disease_info:
            disease_id = disease_info['id']
            description = disease_info['description']
            
            description = disease_info['description']
            
            # Fetch medicines with details
            meds_rows = conn.execute('SELECT name, dosage_mild, dosage_moderate, dosage_severe, min_age, contraindications FROM medicines WHERE disease_id = ?', (disease_id,)).fetchall()
            
            # Fetch patient profile for filtering
            # Fetch patient profile for filtering
            patient_profile = None
            if patient_id:
                 # Fetch allergies AND medical_history (Fix: Added medical_history)
                 patient_profile_row = conn.execute('SELECT age, allergies, medical_history FROM patient_profile WHERE patient_id = ?', (patient_id,)).fetchone()
                 
                 if patient_profile_row:
                     patient_profile = dict(patient_profile_row)
                     # Decrypt sensitive data
                     patient_profile['allergies'] = cipher_suite.decrypt(patient_profile['allergies'])
                     patient_profile['medical_history'] = cipher_suite.decrypt(patient_profile['medical_history'])

            final_meds = []
            warnings = []
            
            for row in meds_rows:
                med_name = row['name']
                
                # Select dosage based on severity
                if severity == 'mild':
                    dosage = row['dosage_mild']
                elif severity == 'severe':
                    dosage = row['dosage_severe']
                else:
                    dosage = row['dosage_moderate']
                    
                # Fallback if specific dosage is missing (though our DB init handles it)
                if not dosage:
                    dosage = row['dosage_moderate'] if row['dosage_moderate'] else "Consult Doctor"

                min_age = row['min_age']
                contra = row['contraindications']
                is_safe = True
                
                if patient_profile:
                    # Age Check
                    try:
                         patient_age = int(patient_profile['age'])
                         if patient_age < min_age:
                             is_safe = False
                             warnings.append(f"Caution: {med_name} is not recommended for age < {min_age}")
                    except:
                        pass
                    
                    # Allergy Check
                    if patient_profile['allergies'] and med_name.lower() in patient_profile['allergies'].lower():
                        is_safe = False
                        warnings.append(f"WARNING: Patient is allergic to {med_name}")

                # Effectiveness Prediction
                eff_score = 0
                try:
                    # Default Age if not logged in = 30
                    u_age = 30
                    if patient_profile:
                         try:
                             u_age = int(patient_profile['age'])
                         except:
                             pass
                    
                    # Clean strings for encoding (handle lookup errors safely)
                    d_enc = -1
                    m_enc = -1
                    
                    # Note: We are using encoders trained on specific strings. 
                    # If new med/disease appears that wasn't in training, this will fail or need fallback.
                    # Since we used random choice from specific lists in training, we need to handle "unseen labels".
                    
                    # Helper to safely encode
                    def safe_transform(encoder, value):
                        try:
                            return encoder.transform([value])[0]
                        except:
                            # Fallback: return a random class or 0
                            return 0
                            
                    d_enc = safe_transform(label_encoders['disease'], prediction)
                    m_enc = safe_transform(label_encoders['medicine'], med_name)
                    
                    # Encode Severity
                    sev_enc = 1 # Moderate default
                    if severity == 'mild': sev_enc = 0
                    elif severity == 'severe': sev_enc = 2
                    
                    # Predict
                    eff_input = pd.DataFrame([[u_age, d_enc, m_enc, sev_enc]], columns=['Age', 'Disease_Encoded', 'Medicine_Encoded', 'Severity'])
                    eff_score = int(effectiveness_model.predict(eff_input)[0])
                    
                except Exception as e:
                    logging.error(f"Effectiveness Prediction Error: {e}")
                    eff_score = 85 # Fallback default

                final_meds.append({'name': med_name, 'dosage': dosage, 'contraindications': contra, 'is_safe': is_safe, 'effectiveness': eff_score})
            
            # Check for Medicine Interactions
            if len(final_meds) > 1:
                interaction_rows = conn.execute('SELECT medicine_1, medicine_2, risk_level FROM medicine_interactions').fetchall()
                for i in range(len(final_meds)):
                    for j in range(i + 1, len(final_meds)):
                        m1 = final_meds[i]['name']
                        m2 = final_meds[j]['name']
                        
                        m1_clean = m1.strip()
                        m2_clean = m2.strip()
                        
                        for row in interaction_rows:
                            db_m1 = row['medicine_1'].strip()
                            db_m2 = row['medicine_2'].strip()
                            risk = row['risk_level']
                            
                            # Check both directions
                            if (m1_clean.lower() == db_m1.lower() and m2_clean.lower() == db_m2.lower()) or \
                               (m1_clean.lower() == db_m2.lower() and m2_clean.lower() == db_m1.lower()):
                                warnings.append(f"⚠️ Interaction Warning: {m1_clean} + {m2_clean} -> {risk}")
            prec_row = conn.execute('SELECT * FROM precautions WHERE disease_id = ?', (disease_id,)).fetchone()
            precaution_list = []
            if prec_row:
                precaution_list = [prec_row['precaution_1'], prec_row['precaution_2'], prec_row['precaution_3'], prec_row['precaution_4']]
            
            conn.close()
            return render_template('result.html', disease=prediction, description=description, meds=final_meds, warnings=warnings, precautions=precaution_list)
        else:
            conn.close()
            return render_template('result.html', disease=prediction, description="No detailed information available.", meds=[], precautions=[])


@app.route('/api/chat', methods=['POST'])
def chat():
    if model is None or symptoms_list is None:
        load_resources()
        
    try:
        data = request.json
        user_message = data.get('message', '')
        
        if not user_message:
            return {'response': "Please say something."}

        # Translate to English
        translated_text = GoogleTranslator(source='auto', target='en').translate(user_message)
        print(f"User (Translated): {translated_text}")
        

        # Global: Handle Greetings/Thanks
        if 'thank' in translated_text.lower():
            return {'response': "Welcome! If you have any doubt consult me."}

        # Initialize Session State
        if 'chat_state' not in session:
            session['chat_state'] = 'INIT'

            session['patient_data'] = {}

        state = session['chat_state']
        response_text = ""
        
        # State Machine
        if state == 'INIT':
            response_text = "Hello! I am your AI Medical Assistant. Before we start, may I have your registration details? (Say 'Yes' to register or 'No' to skip)"
            session['chat_state'] = 'CONFIRM_REG'
            
        elif state == 'CONFIRM_REG':
            if 'yes' in translated_text.lower():
                response_text = "Great. What is your full name?"
                session['chat_state'] = 'ASK_NAME'
            else:
                response_text = "Okay, skipping registration. Please describe your symptoms."
                session['chat_state'] = 'ASK_SYMPTOMS'
                
        elif state == 'ASK_NAME':
            session['patient_data']['name'] = translated_text
            response_text = f"Thanks {translated_text}. How old are you?"
            session['chat_state'] = 'ASK_AGE'
            
        elif state == 'ASK_AGE':
            session['patient_data']['age'] = translated_text
            response_text = "Got it. What is your gender?"
            session['chat_state'] = 'ASK_GENDER'
            
        elif state == 'ASK_GENDER':
            session['patient_data']['gender'] = translated_text
            response_text = "Where do you live (Address)?"
            session['chat_state'] = 'ASK_ADDRESS'
            
        elif state == 'ASK_ADDRESS':
            session['patient_data']['address'] = translated_text
            response_text = "What is your phone number?"
            session['chat_state'] = 'ASK_PHONE'
            
        elif state == 'ASK_PHONE':
            session['patient_data']['phone'] = translated_text
            response_text = "Registration complete. Now, please describe your symptoms."
            session['chat_state'] = 'ASK_SYMPTOMS'
            
        elif state == 'ASK_SYMPTOMS':
            # Extract Symptoms
            found_symptoms = []
            readable_symptoms = {s.replace('_', ' '): s for s in symptoms_list}
            
            for readable, original in readable_symptoms.items():
                if readable in translated_text.lower():
                    found_symptoms.append(original)
                
            if not found_symptoms:
                return {
                    'response': f"I understood: '{translated_text}', but I couldn't identify specific symptoms. Please try again (e.g., 'fever', 'headache').",
                    'found_symptoms': []
                }
                
            # Predict
            input_vector = np.zeros(len(symptoms_list))
            for symptom in found_symptoms:
                index = symptoms_list.index(symptom)
                input_vector[index] = 1
                
            input_df = pd.DataFrame([input_vector], columns=symptoms_list)
            prediction = model.predict(input_df)[0]
            
            # DB Lookup
            conn = get_db_connection()
            disease_info = conn.execute('SELECT * FROM diseases WHERE name = ?', (prediction,)).fetchone()
            
            response_text = f"Based on your symptoms, you might have **{prediction}**."
            
            if disease_info:
                # Fetch medicines with details
                meds_rows = conn.execute('SELECT name, dosage, min_age, contraindications FROM medicines WHERE disease_id = ?', (disease_info['id'],)).fetchall()
                
                patient_profile = None
                if patient_id:
                     patient_profile = conn.execute('SELECT age, allergies FROM patient_profile WHERE patient_id = ?', (patient_id,)).fetchone()
                
                final_meds = []
                warnings = []
                
                for row in meds_rows:
                    med_name = row['name']
                    dosage = row['dosage']
                    min_age = row['min_age']
                    contra = row['contraindications']
                    is_safe = True
                    reason = ""
                    
                    if patient_profile:
                        # Age Check
                        try:
                            patient_age = int(patient_profile['age'])
                            if patient_age < min_age:
                                is_safe = False
                                reason = f"Not recommended for age < {min_age}"
                        except:
                            pass # Handle age parsing error
                            
                        # Allergy Check
                        if patient_profile['allergies'] and med_name.lower() in patient_profile['allergies'].lower():
                             is_safe = False
                             reason = f"Allergic to {med_name}"
                             
                    if is_safe:
                        # Fetch Side Effects
                        # Case-insensitive match using LIKE
                        side_effects_rows = conn.execute('SELECT side_effect, risk_level FROM side_effects WHERE medicine_name LIKE ?', ( med_name.strip(),)).fetchall()
                        
                        med_side_effects = []
                        high_risk_found = False
                        
                        high_risk_count = 0
                        moderate_risk_count = 0
                        
                        for se_row in side_effects_rows:
                            effect = se_row['side_effect']
                            risk = se_row['risk_level']
                            
                            # Risk Logic: Check conflict with patient history
                            risk_warning = ""
                            if patient_profile:
                                if patient_profile['allergies'] and effect.lower() in patient_profile['allergies'].lower(): # Simple keyword match
                                    risk_warning = " (Risk: High - Matches Allergy)"
                                    high_risk_found = True
                                elif patient_profile['medical_history'] and effect.lower() in patient_profile['medical_history'].lower():
                                    risk_warning = " (Risk: High - Matches History)"
                                    high_risk_found = True
                                elif risk.lower() == 'high':
                                     risk_warning = " (Risk: High)"
                            
                            if risk.lower() == 'high':
                                high_risk_count += 1
                            elif risk.lower() == 'moderate':
                                moderate_risk_count += 1
                            
                            med_side_effects.append({'effect': effect, 'risk': risk, 'warning': risk_warning})

                        # Calculate Aggregate Risk
                        aggregate_risk = "Low"
                        if high_risk_found:
                            aggregate_risk = "High"
                        elif high_risk_count > 0:
                             # If more than 1 high risk side effect or specific high risk condition
                             if high_risk_count > 1:
                                 aggregate_risk = "High"
                             else:
                                 aggregate_risk = "Medium"
                        elif moderate_risk_count > 2:
                            aggregate_risk = "Medium"
                            
                        # If unknown/logic gaps, default to low unless proven otherwise

                        final_meds.append({
                            'name': med_name, 
                            'dosage': dosage, 
                            'contraindications': contra, 
                            'is_safe': is_safe,
                            'side_effects': med_side_effects,
                            'high_risk': high_risk_found,
                            'aggregate_risk': aggregate_risk
                        })
                    else:
                        final_meds.append({'name': med_name, 'dosage': dosage, 'contraindications': contra, 'is_safe': is_safe})
                        warnings.append(f"{med_name}: {reason}")
                
                # Check for Medicine Interactions
                with open("debug_log.txt", "a") as f:
                    f.write(f"DEBUG: final_meds length: {len(final_meds)}\n")
                    for fm in final_meds:
                        f.write(f"DEBUG: med: {fm['name']}\n")

                if len(final_meds) > 1:
                    interaction_rows = conn.execute('SELECT medicine_1, medicine_2, risk_level FROM medicine_interactions').fetchall()
                    # Create a quick lookup set or just iterate (dataset is small)
                    # Let's simple iterate for now
                    for i in range(len(final_meds)):
                        for j in range(i + 1, len(final_meds)):
                            m1 = final_meds[i]['name']
                            m2 = final_meds[j]['name']
                            
                            m1_clean = m1.strip()
                            m2_clean = m2.strip()
                            
                            with open("debug_log.txt", "a") as f:
                                f.write(f"Comparing '{m1_clean}' and '{m2_clean}'\n")
                            
                            for row in interaction_rows:
                                db_m1 = row['medicine_1'].strip()
                                db_m2 = row['medicine_2'].strip()
                                risk = row['risk_level']
                                
                                # Check both directions
                                if (m1_clean.lower() == db_m1.lower() and m2_clean.lower() == db_m2.lower()) or \
                                   (m1_clean.lower() == db_m2.lower() and m2_clean.lower() == db_m1.lower()):
                                    with open("debug_log.txt", "a") as f:
                                        f.write(f"MATCH FOUND: {m1_clean} + {m2_clean}\n")
                                    warnings.append(f"⚠️ Interaction Warning: {m1_clean} + {m2_clean} -> {risk}")


                if final_meds:
                    response_text += "<br><br><b>Recommended Medicines:</b><ul>"
                    for m in final_meds:
                        response_text += f"<li>{m['name']} - {m['dosage']}</li>"
                    response_text += "</ul>"
                
                if warnings:
                    response_text += "<br><br><b>Warnings:</b><ul>"
                    for w in warnings:
                         response_text += f"<li style='color:red'>{w}</li>"
                    response_text += "</ul>"
                    
                prec_row = conn.execute('SELECT * FROM precautions WHERE disease_id = ?', (disease_info['id'],)).fetchone()
                if prec_row:
                     precs = [p for p in [prec_row['precaution_1'], prec_row['precaution_2'], prec_row['precaution_3'], prec_row['precaution_4']] if p]
                     if precs:
                         response_text += f"<br><br><b>Precautions:</b> {', '.join(precs)}"
            
            # Save Patient Data
            p_data = session.get('patient_data', {})
            patient_id = session.get('patient_id', 0)
            
            if p_data:
                try:
                    cur = conn.cursor()
                    cur.execute("INSERT INTO patients (name, age, gender, address, phone, disease) VALUES (?, ?, ?, ?, ?, ?)",
                                 (p_data.get('name'), p_data.get('age'), p_data.get('gender'), p_data.get('address'), p_data.get('phone'), prediction))
                    patient_id = cur.lastrowid
                    print("Patient data saved.")
                except Exception as e:
                    print(f"DB Error: {e}")

            # Always Save Consultation for Doctor Review
            try:
                import json
                meds_json = json.dumps(final_meds)
                symptoms_str = ", ".join(user_symptoms)
                print(f"DEBUG: Attempting to save consultation for patient {patient_id}", flush=True)
                conn.execute("INSERT INTO consultations (patient_id, symptoms, predicted_disease, ai_medicines) VALUES (?, ?, ?, ?)",
                             (patient_id, symptoms_str, prediction, meds_json))
                conn.commit()
                print("DEBUG: Consultation saved successfully.", flush=True)
            except Exception as e:
                 print(f"DEBUG: DB Consultation Error: {e}", flush=True)
            
            conn.close()
            
            # Reset State
            session['chat_state'] = 'INIT'
            session['patient_data'] = {}
            response_text += "<br><br><i>Consult a doctor for verification.</i>"
        
        return {
            'response': response_text,
            'disease': 'N/A'
        }
        
    except Exception as e:
        print(f"Error: {e}")
        return {'response': "Sorry, I encountered an error."}

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        confirm = request.form['confirm_password']
        
        if password != confirm:
            flash('Passwords do not match', 'danger')
            return redirect(url_for('register'))
            
        conn = get_db_connection()
        try:
            hashed_pw = generate_password_hash(password)
            conn.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)", (username, hashed_pw, 'patient'))
            conn.commit()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username already exists.', 'danger')
        except Exception as e:
            flash(f'Error: {e}', 'danger')
        finally:
            conn.close()
            
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
        
        if user and check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['role'] = user['role']
            session['admin_logged_in'] = True # Legacy support
            
            # Load Linked Patient Profile
            profile = conn.execute('SELECT patient_id FROM patient_profile WHERE user_id = ?', (user['id'],)).fetchone()
            if profile:
                session['patient_id'] = profile['patient_id']
            
            conn.close()
            
            flash('Logged in successfully', 'success')
            
            next_url = request.args.get('next')
            if next_url:
                return redirect(next_url)
            
            if user['role'] in ['admin', 'doctor']:
                return redirect(url_for('admin'))
            else:
                return redirect(url_for('index'))
        else:
            conn.close()
            flash('Invalid credentials', 'danger')
            
    return render_template('login.html')

@app.route('/vitals')
@login_required
def vitals():
    patient_id = session.get('patient_id')
    if not patient_id:
        flash('Please create a patient profile first.', 'warning')
        return redirect(url_for('profile'))
        
    conn = get_db_connection()
    readings = conn.execute('SELECT * FROM patient_vitals WHERE patient_id = ? ORDER BY timestamp DESC LIMIT 20', (patient_id,)).fetchall()
    conn.close()
    
    # Calculate simple stats if needed (latest)
    latest = readings[0] if readings else None
    
    return render_template('vitals.html', readings=readings, latest=latest)

@app.route('/vitals/add', methods=['POST'])
@login_required
def add_vitals():
    patient_id = session.get('patient_id')
    if not patient_id:
        flash('No patient profile found.', 'danger')
        return redirect(url_for('vitals'))
        
    try:
        hr = request.form.get('heart_rate')
        sugar = request.form.get('sugar_level')
        systolic = request.form.get('bp_systolic')
        diastolic = request.form.get('bp_diastolic')
        
        conn = get_db_connection()
        conn.execute('''INSERT INTO patient_vitals (patient_id, heart_rate, sugar_level, bp_systolic, bp_diastolic)
                        VALUES (?, ?, ?, ?, ?)''', (patient_id, hr, sugar, systolic, diastolic))
        conn.commit()
        conn.close()
        flash('Vitals synced successfully!', 'success')
    except Exception as e:
        flash(f'Error syncing data: {e}', 'danger')
        
    return redirect(url_for('vitals'))

@app.route('/appointments')
@login_required
def appointments():
    conn = get_db_connection()
    user_role = session.get('role')
    patient_id = session.get('patient_id')
    
    if user_role == 'doctor' or user_role == 'admin':
        # Doctors see all appointments
        apps = conn.execute('SELECT a.*, p.name as patient_name FROM appointments a LEFT JOIN patient_profile pp ON a.patient_id = pp.patient_id LEFT JOIN patients p ON p.id = pp.patient_id ORDER BY appointment_time ASC').fetchall() # Note: Join specific to your schema, assuming linking
    else:
        # Patients see their own
        if not patient_id:
             flash('Please create a profile first.', 'warning')
             return redirect(url_for('profile'))
        apps = conn.execute('SELECT * FROM appointments WHERE patient_id = ? ORDER BY appointment_time ASC', (patient_id,)).fetchall()

    conn.close()
    return render_template('appointments.html', appointments=apps, role=user_role)

@app.route('/appointments/book', methods=['POST'])
@login_required
def book_appointment():
    patient_id = session.get('patient_id')
    if not patient_id:
         flash('Please create a profile first.', 'warning')
         return redirect(url_for('profile'))

    date_time = request.form.get('appointment_time') # Format: 2023-10-27T14:30
    doctor = "Dr. Amit Sharma" # Hardcoded for now or fetch from select

    # Generate Jitsi Link
    import time
    timestamp = int(time.time())
    meeting_link = f"https://meet.jit.si/Samvada_Consultation_{patient_id}_{timestamp}"

    conn = get_db_connection()
    try:
        conn.execute("INSERT INTO appointments (patient_id, doctor_name, appointment_time, meeting_link) VALUES (?, ?, ?, ?)",
                     (patient_id, doctor, date_time, meeting_link))
        conn.commit()
        flash('Appointment booked successfully!', 'success')
    except Exception as e:
        flash(f'Error booking appointment: {e}', 'danger')
    finally:
        conn.close()
        
    return redirect(url_for('appointments'))

@app.route('/pharmacies')
def pharmacies_list():
    query_med = request.args.get('medicine', '').strip()
    
    conn = get_db_connection()
    if query_med:
        # Search for pharmacies that have this medicine
        sql = '''
            SELECT p.*, s.stock_count, s.price 
            FROM pharmacies p 
            JOIN pharmacy_stock s ON p.id = s.pharmacy_id 
            WHERE s.medicine_name LIKE ? 
            ORDER BY s.stock_count DESC
        '''
        results = conn.execute(sql, (f'%{query_med}%',)).fetchall()
        pharmacies = results
    else:
        # Just list all pharmacies
        pharmacies = conn.execute('SELECT * FROM pharmacies').fetchall()
    
    conn.close()
    return render_template('pharmacies.html', pharmacies=pharmacies, search_query=query_med)

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully.', 'info')
    return redirect(url_for('login'))

@app.route('/admin')
@login_required
@role_required(['admin', 'doctor'])
def admin():
    # Helper to check permissions inside template if needed
    # (Though logic is handled by route fetch usually)
    
    conn = get_db_connection()
    diseases = conn.execute('SELECT * FROM diseases').fetchall()
    patients = conn.execute('SELECT * FROM patients ORDER BY timestamp DESC LIMIT 20').fetchall()
    consultations = conn.execute('SELECT * FROM consultations ORDER BY timestamp DESC LIMIT 20').fetchall()
    conn.close()
    return render_template('admin.html', diseases=diseases, patients=patients, consultations=consultations)

@app.route('/admin/consultation/<int:id>', methods=['GET', 'POST'])
@login_required
@role_required(['admin', 'doctor'])
def admin_consultation(id):
    conn = get_db_connection()
    if request.method == 'POST':
        override = request.form.get('override', '')
        notes = request.form.get('notes', '')
        status = request.form.get('status', 'Pending')
        
        conn.execute("UPDATE consultations SET doctor_override = ?, doctor_notes = ?, status = ? WHERE id = ?",
                     (override, notes, status, id))
        conn.commit()
        flash('Consultation updated.', 'success')
        
    # Fetch consultation details
    consultation = conn.execute('SELECT * FROM consultations WHERE id = ?', (id,)).fetchone()
    conn.close()

    if consultation is None:
        flash('Consultation not found', 'danger')
        return redirect(url_for('admin'))

    import json
    meds = []
    if consultation['ai_medicines']:
        try:
            meds = json.loads(consultation['ai_medicines'])
        except:
            pass
            
    return render_template('admin_consultation.html', consultation=consultation, meds=meds)

@app.route('/admin/retrain_model', methods=['POST'])
@login_required
@role_required(['admin', 'doctor'])
def retrain_model():
    from train_model import train_all_models
    try:
        train_all_models()
        load_resources() # Reload the new models
        flash('Models retrained successfully using latest data!', 'success')
    except Exception as e:
        flash(f'Error retraining models: {str(e)}', 'danger')
        logging.error(f"Retrain Error: {e}")
        
    return redirect(url_for('admin'))

@app.route('/profile', methods=['GET', 'POST'])
def profile():
    if request.method == 'POST':
        age = request.form['age']
        gender = request.form['gender']
        weight = request.form['weight']
        
        # Encrypt sensitive data
        allergies = cipher_suite.encrypt(request.form['allergies'])
        medical_history = cipher_suite.encrypt(request.form['existing_diseases'])
        
        past_medicines = request.form['past_medicines']

        conn = get_db_connection()
        try:
            cur = conn.cursor()
            user_id = session.get('user_id')
            
            # Check if profile exists for user, update if so (simplified to insert new for now, or update?)
            # Let's assume one profile per user.
            if user_id:
                existing = cur.execute("SELECT patient_id FROM patient_profile WHERE user_id = ?", (user_id,)).fetchone()
                if existing:
                    cur.execute('''UPDATE patient_profile 
                                   SET age=?, gender=?, weight=?, allergies=?, medical_history=?, past_medicines=?
                                   WHERE user_id=?''',
                                   (age, gender, weight, allergies, medical_history, past_medicines, user_id))
                    session['patient_id'] = existing['patient_id']
                else:
                    cur.execute('''INSERT INTO patient_profile 
                                    (age, gender, weight, allergies, medical_history, past_medicines, user_id) 
                                    VALUES (?, ?, ?, ?, ?, ?, ?)''', 
                                 (age, gender, weight, allergies, medical_history, past_medicines, user_id))
                    session['patient_id'] = cur.lastrowid
            else:
                # Legacy behavior (anonymous profile? or just insert without user_id)
                # But we want to encourage login.
                cur.execute('''INSERT INTO patient_profile 
                                (age, gender, weight, allergies, medical_history, past_medicines) 
                                VALUES (?, ?, ?, ?, ?, ?)''', 
                             (age, gender, weight, allergies, medical_history, past_medicines))
                session['patient_id'] = cur.lastrowid

            conn.commit()
            
            logging.info(f"Profile Route: Saved/Updated patient profile for User {user_id}")
            
            flash('Patient profile saved successfully!', 'success')
        except Exception as e:
            flash(f'Error creating profile: {str(e)}', 'danger')
        finally:
            conn.close()
        return redirect(url_for('index'))
    
    return render_template('profile.html')

@app.route('/add_disease', methods=['POST'])
def add_disease():
    if not session.get('admin_logged_in'):
        return redirect(url_for('login'))
        
    name = request.form['name']
    description = request.form['description']
    meds = request.form['medicines'].split(',')
    precs = request.form['precautions'].split(',') # Assume 4 comma separated
    
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute("INSERT INTO diseases (name, description) VALUES (?, ?)", (name, description))
        disease_id = cur.lastrowid
        
        for med in meds:
            cur.execute("INSERT INTO medicines (disease_id, name) VALUES (?, ?)", (disease_id, med.strip()))
            
        p1 = precs[0].strip() if len(precs) > 0 else ""
        p2 = precs[1].strip() if len(precs) > 1 else ""
        p3 = precs[2].strip() if len(precs) > 2 else ""
        p4 = precs[3].strip() if len(precs) > 3 else ""
        
        cur.execute("INSERT INTO precautions (disease_id, precaution_1, precaution_2, precaution_3, precaution_4) VALUES (?, ?, ?, ?, ?)",
                    (disease_id, p1, p2, p3, p4))
        
        conn.commit()
        flash('Disease added successfully. Note: Model needs retraining to recognize new diseases based on symptoms.', 'warning')
    except Exception as e:
        flash(f'Error adding disease: {str(e)}', 'danger')
    finally:
        conn.close()
        
    return redirect(url_for('admin'))

@app.route('/feedback', methods=['GET', 'POST'])
def feedback():
    if request.method == 'POST':
        try:
            medicine_name = request.form['medicine_name']
            disease_name = request.form.get('disease_name', 'Unknown')
            worked = request.form['worked']
            rating = request.form['rating']
            side_effects = request.form.get('side_effects', '')
            
            patient_id = session.get('patient_id', 0)
            
            conn = sqlite3.connect('database.db')
            c = conn.cursor()
            c.execute("INSERT INTO patient_feedback (patient_id, medicine_name, disease, worked, side_effects, rating) VALUES (?, ?, ?, ?, ?, ?)",
                      (patient_id, medicine_name, disease_name, worked, side_effects, rating))
            conn.commit()
            conn.close()
            
            flash("Thank you for your feedback!", "success")
            return redirect(url_for('index'))
        except Exception as e:
            logging.error(f"Feedback Error: {e}")
            flash("Error submitting feedback.", "danger")
            return redirect(url_for('index'))
            
    # GET request
    preselected_med = request.args.get('med', '')
    disease = request.args.get('disease', '')
    
    # Get all medicines for dropdown
    conn = sqlite3.connect('database.db')
    conn.row_factory = sqlite3.Row
    meds = conn.execute("SELECT name FROM medicines").fetchall()
    conn.close()
    
    medicine_list = [m['name'] for m in meds]
    
    return render_template('feedback.html', medicines=medicine_list, preselected_med=preselected_med, disease=disease)

@app.route('/my_consultations')
@login_required
def my_consultations():
    patient_id = session.get('patient_id')
    user_id = session.get('user_id')
    
    # If we don't have a patient_id in session directly, try to find one linked to the user account
    # For now, let's rely on patient_id being set. If not, show empty.
    
    conn = get_db_connection()
    consultations = []
    
    # Logic: If user is logged in, we should have patient_id.
    # However, 'users' table and 'patients' table are loosely coupled in this legacy DB.
    # We'll assume session['patient_id'] is the key.
    
    if patient_id:
        consultations_rows = conn.execute('SELECT * FROM consultations WHERE patient_id = ? ORDER BY timestamp DESC', (patient_id,)).fetchall()
        
        # Parse JSON meds for each
        import json
        for row in consultations_rows:
            c_dict = dict(row)
            try:
                c_dict['meds_list'] = json.loads(row['ai_medicines']) if row['ai_medicines'] else []
            except:
                c_dict['meds_list'] = []
            consultations.append(c_dict)
            
    conn.close()
    return render_template('my_consultations.html', consultations=consultations)

@app.route('/reminders')
@login_required
def reminders():
    patient_id = session.get('user_id') # Changed to user_id (users table) for generic login
    
    conn = get_db_connection()
    # Fetch user's reminders
    reminders = conn.execute("SELECT * FROM reminders WHERE patient_id = ?", (patient_id,)).fetchall()
    
    # Fetch medicines for dropdown
    meds = conn.execute("SELECT DISTINCT name FROM medicines ORDER BY name").fetchall()
    conn.close()
    
    medicine_list = [m['name'] for m in meds]
    
    return render_template('reminders.html', reminders=reminders, medicines=medicine_list)

@app.route('/reminders/add', methods=['POST'])
@login_required
def add_reminder():
    patient_id = session.get('user_id')
    medicine_name = request.form['medicine_name']
    reminder_time = request.form['reminder_time']
    method = request.form['method']
    
    conn = get_db_connection()
    conn.execute("INSERT INTO reminders (patient_id, medicine_name, reminder_time, method) VALUES (?, ?, ?, ?)",
                 (patient_id, medicine_name, reminder_time, method))
    conn.commit()
    conn.close()
    
    flash("Reminder set successfully!", "success")
    return redirect(url_for('reminders'))

@app.route('/reminders/delete/<int:id>', methods=['POST'])
@login_required
def delete_reminder(id):
    patient_id = session.get('user_id')
    conn = get_db_connection()
    conn.execute("DELETE FROM reminders WHERE id = ? AND patient_id = ?", (id, patient_id))
    conn.commit()
    conn.close()
    flash("Reminder deleted.", "info")
    return redirect(url_for('reminders'))

@app.route('/api/check_reminders')
def check_reminders():
    if 'user_id' not in session:
        return {'status': 'ignored'}
        
    patient_id = session['user_id']
    from datetime import datetime
    now_time = datetime.now().strftime("%H:%M")
    
    conn = get_db_connection()
    reminders = conn.execute("SELECT * FROM reminders WHERE patient_id = ? AND reminder_time = ?", 
                             (patient_id, now_time)).fetchall()
    conn.close()
    
    notifications = []
    
    if reminders:
        for r in reminders:
            msg = f"Time to take {r['medicine_name']}!"
            notifications.append({'message': msg, 'method': r['method']})
            
            # Mock Email Logic
            if r['method'] == 'Email':
                log_msg = f"[EMAIL SENT] To User {patient_id} for {r['medicine_name']} at {now_time}\n"
                with open("email_log.txt", "a") as f:
                    f.write(log_msg)
                print(log_msg.strip())

    return {'status': 'success', 'notifications': notifications}

if __name__ == '__main__':
    load_resources()
    print("Starting MedAI Recommender...")
    print("Local access: http://127.0.0.1:5001")
    print("Network access: http://192.168.0.110:5001 (or use your machine's IP)")
    app.run(host='0.0.0.0', port=5001, debug=True)

