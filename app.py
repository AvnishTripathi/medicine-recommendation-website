import json
import logging
import os
import pickle
import random
import re
import sqlite3
import time
from datetime import datetime
from functools import wraps
from urllib.parse import quote

import numpy as np
import pandas as pd
from deep_translator import GoogleTranslator
from flask import Flask, abort, flash, redirect, render_template, request, session, url_for
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from werkzeug.security import check_password_hash, generate_password_hash

from utils import cipher_suite

# Configure logging
logging.basicConfig(filename='app.log', level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY') or cipher_suite.key
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'


@app.after_request
def add_security_headers(response):
    """Apply baseline HTTP security headers to all responses."""
    response.headers.setdefault('X-Content-Type-Options', 'nosniff')
    response.headers.setdefault('X-Frame-Options', 'SAMEORIGIN')
    response.headers.setdefault('Referrer-Policy', 'strict-origin-when-cross-origin')
    response.headers.setdefault('Permissions-Policy', 'geolocation=(self), camera=(self), microphone=(self)')
    return response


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
    """Return a SQLite connection configured with Row factory and lock timeout."""
    db_path = os.environ.get('MEDAI_DB_PATH', 'database.db')
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_indexes(conn):
    """Create database indexes on high-frequency lookup columns for O(log N) queries."""
    index_statements = [
        "CREATE INDEX IF NOT EXISTS idx_medicines_disease ON medicines(disease_id)",
        "CREATE INDEX IF NOT EXISTS idx_precautions_disease ON precautions(disease_id)",
        "CREATE INDEX IF NOT EXISTS idx_consultations_patient ON consultations(patient_id)",
        "CREATE INDEX IF NOT EXISTS idx_reminders_patient_time ON reminders(patient_id, reminder_time)",
        "CREATE INDEX IF NOT EXISTS idx_vitals_patient ON patient_vitals(patient_id)",
        "CREATE INDEX IF NOT EXISTS idx_appointments_patient ON appointments(patient_id)",
        "CREATE INDEX IF NOT EXISTS idx_pharmacy_stock_med ON pharmacy_stock(medicine_name)",
        "CREATE INDEX IF NOT EXISTS idx_payments_txn ON payments(transaction_id)",
    ]
    for stmt in index_statements:
        conn.execute(stmt)
    conn.commit()

def get_jan_aushadhi_info(med_name):
    """Return low-cost Jan Aushadhi generic equivalent and estimated savings."""
    name_low = (med_name or '').lower()
    mapping = [
        ('paracetamol', 'Paracetamol 500mg (Jan Aushadhi)', 11, 45),
        ('acetaminophen', 'Paracetamol 500mg (Jan Aushadhi)', 11, 45),
        ('ibuprofen', 'Ibuprofen 400mg (Jan Aushadhi)', 14, 65),
        ('amoxicillin', 'Amoxicillin 500mg (Jan Aushadhi)', 28, 130),
        ('azithromycin', 'Azithromycin 500mg (Jan Aushadhi)', 35, 145),
        ('metformin', 'Metformin 500mg (Jan Aushadhi)', 15, 70),
        ('cetirizine', 'Cetirizine 10mg (Jan Aushadhi)', 7, 38),
        ('omeprazole', 'Omeprazole 20mg (Jan Aushadhi)', 12, 75),
        ('pantoprazole', 'Pantoprazole 40mg (Jan Aushadhi)', 14, 95),
        ('aspirin', 'Aspirin 75mg (Jan Aushadhi)', 8, 35),
        ('ciprofloxacin', 'Ciprofloxacin 500mg (Jan Aushadhi)', 24, 110),
        ('prednisone', 'Prednisolone 10mg (Jan Aushadhi)', 12, 55),
        ('chlorpheniramine', 'CPM 4mg (Jan Aushadhi)', 6, 32),
        ('ors', 'ORS Powder Sachet (Jan Aushadhi)', 5, 22),
    ]
    for key, gen_name, gen_price, brand_price in mapping:
        if key in name_low:
            return gen_name, gen_price, brand_price
    return f"{med_name} (Generic / Jan Aushadhi)", 18, 90


def get_visual_schedule(dosage):
    """Convert dosage text into simple visual icons for rural/non-reader patients."""
    d = (dosage or '').lower()
    if 'twice' in d or '12 hours' in d or 'bd' in d:
        return '☀️ Morning & 🌙 Night (After Food)'
    if 'thrice' in d or '8 hours' in d or '6 hours' in d or 'tds' in d:
        return '☀️ Morning • 🌤️ Afternoon • 🌙 Night'
    if 'night' in d or 'bedtime' in d:
        return '🌙 Night Only (Before Sleep)'
    return '☀️ Morning (After Food) — Follow Doctor Note'


def ensure_aid_table(conn):
    conn.execute('''CREATE TABLE IF NOT EXISTS hospital_aid_requests (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        patient_name TEXT NOT NULL,
        state TEXT DEFAULT '',
        village TEXT NOT NULL,
        phone TEXT,
        card_type TEXT NOT NULL,
        disease TEXT,
        hospital_name TEXT NOT NULL,
        aid_token TEXT,
        status TEXT DEFAULT 'Pending',
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )''')
    cols = [c[1] for c in conn.execute("PRAGMA table_info(hospital_aid_requests)").fetchall()]
    if 'state' not in cols:
        conn.execute("ALTER TABLE hospital_aid_requests ADD COLUMN state TEXT DEFAULT ''")
    conn.commit()


INDIAN_STATES = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
    "Delhi", "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jammu & Kashmir",
    "Jharkhand", "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra",
    "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Punjab",
    "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana", "Tripura",
    "Uttar Pradesh", "Uttarakhand", "West Bengal", "Other / UT"
]


@app.context_processor
def inject_state_context():
    return {
        'indian_states': INDIAN_STATES,
        'selected_state': session.get('selected_state', 'All India')
    }


MERCHANT_UPI_ID = os.environ.get('MEDAI_UPI_ID', 'medairecommender@upi')
MERCHANT_NAME = 'MedAI Recommender'


def ensure_payment_tables(conn):
    conn.execute('''CREATE TABLE IF NOT EXISTS payments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        payer_name TEXT DEFAULT '',
        service_type TEXT NOT NULL,
        amount REAL NOT NULL,
        payment_method TEXT NOT NULL,
        transaction_id TEXT NOT NULL,
        utr_number TEXT DEFAULT '',
        status TEXT DEFAULT 'Paid',
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )''')
    p_cols = [c[1] for c in conn.execute("PRAGMA table_info(payments)").fetchall()]
    if 'payer_name' not in p_cols:
        conn.execute("ALTER TABLE payments ADD COLUMN payer_name TEXT DEFAULT ''")
    if 'utr_number' not in p_cols:
        conn.execute("ALTER TABLE payments ADD COLUMN utr_number TEXT DEFAULT ''")
    cols = [c[1] for c in conn.execute("PRAGMA table_info(appointments)").fetchall()]
    if 'payment_amount' not in cols:
        conn.execute("ALTER TABLE appointments ADD COLUMN payment_amount REAL DEFAULT 0")
    if 'payment_method' not in cols:
        conn.execute("ALTER TABLE appointments ADD COLUMN payment_method TEXT DEFAULT ''")
    if 'payment_status' not in cols:
        conn.execute("ALTER TABLE appointments ADD COLUMN payment_status TEXT DEFAULT 'Pending'")
    if 'transaction_id' not in cols:
        conn.execute("ALTER TABLE appointments ADD COLUMN transaction_id TEXT DEFAULT ''")
    if 'reason' not in cols:
        conn.execute("ALTER TABLE appointments ADD COLUMN reason TEXT DEFAULT ''")
    if 'language' not in cols:
        conn.execute("ALTER TABLE appointments ADD COLUMN language TEXT DEFAULT 'English'")
    if 'doctor_prescription' not in cols:
        conn.execute("ALTER TABLE appointments ADD COLUMN doctor_prescription TEXT DEFAULT ''")
    conn.execute('''CREATE TABLE IF NOT EXISTS medicine_orders (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        buyer_name TEXT NOT NULL,
        phone TEXT,
        state TEXT DEFAULT '',
        address TEXT NOT NULL,
        medicine_name TEXT NOT NULL,
        quantity INTEGER NOT NULL,
        unit_price REAL NOT NULL,
        total_amount REAL NOT NULL,
        payment_method TEXT NOT NULL,
        transaction_id TEXT NOT NULL,
        status TEXT DEFAULT 'Confirmed',
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )''')
    conn.commit()


def record_payment(conn, user_id, service_type, amount, method, status='Paid', payer_name=''):
    import random, time
    txn_id = f"TXN-MEDAI-{int(time.time())}-{random.randint(100, 999)}"
    conn.execute(
        '''INSERT INTO payments (user_id, payer_name, service_type, amount, payment_method, transaction_id, status)
           VALUES (?, ?, ?, ?, ?, ?, ?)''',
        (user_id or 0, payer_name, service_type, amount, method, txn_id, status)
    )
    return txn_id


def _luhn_valid(card_num):
    digits = [int(d) for d in card_num if d.isdigit()]
    if len(digits) < 13 or len(digits) > 19:
        return False
    checksum = 0
    reverse_digits = digits[::-1]
    for i, d in enumerate(reverse_digits):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


@app.route('/pay/<txn_id>', methods=['GET', 'POST'])
def pay_qr(txn_id):
    conn = get_db_connection()
    ensure_payment_tables(conn)
    payment = conn.execute('SELECT * FROM payments WHERE transaction_id = ?', (txn_id,)).fetchone()
    if not payment:
        conn.close()
        flash('Payment record not found.', 'danger')
        return redirect(url_for('index'))

    if payment['status'] == 'Paid':
        conn.close()
        return redirect(url_for('payment_receipt', txn_id=txn_id))

    method = (payment['payment_method'] or 'UPI').strip()

    if request.method == 'POST':
        import re
        from datetime import datetime
        ref_value = ''

        if method == 'Card':
            holder = request.form.get('card_holder', '').strip()
            raw_num = re.sub(r'\D', '', request.form.get('card_number', ''))
            expiry = request.form.get('card_expiry', '').strip()
            cvv = re.sub(r'\D', '', request.form.get('card_cvv', ''))

            if len(holder) < 2:
                conn.close()
                flash('Please enter a valid Cardholder Name.', 'danger')
                return redirect(url_for('pay_qr', txn_id=txn_id))
            if not _luhn_valid(raw_num):
                conn.close()
                flash('Invalid Card Number. Payment not completed.', 'danger')
                return redirect(url_for('pay_qr', txn_id=txn_id))
            exp_match = re.match(r'^(0[1-9]|1[0-2])/(\d{2})$', expiry)
            if not exp_match:
                conn.close()
                flash('Invalid Expiry Date. Use MM/YY format.', 'danger')
                return redirect(url_for('pay_qr', txn_id=txn_id))
            exp_month, exp_year = int(exp_match.group(1)), 2000 + int(exp_match.group(2))
            now = datetime.now()
            if exp_year < now.year or (exp_year == now.year and exp_month < now.month):
                conn.close()
                flash('Card is expired. Payment not completed.', 'danger')
                return redirect(url_for('pay_qr', txn_id=txn_id))
            if len(cvv) not in (3, 4):
                conn.close()
                flash('Invalid CVV (must be 3 or 4 digits). Payment not completed.', 'danger')
                return redirect(url_for('pay_qr', txn_id=txn_id))
            ref_value = f"Card ****{raw_num[-4:]}"

        elif method == 'NetBanking':
            bank_name = request.form.get('bank_name', '').strip()
            cust_id = request.form.get('net_user_id', '').strip()
            bank_otp = re.sub(r'\D', '', request.form.get('bank_otp', ''))

            if not bank_name or len(cust_id) < 4:
                conn.close()
                flash('Please select a bank and enter a valid Customer / User ID.', 'danger')
                return redirect(url_for('pay_qr', txn_id=txn_id))
            if len(bank_otp) != 6:
                conn.close()
                flash('Please enter the 6-digit Bank OTP / Transaction PIN to complete payment.', 'danger')
                return redirect(url_for('pay_qr', txn_id=txn_id))
            ref_value = f"{bank_name} (ID: {cust_id[:3]}***)"

        else:
            utr = re.sub(r'\D', '', request.form.get('utr_number', '').strip())
            if len(utr) != 12:
                conn.close()
                flash('Payment not verified. Please complete the UPI transfer and enter your 12-digit UTR / Reference number.', 'danger')
                return redirect(url_for('pay_qr', txn_id=txn_id))
            ref_value = f"UTR {utr}"

        conn.execute("UPDATE payments SET status = 'Paid', utr_number = ? WHERE transaction_id = ?", (ref_value, txn_id))
        conn.execute("UPDATE medicine_orders SET status = 'Confirmed' WHERE transaction_id = ?", (txn_id,))
        conn.execute("UPDATE appointments SET payment_status = 'Paid' WHERE transaction_id = ?", (txn_id,))
        conn.commit()
        conn.close()
        flash('Payment verified and completed! Here is your official receipt.', 'success')
        return redirect(url_for('payment_receipt', txn_id=txn_id))

    from urllib.parse import quote
    amt_str = f"{float(payment['amount']):.2f}"
    upi_uri = f"upi://pay?pa={quote(MERCHANT_UPI_ID)}&pn={quote(MERCHANT_NAME)}&am={amt_str}&cu=INR&tn={quote(txn_id)}"
    conn.close()
    return render_template('pay_qr.html', payment=payment, upi_uri=upi_uri, merchant_upi=MERCHANT_UPI_ID, merchant_name=MERCHANT_NAME)


@app.route('/receipt/<txn_id>')
def payment_receipt(txn_id):
    conn = get_db_connection()
    ensure_payment_tables(conn)
    payment = conn.execute('SELECT * FROM payments WHERE transaction_id = ?', (txn_id,)).fetchone()
    if not payment:
        conn.close()
        flash('Receipt not found.', 'danger')
        return redirect(url_for('index'))

    if payment['status'] != 'Paid':
        conn.close()
        flash('Payment is not completed yet. Please complete payment to get your receipt.', 'warning')
        return redirect(url_for('pay_qr', txn_id=txn_id))

    order = conn.execute('SELECT * FROM medicine_orders WHERE transaction_id = ?', (txn_id,)).fetchone()
    appointment = conn.execute('SELECT * FROM appointments WHERE transaction_id = ?', (txn_id,)).fetchone()
    conn.close()
    return render_template('receipt.html', payment=payment, order=order, appointment=appointment)


@app.route('/set_state', methods=['POST'])
def set_state():
    chosen = request.form.get('state', 'All India').strip() or 'All India'
    session['selected_state'] = chosen
    return redirect(request.referrer or url_for('index'))


@app.route('/buy_medicine', methods=['GET', 'POST'])
def buy_medicine():
    conn = get_db_connection()
    ensure_payment_tables(conn)

    # Build catalog from pharmacy_stock + medicines
    stock_rows = conn.execute(
        'SELECT medicine_name, ROUND(MIN(price), 0) as price FROM pharmacy_stock GROUP BY medicine_name ORDER BY medicine_name'
    ).fetchall()
    catalog_map = {r['medicine_name']: int(r['price'] or 50) for r in stock_rows}

    med_rows = conn.execute('SELECT DISTINCT name FROM medicines ORDER BY name').fetchall()
    for r in med_rows:
        if r['name'] not in catalog_map:
            catalog_map[r['name']] = 50

    catalog = [{'name': k, 'price': v} for k, v in sorted(catalog_map.items())]

    if request.method == 'POST':
        medicine_name = request.form.get('medicine_name', '').strip()
        try:
            quantity = max(1, min(20, int(request.form.get('quantity', 1))))
        except (ValueError, TypeError):
            quantity = 1
        buyer_name = request.form.get('buyer_name', '').strip() or session.get('username') or 'Guest Buyer'
        phone = request.form.get('phone', '').strip()
        state = request.form.get('state', '').strip() or session.get('selected_state', 'All India')
        address = request.form.get('address', '').strip()
        payment_method = request.form.get('payment_method', 'UPI')

        if not medicine_name or not address:
            conn.close()
            flash('Please select a medicine and enter a delivery address.', 'warning')
            return redirect(url_for('buy_medicine'))

        unit_price = catalog_map.get(medicine_name, 50)
        total_amount = unit_price * quantity
        user_id = session.get('user_id', 0)

        txn_id = record_payment(conn, user_id, f'Online Medicine Order ({medicine_name} x{quantity})', total_amount, payment_method, status='Pending', payer_name=buyer_name)
        conn.execute(
            '''INSERT INTO medicine_orders
               (user_id, buyer_name, phone, state, address, medicine_name, quantity, unit_price, total_amount, payment_method, transaction_id, status)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Awaiting Payment')''',
            (user_id, buyer_name, phone, state, address, medicine_name, quantity, unit_price, total_amount, payment_method, txn_id)
        )
        conn.commit()
        conn.close()
        return redirect(url_for('pay_qr', txn_id=txn_id))

    user_id = session.get('user_id')
    if user_id:
        orders = conn.execute('SELECT * FROM medicine_orders WHERE user_id = ? ORDER BY timestamp DESC', (user_id,)).fetchall()
    else:
        orders = conn.execute('SELECT * FROM medicine_orders ORDER BY timestamp DESC LIMIT 10').fetchall()
    conn.close()

    preselected_med = request.args.get('medicine', '').strip()
    return render_template('buy_medicine.html', catalog=catalog, orders=orders, preselected_med=preselected_med)


@app.route('/buy_medicine/edit/<int:id>', methods=['POST'])
def edit_medicine_order(id):
    conn = get_db_connection()
    ensure_payment_tables(conn)
    order = conn.execute('SELECT * FROM medicine_orders WHERE id = ?', (id,)).fetchone()
    if not order:
        conn.close()
        flash('Order not found.', 'danger')
        return redirect(url_for('buy_medicine'))

    user_id = session.get('user_id', 0)
    is_staff = session.get('role') in ('admin', 'doctor')
    if not is_staff and order['user_id'] not in (0, user_id):
        conn.close()
        abort(403)

    buyer_name = request.form.get('buyer_name', '').strip() or order['buyer_name']
    phone = request.form.get('phone', '').strip()
    state = request.form.get('state', '').strip() or order['state']
    address = request.form.get('address', '').strip() or order['address']

    if order['status'] == 'Awaiting Payment':
        try:
            quantity = max(1, min(20, int(request.form.get('quantity', order['quantity']))))
        except (ValueError, TypeError):
            quantity = order['quantity']
        total_amount = float(order['unit_price']) * quantity
        conn.execute(
            '''UPDATE medicine_orders
               SET buyer_name=?, phone=?, state=?, address=?, quantity=?, total_amount=?
               WHERE id=?''',
            (buyer_name, phone, state, address, quantity, total_amount, id)
        )
        conn.execute(
            'UPDATE payments SET amount=?, payer_name=? WHERE transaction_id=?',
            (total_amount, buyer_name, order['transaction_id'])
        )
    else:
        conn.execute(
            '''UPDATE medicine_orders
               SET buyer_name=?, phone=?, state=?, address=?
               WHERE id=?''',
            (buyer_name, phone, state, address, id)
        )

    conn.commit()
    conn.close()
    flash('Medicine order updated successfully!', 'success')
    return redirect(url_for('buy_medicine'))


@app.route('/buy_medicine/delete/<int:id>', methods=['POST'])
def delete_medicine_order(id):
    conn = get_db_connection()
    ensure_payment_tables(conn)
    order = conn.execute('SELECT * FROM medicine_orders WHERE id = ?', (id,)).fetchone()
    if not order:
        conn.close()
        flash('Order not found.', 'danger')
        return redirect(url_for('buy_medicine'))

    user_id = session.get('user_id', 0)
    is_staff = session.get('role') in ('admin', 'doctor')
    if not is_staff and order['user_id'] not in (0, user_id):
        conn.close()
        abort(403)

    if order['status'] == 'Awaiting Payment' and order['transaction_id']:
        conn.execute("DELETE FROM payments WHERE transaction_id = ? AND status = 'Pending'", (order['transaction_id'],))
    conn.execute('DELETE FROM medicine_orders WHERE id = ?', (id,))
    conn.commit()
    conn.close()
    flash('Medicine order removed.', 'info')
    return redirect(url_for('buy_medicine'))


@app.route('/buy_medicine/clear', methods=['POST'])
def clear_medicine_orders():
    conn = get_db_connection()
    ensure_payment_tables(conn)
    user_id = session.get('user_id')
    is_staff = session.get('role') in ('admin', 'doctor')
    if is_staff or not user_id:
        conn.execute("DELETE FROM payments WHERE service_type LIKE 'Online Medicine Order%'")
        conn.execute('DELETE FROM medicine_orders')
    else:
        conn.execute("DELETE FROM payments WHERE user_id = ? AND service_type LIKE 'Online Medicine Order%'", (user_id,))
        conn.execute('DELETE FROM medicine_orders WHERE user_id = ?', (user_id,))
    conn.commit()
    conn.close()
    flash('All medicine order history cleared.', 'info')
    return redirect(url_for('buy_medicine'))


def evaluate_medicines(conn, meds_rows, prediction, patient_profile, severity='moderate'):
    """Evaluate safety, side effects, effectiveness, and drug interactions for candidate medicines."""
    final_meds = []
    warnings = []

    def safe_transform(encoder, value):
        try:
            return encoder.transform([value])[0]
        except Exception:
            return 0

    # Batch-fetch all side effects once to eliminate N+1 queries
    se_map = {}
    for se_row in conn.execute('SELECT medicine_name, side_effect, risk_level FROM side_effects').fetchall():
        key = (se_row['medicine_name'] or '').strip().lower()
        se_map.setdefault(key, []).append(se_row)

    for row in meds_rows:
        row_dict = dict(row)
        med_name = row_dict['name']

        # Select dosage based on severity with fallback to generic dosage
        if severity == 'mild':
            dosage = row_dict.get('dosage_mild')
        elif severity == 'severe':
            dosage = row_dict.get('dosage_severe')
        else:
            dosage = row_dict.get('dosage_moderate')

        if not dosage:
            dosage = row_dict.get('dosage_moderate') or row_dict.get('dosage') or "Consult Doctor"

        min_age = row_dict.get('min_age') or 0
        contra = row_dict.get('contraindications') or ""
        is_safe = True
        reason = ""

        if patient_profile:
            try:
                patient_age = int(patient_profile['age'])
                if min_age and patient_age < int(min_age):
                    is_safe = False
                    reason = f"Not recommended for age < {min_age}"
                    warnings.append(f"Caution: {med_name} is not recommended for age < {min_age}")
            except (ValueError, TypeError):
                pass

            if patient_profile.get('allergies') and med_name.lower() in patient_profile['allergies'].lower():
                is_safe = False
                reason = f"Allergic to {med_name}"
                warnings.append(f"WARNING: Patient is allergic to {med_name}")

        # Lookup Side Effects from batch map
        side_effects_rows = se_map.get(med_name.strip().lower(), [])

        med_side_effects = []
        high_risk_found = False
        high_risk_count = 0
        moderate_risk_count = 0

        for se_row in side_effects_rows:
            effect = se_row['side_effect']
            risk = se_row['risk_level'] or 'Low'
            risk_warning = ""

            if patient_profile:
                if patient_profile.get('allergies') and effect.lower() in patient_profile['allergies'].lower():
                    risk_warning = " (Risk: High - Matches Allergy)"
                    high_risk_found = True
                elif patient_profile.get('medical_history') and effect.lower() in patient_profile['medical_history'].lower():
                    risk_warning = " (Risk: High - Matches History)"
                    high_risk_found = True
                elif risk.lower() == 'high':
                    risk_warning = " (Risk: High)"

            if risk.lower() == 'high':
                high_risk_count += 1
            elif risk.lower() == 'moderate':
                moderate_risk_count += 1

            med_side_effects.append({'effect': effect, 'risk': risk, 'warning': risk_warning})

        aggregate_risk = "Low"
        if high_risk_found or high_risk_count > 1:
            aggregate_risk = "High"
        elif high_risk_count == 1 or moderate_risk_count > 2:
            aggregate_risk = "Medium"

        # Effectiveness Prediction
        eff_score = 85
        if effectiveness_model is not None and label_encoders is not None:
            try:
                u_age = 30
                if patient_profile:
                    try:
                        u_age = int(patient_profile['age'])
                    except (ValueError, TypeError):
                        pass

                d_enc = safe_transform(label_encoders['disease'], prediction)
                m_enc = safe_transform(label_encoders['medicine'], med_name)
                sev_enc = 0 if severity == 'mild' else (2 if severity == 'severe' else 1)

                eff_input = pd.DataFrame(
                    [[u_age, d_enc, m_enc, sev_enc]],
                    columns=['Age', 'Disease_Encoded', 'Medicine_Encoded', 'Severity']
                )
                eff_score = max(0, min(100, int(effectiveness_model.predict(eff_input)[0])))
            except Exception as e:
                logging.error(f"Effectiveness Prediction Error: {e}")
                eff_score = 85

        if not is_safe and reason and f"{med_name}: {reason}" not in warnings:
            pass  # Already added specific warning above

        gen_name, gen_price, brand_price = get_jan_aushadhi_info(med_name)
        visual_schedule = get_visual_schedule(dosage)

        final_meds.append({
            'name': med_name,
            'dosage': dosage,
            'min_age': min_age,
            'contraindications': contra,
            'is_safe': is_safe,
            'effectiveness': eff_score,
            'side_effects': med_side_effects,
            'high_risk': high_risk_found,
            'aggregate_risk': aggregate_risk,
            'generic_name': gen_name,
            'generic_price': gen_price,
            'branded_price': brand_price,
            'visual_schedule': visual_schedule
        })

    # Check for Medicine Interactions using O(1) dictionary lookup
    if len(final_meds) > 1:
        interaction_map = {}
        for row in conn.execute('SELECT medicine_1, medicine_2, risk_level FROM medicine_interactions').fetchall():
            k1 = row['medicine_1'].strip().lower()
            k2 = row['medicine_2'].strip().lower()
            interaction_map[(k1, k2)] = row['risk_level']
            interaction_map[(k2, k1)] = row['risk_level']

        for i in range(len(final_meds)):
            for j in range(i + 1, len(final_meds)):
                m1_clean = final_meds[i]['name'].strip()
                m2_clean = final_meds[j]['name'].strip()
                risk = interaction_map.get((m1_clean.lower(), m2_clean.lower()))
                if risk:
                    warnings.append(f"⚠️ Interaction Warning: {m1_clean} + {m2_clean} -> {risk}")

    return final_meds, warnings


def get_decrypted_patient_profile(conn, patient_id):
    if not patient_id:
        return None
    row = conn.execute(
        'SELECT age, gender, weight, allergies, medical_history, past_medicines FROM patient_profile WHERE patient_id = ?',
        (patient_id,)
    ).fetchone()
    if not row:
        return None
    profile = dict(row)
    profile['allergies'] = cipher_suite.decrypt(profile['allergies'])
    profile['medical_history'] = cipher_suite.decrypt(profile['medical_history'])
    return profile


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

    user_symptoms = request.form.getlist('symptoms')
    if not user_symptoms:
        flash("Please select at least one symptom.", "warning")
        return redirect(url_for('index'))

    severity = request.form.get('severity', 'moderate')

    # Prepare input vector
    input_vector = np.zeros(len(symptoms_list))
    for symptom in user_symptoms:
        if symptom in symptoms_list:
            index = symptoms_list.index(symptom)
            input_vector[index] = 1

    input_df = pd.DataFrame([input_vector], columns=symptoms_list)
    prediction = model.predict(input_df)[0]

    # Compute AI confidence and top-3 differential diagnoses
    confidence = 90
    top_predictions = []
    if hasattr(model, 'predict_proba'):
        try:
            probs = model.predict_proba(input_df)[0]
            classes = model.classes_
            ranked = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)[:3]
            top_predictions = [{'disease': d, 'prob': round(float(p) * 100, 1)} for d, p in ranked if p > 0]
            if top_predictions:
                confidence = top_predictions[0]['prob']
        except Exception as e:
            logging.warning(f"predict_proba fallback: {e}")

    patient_id = session.get('patient_id')
    logging.info(f"Predict Route: Retrieved patient_id from session: {patient_id}")

    conn = get_db_connection()
    if patient_id:
        try:
            for symptom in user_symptoms:
                conn.execute("INSERT INTO patient_symptoms (patient_id, symptom_name) VALUES (?, ?)", (patient_id, symptom))
            conn.commit()
        except Exception as e:
            logging.error(f"Predict Route: Error saving symptoms: {e}")

    disease_info = conn.execute('SELECT * FROM diseases WHERE name = ?', (prediction,)).fetchone()

    if disease_info:
        disease_id = disease_info['id']
        description = disease_info['description']
        meds_rows = conn.execute(
            'SELECT name, dosage, dosage_mild, dosage_moderate, dosage_severe, min_age, contraindications FROM medicines WHERE disease_id = ?',
            (disease_id,)
        ).fetchall()

        patient_profile = get_decrypted_patient_profile(conn, patient_id)
        final_meds, warnings = evaluate_medicines(conn, meds_rows, prediction, patient_profile, severity=severity)

        prec_row = conn.execute('SELECT * FROM precautions WHERE disease_id = ?', (disease_id,)).fetchone()
        precaution_list = []
        if prec_row:
            precaution_list = [prec_row['precaution_1'], prec_row['precaution_2'], prec_row['precaution_3'], prec_row['precaution_4']]

        # Save consultation for doctor review & My Consultations history
        try:
            import json
            meds_json = json.dumps([{'name': m['name'], 'dosage': m['dosage']} for m in final_meds])
            symptoms_str = ", ".join(s.replace('_', ' ') for s in user_symptoms)
            conn.execute(
                "INSERT INTO consultations (patient_id, symptoms, predicted_disease, ai_medicines) VALUES (?, ?, ?, ?)",
                (patient_id or 0, symptoms_str, prediction, meds_json)
            )
            conn.commit()
        except Exception as e:
            logging.error(f"Predict Route: Error saving consultation: {e}")

        conn.close()
        return render_template(
            'result.html',
            disease=prediction,
            description=description,
            meds=final_meds,
            warnings=warnings,
            precautions=precaution_list,
            confidence=confidence,
            top_predictions=top_predictions
        )
    else:
        conn.close()
        return render_template(
            'result.html',
            disease=prediction,
            description="No detailed information available.",
            meds=[],
            warnings=[],
            precautions=[],
            confidence=confidence,
            top_predictions=top_predictions
        )


SYMPTOM_SYNONYMS = {
    'fever': 'high_fever',
    'temperature': 'high_fever',
    'cold': 'continuous_sneezing',
    'sneeze': 'continuous_sneezing',
    'sneezing': 'continuous_sneezing',
    'rash': 'skin_rash',
    'rashes': 'skin_rash',
    'itch': 'itching',
    'itchy': 'itching',
    'vomit': 'vomiting',
    'throw up': 'vomiting',
    'tired': 'fatigue',
    'weak': 'muscle_weakness',
    'weakness': 'muscle_weakness',
    'stomach ache': 'stomach_pain',
    'belly pain': 'abdominal_pain',
    'loose motion': 'diarrhoea',
    'diarrhea': 'diarrhoea',
    'dizzy': 'dizziness',
    'pimples': 'pus_filled_pimples',
    'acne': 'pus_filled_pimples',
    'yellow skin': 'yellowish_skin',
    'jaundice': 'yellowish_skin',
    'breathing': 'breathlessness',
    'shortness of breath': 'breathlessness',
    'gas': 'passage_of_gases',
    'urine burn': 'burning_micturition',
    'burning urine': 'burning_micturition',
    'blurred vision': 'blurred_and_distorted_vision',
    'blurry': 'blurred_and_distorted_vision',
    'throat': 'patches_in_throat',
    'sore throat': 'patches_in_throat',
}


def extract_symptoms_from_text(text):
    text_low = text.lower()
    found = []
    for s in symptoms_list:
        readable = s.replace('_', ' ').strip()
        if readable and readable in text_low and s not in found:
            found.append(s)
    for syn, target in SYMPTOM_SYNONYMS.items():
        if syn in text_low and target in symptoms_list and target not in found:
            found.append(target)
    return found


@app.route('/api/chat', methods=['POST'])
def chat():
    if model is None or symptoms_list is None:
        load_resources()

    try:
        data = request.json or {}
        user_message = (data.get('message') or '').strip()
        reset_req = data.get('reset', False)

        if reset_req:
            session['chat_state'] = 'ASK_SYMPTOMS'
            session['patient_data'] = {}
            return {'response': "Chat reset! Describe your symptoms (e.g., <i>fever, headache, cough</i>) or ask for hospitals, free aid, or medicine."}

        if not user_message:
            return {'response': "Please type or speak your symptoms or question."}

        # Translate to English (with safe fallback if offline or rate-limited)
        try:
            translated_text = GoogleTranslator(source='auto', target='en').translate(user_message) or user_message
        except Exception as translate_err:
            logging.warning(f"Translation fallback used: {translate_err}")
            translated_text = user_message

        msg_low = translated_text.lower().strip()

        # 1. Emergency Red-Flag Detection
        emergency_terms = ['chest pain', 'heart attack', 'unconscious', 'severe bleeding', 'cant breathe', "can't breathe", 'stroke', 'emergency']
        if any(term in msg_low for term in emergency_terms):
            return {
                'response': (
                    "<div class='alert alert-danger p-2 mb-2'><b>🚨 EMERGENCY ALERT:</b> Your symptoms may need immediate care!</div>"
                    "• Call <b>108 / 112</b> Ambulance immediately.<br>"
                    "• <a href='/pharmacies' class='btn btn-sm btn-danger mt-2'>🏥 Find Nearest Hospital Now</a>"
                )
            }

        # 2. Greetings & Thanks
        if msg_low in ('hi', 'hello', 'hey', 'namaste', 'hii'):
            session['chat_state'] = 'ASK_SYMPTOMS'
            return {
                'response': (
                    "Hello! I am <b>MedBot AI</b> 🩺. Tell me your symptoms (e.g., <i>fever, cough, skin rash</i>) for instant advice, "
                    "or say <b>register</b> to save your patient details first."
                )
            }
        if 'thank' in msg_low:
            return {'response': "You're welcome! Stay healthy. Ask me anytime if you need help."}

        # 3. Direct Navigation / Service Intents
        if any(k in msg_low for k in ['free aid', 'poor', 'bpl', 'ration card', 'aarogyasri', 'ayushman', 'charity']):
            return {
                'response': (
                    "🤝 <b>Free Hospital Aid (₹0)</b> is available for BPL / White Ration Card / Ayushman Bharat &amp; village patients across all states.<br>"
                    "<a href='/free_aid' class='btn btn-sm btn-success mt-2'>Apply for Free Hospital Aid →</a>"
                )
            }
        if any(k in msg_low for k in ['nearby hospital', 'hospital', 'pharmacy', 'medical store', 'location', 'medchal']):
            return {
                'response': (
                    "📍 You can view <b>Live Nearby Hospitals &amp; Pharmacies</b> with Google Maps directions on our live map.<br>"
                    "<a href='/pharmacies' class='btn btn-sm btn-primary mt-2'>Open Live Hospital &amp; Pharmacy Map →</a>"
                )
            }
        if any(k in msg_low for k in ['buy medicine', 'order medicine', 'buy online', 'jan aushadhi']):
            return {
                'response': (
                    "🛒 Order medicines online with UPI QR, Card, or NetBanking, or check low-cost Jan Aushadhi generics.<br>"
                    "<a href='/buy_medicine' class='btn btn-sm btn-primary mt-2'>🛒 Buy Medicines Online →</a>"
                )
            }
        if any(k in msg_low for k in ['doctor', 'appointment', 'video call', 'telemedicine', 'consult']):
            return {
                'response': (
                    "📹 Book a live <b>Doctor Video Consultation</b> (with UPI QR / Card / NetBanking payment) here:<br>"
                    "<a href='/appointments' class='btn btn-sm btn-primary mt-2'>Book Doctor Video Call →</a>"
                )
            }

        # 4. Optional Registration Flow (only if user explicitly starts it)
        if 'chat_state' not in session:
            session['chat_state'] = 'ASK_SYMPTOMS'
            session['patient_data'] = {}

        state = session['chat_state']

        if msg_low in ('register', 'yes register', 'start registration'):
            session['chat_state'] = 'ASK_NAME'
            session['patient_data'] = {}
            return {'response': "Sure! Let's register you. What is your <b>full name</b>?"}

        if state == 'ASK_NAME':
            session['patient_data']['name'] = translated_text
            session['chat_state'] = 'ASK_AGE'
            return {'response': f"Thanks {translated_text}. How old are you?"}
        elif state == 'ASK_AGE':
            session['patient_data']['age'] = translated_text
            session['chat_state'] = 'ASK_GENDER'
            return {'response': "Got it. What is your gender?"}
        elif state == 'ASK_GENDER':
            session['patient_data']['gender'] = translated_text
            session['chat_state'] = 'ASK_ADDRESS'
            return {'response': "Which village / city do you live in?"}
        elif state == 'ASK_ADDRESS':
            session['patient_data']['address'] = translated_text
            session['chat_state'] = 'ASK_PHONE'
            return {'response': "What is your phone number?"}
        elif state == 'ASK_PHONE':
            session['patient_data']['phone'] = translated_text
            session['chat_state'] = 'ASK_SYMPTOMS'
            return {'response': "Registration saved! Now describe your <b>symptoms</b> (e.g., <i>high fever, headache, cough</i>)."}

        # 5. Smart Symptom Extraction & Diagnosis
        found_symptoms = extract_symptoms_from_text(translated_text)
        if not found_symptoms:
            return {
                'response': (
                    f"I understood: '<i>{translated_text}</i>', but couldn't match a specific symptom.<br>"
                    "Try typing symptoms like <b>fever, headache, cough, skin rash, itching, stomach pain, vomiting</b> — "
                    "or use the quick buttons below."
                ),
                'found_symptoms': []
            }

        input_vector = np.zeros(len(symptoms_list))
        for symptom in found_symptoms:
            input_vector[symptoms_list.index(symptom)] = 1

        input_df = pd.DataFrame([input_vector], columns=symptoms_list)
        prediction = model.predict(input_df)[0]

        conn = get_db_connection()
        disease_info = conn.execute('SELECT * FROM diseases WHERE name = ?', (prediction,)).fetchone()

        detected_str = ", ".join(s.replace('_', ' ') for s in found_symptoms)
        response_text = f"<b>Detected Symptoms:</b> {detected_str}<br><b>Possible Condition:</b> <span class='text-danger fw-bold'>{prediction}</span>"
        patient_id = session.get('patient_id')
        final_meds = []
        warnings = []

        if disease_info:
            meds_rows = conn.execute(
                'SELECT name, dosage, dosage_mild, dosage_moderate, dosage_severe, min_age, contraindications FROM medicines WHERE disease_id = ?',
                (disease_info['id'],)
            ).fetchall()

            patient_profile = get_decrypted_patient_profile(conn, patient_id)
            final_meds, warnings = evaluate_medicines(conn, meds_rows, prediction, patient_profile, severity='moderate')

            if final_meds:
                response_text += "<br><br><b>💊 Recommended Medicines:</b><ul class='ps-3 mb-2'>"
                for m in final_meds:
                    response_text += (
                        f"<li><b>{m['name']}</b> — {m['dosage']}<br>"
                        f"<small class='text-success'>Jan Aushadhi: ~₹{m['generic_price']} • {m['visual_schedule']}</small><br>"
                        f"<a href='/buy_medicine?medicine={m['name']}' class='badge bg-primary text-decoration-none'>🛒 Buy Online</a> "
                        f"<a href='/pharmacies?medicine={m['name']}' class='badge bg-secondary text-decoration-none'>📍 Stock</a>"
                        f"</li>"
                    )
                response_text += "</ul>"

            if warnings:
                response_text += "<b>⚠️ Warnings:</b><ul class='ps-3 mb-2'>"
                for w in warnings:
                    response_text += f"<li class='text-danger'>{w}</li>"
                response_text += "</ul>"

            prec_row = conn.execute('SELECT * FROM precautions WHERE disease_id = ?', (disease_info['id'],)).fetchone()
            if prec_row:
                precs = [p for p in [prec_row['precaution_1'], prec_row['precaution_2'], prec_row['precaution_3'], prec_row['precaution_4']] if p]
                if precs:
                    response_text += f"<b>🛡️ Precautions:</b> {', '.join(precs)}<br>"

        # Save Patient Data if registered in chat
        p_data = session.get('patient_data', {})
        if not patient_id:
            patient_id = 0
        if p_data:
            try:
                cur = conn.cursor()
                cur.execute(
                    "INSERT INTO patients (name, age, gender, address, phone, disease) VALUES (?, ?, ?, ?, ?, ?)",
                    (p_data.get('name'), p_data.get('age'), p_data.get('gender'), p_data.get('address'), p_data.get('phone'), prediction)
                )
                patient_id = cur.lastrowid
            except Exception as e:
                logging.error(f"DB Error saving patient: {e}")

        try:
            import json
            meds_json = json.dumps([{'name': m['name'], 'dosage': m['dosage']} for m in final_meds])
            conn.execute(
                "INSERT INTO consultations (patient_id, symptoms, predicted_disease, ai_medicines) VALUES (?, ?, ?, ?)",
                (patient_id, detected_str, prediction, meds_json)
            )
            conn.commit()
        except Exception as e:
            logging.error(f"DB Consultation Error: {e}")

        conn.close()
        session['chat_state'] = 'ASK_SYMPTOMS'
        session['patient_data'] = {}
        response_text += (
            "<div class='mt-2 d-flex flex-wrap gap-1'>"
            "<a href='/appointments' class='btn btn-sm btn-outline-primary py-0'>📹 Book Doctor</a>"
            f"<a href='/free_aid?disease={prediction}' class='btn btn-sm btn-outline-success py-0'>🤝 Free BPL Aid</a>"
            "</div>"
        )

        return {'response': response_text, 'disease': prediction}

    except Exception as e:
        logging.error(f"Chat Error: {e}")
        return {'response': "Sorry, I encountered an error. Please try again."}

def _handle_user_registration(role, redirect_endpoint):
    username = request.form.get('username', '').strip()
    password = request.form.get('password', '')
    confirm = request.form.get('confirm_password', '')

    if not username or not password:
        flash('Username and password are required.', 'danger')
        return redirect(url_for(redirect_endpoint))

    if password != confirm:
        flash('Passwords do not match.', 'danger')
        return redirect(url_for(redirect_endpoint))

    conn = get_db_connection()
    try:
        hashed_pw = generate_password_hash(password)
        conn.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)", (username, hashed_pw, role))
        conn.commit()
        flash(f'{role.capitalize()} registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    except sqlite3.IntegrityError:
        flash('Username already exists.', 'danger')
    except Exception as e:
        flash(f'Error: {e}', 'danger')
    finally:
        conn.close()
    return redirect(url_for(redirect_endpoint))


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        return _handle_user_registration('patient', 'register')
    return render_template('register.html')


@app.route('/admin/register', methods=['GET', 'POST'])
def admin_register():
    if request.method == 'POST':
        selected_role = request.form.get('role', 'admin')
        if selected_role not in ('admin', 'doctor'):
            selected_role = 'admin'
        return _handle_user_registration(selected_role, 'admin_register')
    return render_template('admin_register.html')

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
            session['admin_logged_in'] = user['role'] in ['admin', 'doctor']
            session.pop('patient_id', None)
            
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
    ensure_payment_tables(conn)
    user_role = session.get('role')
    patient_id = session.get('patient_id')
    
    if user_role == 'doctor' or user_role == 'admin':
        # Doctors see all appointments
        apps = conn.execute('''
            SELECT a.*, COALESCE(u.username, 'Patient #' || a.patient_id) as patient_name
            FROM appointments a
            LEFT JOIN patient_profile pp ON a.patient_id = pp.patient_id
            LEFT JOIN users u ON pp.user_id = u.id
            ORDER BY appointment_time ASC
        ''').fetchall()
    else:
        # Patients see their own
        if not patient_id:
            conn.close()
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
    doctor = request.form.get('doctor') or "Dr. Amit Sharma (General Physician)"
    consultation_fee = float(request.form.get('consultation_fee', 199))
    payment_method = request.form.get('payment_method', 'UPI')
    reason = request.form.get('reason', '').strip()
    language = request.form.get('language', 'English').strip()

    # Generate Jitsi Link
    import time
    timestamp = int(time.time())
    meeting_link = f"https://meet.jit.si/MedAI_Consultation_{patient_id}_{timestamp}"

    conn = get_db_connection()
    try:
        ensure_payment_tables(conn)
        payer_name = session.get('username', f'Patient #{patient_id}')
        txn_id = record_payment(conn, session.get('user_id', 0), f'Doctor Consultation ({doctor})', consultation_fee, payment_method, status='Pending', payer_name=payer_name)
        conn.execute(
            """INSERT INTO appointments (patient_id, doctor_name, appointment_time, meeting_link, payment_amount, payment_method, payment_status, transaction_id, reason, language)
               VALUES (?, ?, ?, ?, ?, ?, 'Pending', ?, ?, ?)""",
            (patient_id, doctor, date_time, meeting_link, consultation_fee, payment_method, txn_id, reason, language)
        )
        conn.commit()
        return redirect(url_for('pay_qr', txn_id=txn_id))
    except Exception as e:
        flash(f'Error booking appointment: {e}', 'danger')
    finally:
        conn.close()
        
    return redirect(url_for('appointments'))


@app.route('/appointments/video/<int:id>', methods=['GET', 'POST'])
@login_required
def video_room(id):
    conn = get_db_connection()
    ensure_payment_tables(conn)
    appt = conn.execute('SELECT * FROM appointments WHERE id = ?', (id,)).fetchone()
    if not appt:
        conn.close()
        flash('Appointment not found.', 'danger')
        return redirect(url_for('appointments'))

    role = session.get('role', 'patient')
    patient_id = session.get('patient_id')
    if role not in ('admin', 'doctor') and appt['patient_id'] != patient_id:
        conn.close()
        abort(403)

    if appt['payment_status'] != 'Paid':
        conn.close()
        flash('Please complete consultation payment before joining the video room.', 'warning')
        if appt['transaction_id']:
            return redirect(url_for('pay_qr', txn_id=appt['transaction_id']))
        return redirect(url_for('appointments'))

    if request.method == 'POST' and role in ('admin', 'doctor'):
        rx = request.form.get('doctor_prescription', '').strip()
        new_status = request.form.get('status', appt['status'])
        conn.execute('UPDATE appointments SET doctor_prescription = ?, status = ? WHERE id = ?', (rx, new_status, id))
        conn.commit()
        flash('Live consultation notes & e-prescription saved!', 'success')
        appt = conn.execute('SELECT * FROM appointments WHERE id = ?', (id,)).fetchone()

    latest_vitals = conn.execute(
        'SELECT * FROM patient_vitals WHERE patient_id = ? ORDER BY timestamp DESC LIMIT 1',
        (appt['patient_id'],)
    ).fetchone()
    conn.close()

    room_name = appt['meeting_link'].rstrip('/').split('/')[-1]
    return render_template('video_room.html', appt=appt, room_name=room_name, vitals=latest_vitals, role=role)


@app.route('/appointments/cancel/<int:id>', methods=['POST'])
@login_required
def cancel_appointment(id):
    conn = get_db_connection()
    appt = conn.execute('SELECT * FROM appointments WHERE id = ?', (id,)).fetchone()
    if appt:
        role = session.get('role', 'patient')
        if role in ('admin', 'doctor') or appt['patient_id'] == session.get('patient_id'):
            conn.execute("UPDATE appointments SET status = 'Cancelled' WHERE id = ?", (id,))
            conn.commit()
            flash('Appointment cancelled.', 'info')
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
    conn = get_db_connection()
    ensure_aid_table(conn)
    diseases = conn.execute('SELECT * FROM diseases').fetchall()
    patients = conn.execute('SELECT * FROM patients ORDER BY timestamp DESC LIMIT 20').fetchall()
    consultations = conn.execute('SELECT * FROM consultations ORDER BY timestamp DESC LIMIT 20').fetchall()
    aid_requests = conn.execute('SELECT * FROM hospital_aid_requests ORDER BY timestamp DESC LIMIT 30').fetchall()
    conn.close()
    return render_template('admin.html', diseases=diseases, patients=patients, consultations=consultations, aid_requests=aid_requests)


@app.route('/free_aid', methods=['GET', 'POST'])
def free_aid():
    conn = get_db_connection()
    ensure_aid_table(conn)

    if request.method == 'POST':
        patient_name = request.form.get('patient_name', '').strip() or session.get('username') or 'Village Patient'
        state = request.form.get('state', '').strip() or 'All India'
        village = request.form.get('village', '').strip() or 'Rural Area'
        phone = request.form.get('phone', '').strip()
        card_type = request.form.get('card_type', 'BPL / Ration Card')
        disease = request.form.get('disease', '').strip() or 'General Consultation'
        hospital_name = request.form.get('hospital_name', '').strip() or 'Nearest Govt / Partner Hospital'
        user_id = session.get('user_id', 0)

        conn.execute(
            '''INSERT INTO hospital_aid_requests
               (user_id, patient_name, state, village, phone, card_type, disease, hospital_name, status)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Pending')''',
            (user_id, patient_name, state, village, phone, card_type, disease, hospital_name)
        )
        conn.commit()
        conn.close()
        flash('Free Hospital Aid request submitted! A partner hospital will issue your Free Aid Token shortly.', 'success')
        return redirect(url_for('free_aid'))

    user_id = session.get('user_id')
    if user_id:
        requests_list = conn.execute(
            'SELECT * FROM hospital_aid_requests WHERE user_id = ? ORDER BY timestamp DESC',
            (user_id,)
        ).fetchall()
    else:
        requests_list = conn.execute(
            'SELECT * FROM hospital_aid_requests ORDER BY timestamp DESC LIMIT 10'
        ).fetchall()
    conn.close()
    prefill_disease = request.args.get('disease', '')
    return render_template('free_aid.html', aid_requests=requests_list, prefill_disease=prefill_disease)


@app.route('/free_aid/edit/<int:id>', methods=['POST'])
def edit_free_aid(id):
    conn = get_db_connection()
    ensure_aid_table(conn)
    row = conn.execute('SELECT * FROM hospital_aid_requests WHERE id = ?', (id,)).fetchone()
    if not row:
        conn.close()
        flash('Aid request not found.', 'danger')
        return redirect(url_for('free_aid'))

    user_id = session.get('user_id', 0)
    is_staff = session.get('role') in ['admin', 'doctor']
    if not is_staff and row['user_id'] not in (0, user_id):
        conn.close()
        abort(403)

    patient_name = request.form.get('patient_name', '').strip() or row['patient_name']
    state = request.form.get('state', '').strip() or row['state']
    village = request.form.get('village', '').strip() or row['village']
    phone = request.form.get('phone', '').strip()
    card_type = request.form.get('card_type', '').strip() or row['card_type']
    disease = request.form.get('disease', '').strip() or row['disease']
    hospital_name = request.form.get('hospital_name', '').strip() or row['hospital_name']

    conn.execute(
        '''UPDATE hospital_aid_requests
           SET patient_name=?, state=?, village=?, phone=?, card_type=?, disease=?, hospital_name=?
           WHERE id=?''',
        (patient_name, state, village, phone, card_type, disease, hospital_name, id)
    )
    conn.commit()
    conn.close()
    flash('Aid request updated successfully!', 'success')
    return redirect(url_for('free_aid'))


@app.route('/free_aid/delete/<int:id>', methods=['POST'])
def delete_free_aid(id):
    conn = get_db_connection()
    ensure_aid_table(conn)
    row = conn.execute('SELECT * FROM hospital_aid_requests WHERE id = ?', (id,)).fetchone()
    if not row:
        conn.close()
        flash('Aid request not found.', 'danger')
        return redirect(url_for('free_aid'))

    user_id = session.get('user_id', 0)
    is_staff = session.get('role') in ['admin', 'doctor']
    if not is_staff and row['user_id'] not in (0, user_id):
        conn.close()
        abort(403)

    conn.execute('DELETE FROM hospital_aid_requests WHERE id = ?', (id,))
    conn.commit()
    conn.close()
    flash('Aid request deleted.', 'info')
    return redirect(url_for('free_aid'))


@app.route('/admin/aid/<int:id>/<action>', methods=['POST'])
@login_required
@role_required(['admin', 'doctor'])
def handle_aid_request(id, action):
    conn = get_db_connection()
    ensure_aid_table(conn)
    if action == 'approve':
        import random
        token = f"AID-2026-{1000 + id}-{random.randint(10, 99)}"
        conn.execute("UPDATE hospital_aid_requests SET status = 'Approved', aid_token = ? WHERE id = ?", (token, id))
        flash(f'Approved Free Aid Request #{id}. Token issued: {token}', 'success')
    elif action == 'decline':
        conn.execute("UPDATE hospital_aid_requests SET status = 'Declined' WHERE id = ?", (id,))
        flash(f'Declined Free Aid Request #{id}.', 'info')
    conn.commit()
    conn.close()
    return redirect(url_for('admin'))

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
    
    existing_profile = None
    patient_id = session.get('patient_id')
    if patient_id:
        conn = get_db_connection()
        existing_profile = get_decrypted_patient_profile(conn, patient_id)
        conn.close()

    return render_template('profile.html', profile=existing_profile)

@app.route('/add_disease', methods=['POST'])
@login_required
@role_required(['admin', 'doctor'])
def add_disease():
        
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
    reminders = conn.execute("SELECT * FROM reminders WHERE patient_id = ? ORDER BY reminder_time ASC", (patient_id,)).fetchall()
    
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
    is_debug = os.environ.get('FLASK_DEBUG', 'false').lower() == 'true'
    app.run(host='0.0.0.0', port=5001, debug=is_debug)
else:
    # Ensure models, indexes, and DB tables are ready under Gunicorn (e.g. Render)
    load_resources()
    try:
        _conn = get_db_connection()
        ensure_indexes(_conn)
        ensure_payment_tables(_conn)
        ensure_aid_table(_conn)
        _conn.close()
    except Exception as _e:
        logging.error(f"Startup DB init error: {_e}")

