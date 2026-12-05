import app as flask_app
from utils import cipher_suite

flask_app.load_resources()


def test_luhn_validation():
    assert flask_app._luhn_valid("4111111111111111") is True
    assert flask_app._luhn_valid("1111222233334445") is False
    assert flask_app._luhn_valid("123") is False


def test_jan_aushadhi_generic_matcher():
    name, gen_price, brand_price = flask_app.get_jan_aushadhi_info("Paracetamol")
    assert "Jan Aushadhi" in name
    assert gen_price < brand_price


def test_visual_schedule_icons():
    assert "☀️" in flask_app.get_visual_schedule("500mg every 6 hours")
    assert "🌙" in flask_app.get_visual_schedule("1 tablet at bedtime")
    assert "☀️" in flask_app.get_visual_schedule("Once daily")


def test_symptom_synonym_extraction():
    found = flask_app.extract_symptoms_from_text("I have high fever, rash and headache")
    assert "high_fever" in found
    assert "skin_rash" in found
    assert "headache" in found


def test_encryption_roundtrip():
    secret = "Penicillin, Peanuts"
    token = cipher_suite.encrypt(secret)
    assert token != secret
    assert cipher_suite.decrypt(token) == secret
    assert cipher_suite.decrypt("") == ""


def test_evaluate_medicines_safety_and_interactions():
    conn = flask_app.get_db_connection()
    meds_rows = [
        {"name": "Aspirin", "dosage": "100mg", "dosage_mild": "75mg", "dosage_moderate": "100mg", "dosage_severe": "150mg", "min_age": 16, "contraindications": "Ulcers"},
        {"name": "Ibuprofen", "dosage": "200mg", "dosage_mild": "200mg", "dosage_moderate": "400mg", "dosage_severe": "600mg", "min_age": 12, "contraindications": ""},
    ]
    child_profile = {"age": 10, "allergies": "Aspirin", "medical_history": ""}
    final_meds, warnings = flask_app.evaluate_medicines(conn, meds_rows, "Headache", child_profile, severity="mild")
    conn.close()

    assert len(final_meds) == 2
    assert final_meds[0]["is_safe"] is False
    assert final_meds[0]["dosage"] == "75mg"
    assert any("Interaction Warning" in w for w in warnings)
    assert any("allergic" in w.lower() for w in warnings)
