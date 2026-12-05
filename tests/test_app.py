import os
import re
import shutil
import sqlite3
import tempfile
from datetime import datetime

import pytest

# Use an isolated copy of database.db for tests so production data is untouched
_tmp_dir = tempfile.mkdtemp()
_test_db = os.path.join(_tmp_dir, "test_database.db")
shutil.copyfile("database.db", _test_db)
os.environ["MEDAI_DB_PATH"] = _test_db

import app as flask_app  # noqa: E402


@pytest.fixture
def client():
    flask_app.app.config["TESTING"] = True
    flask_app.load_resources()
    with flask_app.app.test_client() as c:
        yield c


def test_security_headers_present(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "SAMEORIGIN"
    assert resp.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"


def test_public_pages_load(client):
    for path in ["/", "/login", "/register", "/admin/register", "/pharmacies", "/free_aid", "/buy_medicine"]:
        resp = client.get(path)
        assert resp.status_code == 200, f"{path} returned {resp.status_code}"


def test_predict_disease_and_rural_features(client):
    # Empty symptoms handled cleanly
    r_empty = client.post("/predict", data={"severity": "moderate"}, follow_redirects=True)
    assert r_empty.status_code == 200
    assert b"Please select at least one symptom" in r_empty.data

    # Valid symptoms return disease, Jan Aushadhi generic, visual guide, and voice readout
    r_ok = client.post("/predict", data={"symptoms": ["itching", "skin_rash"], "severity": "moderate"})
    assert r_ok.status_code == 200
    html = r_ok.get_data(as_text=True)
    assert "Possible Disease:" in html
    assert "Jan Aushadhi Generic:" in html
    assert "Visual Guide:" in html
    assert "Read Aloud (Voice Guide)" in html


def test_medbot_ai_synonyms_and_emergency(client):
    r_syn = client.post("/api/chat", json={"message": "I have fever and rash"})
    assert r_syn.status_code == 200
    data = r_syn.get_json()
    assert "Possible Condition:" in data["response"]

    r_emg = client.post("/api/chat", json={"message": "I have severe chest pain"})
    assert r_emg.status_code == 200
    assert "EMERGENCY ALERT" in r_emg.get_json()["response"]


def test_rbac_blocks_patient_from_admin(client):
    client.post("/login", data={"username": "patient", "password": "patient123"})
    assert client.get("/admin").status_code == 403
    assert client.post("/add_disease", data={"name": "Test", "description": "Test", "medicines": "A", "precautions": "B"}).status_code == 403


def test_production_payment_validation_and_receipt(client):
    # Book medicine order with Card -> must stay Awaiting Payment until validated
    r_order = client.post(
        "/buy_medicine",
        data={
            "medicine_name": "Paracetamol",
            "quantity": "2",
            "buyer_name": "Pytest Buyer",
            "phone": "9876543210",
            "state": "Telangana",
            "address": "Medchal, 501401",
            "payment_method": "Card",
        },
        follow_redirects=True,
    )
    html = r_order.get_data(as_text=True)
    assert "Debit / Credit Card Payment" in html
    txn_id = re.search(r"TXN-MEDAI-\d+-\d+", html).group(0)

    # Receipt blocked while unpaid
    r_unpaid = client.get(f"/receipt/{txn_id}", follow_redirects=True)
    assert "Payment is not completed yet" in r_unpaid.get_data(as_text=True)

    # Invalid Luhn card rejected
    r_bad = client.post(
        f"/pay/{txn_id}",
        data={"card_holder": "Pytest Buyer", "card_number": "1111222233334445", "card_expiry": "12/28", "card_cvv": "123"},
        follow_redirects=True,
    )
    assert "Invalid Card Number" in r_bad.get_data(as_text=True)

    # Valid Luhn card succeeds -> Official Payment Receipt
    r_good = client.post(
        f"/pay/{txn_id}",
        data={"card_holder": "Pytest Buyer", "card_number": "4111111111111111", "card_expiry": "12/28", "card_cvv": "123"},
        follow_redirects=True,
    )
    assert "Official Payment Receipt" in r_good.get_data(as_text=True)
    assert "Card ****1111" in r_good.get_data(as_text=True)


def test_free_aid_all_states_crud(client):
    r_add = client.post(
        "/free_aid",
        data={
            "patient_name": "Village Test",
            "state": "Bihar",
            "village": "Danapur",
            "phone": "9876500000",
            "card_type": "Ayushman Bharat (PM-JAY)",
            "disease": "Fever",
            "hospital_name": "District Hospital",
        },
        follow_redirects=True,
    )
    assert "Village Test" in r_add.get_data(as_text=True)

    conn = sqlite3.connect(_test_db)
    aid_id = conn.execute("SELECT id FROM hospital_aid_requests WHERE patient_name = 'Village Test'").fetchone()[0]
    conn.close()

    r_edit = client.post(
        f"/free_aid/edit/{aid_id}",
        data={
            "patient_name": "Village Updated",
            "state": "Telangana",
            "village": "Medchal",
            "phone": "9876500001",
            "card_type": "BPL / White Ration Card",
            "disease": "Malaria",
            "hospital_name": "MIMS Medchal",
        },
        follow_redirects=True,
    )
    assert "Village Updated" in r_edit.get_data(as_text=True)

    r_del = client.post(f"/free_aid/delete/{aid_id}", follow_redirects=True)
    assert "Village Updated" not in r_del.get_data(as_text=True)


def test_reminders_trigger(client):
    client.post("/login", data={"username": "patient", "password": "patient123"})
    now_hhmm = datetime.now().strftime("%H:%M")
    client.post("/reminders/add", data={"medicine_name": "Paracetamol", "reminder_time": now_hhmm, "method": "Notification"})
    resp = client.get("/api/check_reminders").get_json()
    assert resp["status"] == "success"
    assert any("Paracetamol" in n["message"] for n in resp["notifications"])
