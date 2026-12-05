import os
import re
import sqlite3

import pytest

import app as flask_app
_test_db = os.environ["MEDAI_DB_PATH"]


@pytest.fixture
def client():
    flask_app.app.config["TESTING"] = True
    flask_app.load_resources()
    with flask_app.app.test_client() as c:
        yield c


def test_upi_qr_and_netbanking_validation(client):
    # UPI order
    r_upi = client.post(
        "/buy_medicine",
        data={
            "medicine_name": "Paracetamol",
            "quantity": "1",
            "buyer_name": "UPI Tester",
            "phone": "9876543210",
            "state": "Maharashtra",
            "address": "Pune, 411001",
            "payment_method": "UPI",
        },
        follow_redirects=True,
    )
    html = r_upi.get_data(as_text=True)
    assert "upi://pay?" in html
    txn_upi = re.search(r"TXN-MEDAI-\d+-\d+", html).group(0)

    # Short UTR rejected
    r_bad_utr = client.post(f"/pay/{txn_upi}", data={"utr_number": "12345"}, follow_redirects=True)
    assert "12-digit UTR" in r_bad_utr.get_data(as_text=True)

    # Valid 12-digit UTR accepted -> Receipt
    r_ok_utr = client.post(f"/pay/{txn_upi}", data={"utr_number": "434012345678"}, follow_redirects=True)
    assert "Official Payment Receipt" in r_ok_utr.get_data(as_text=True)

    # NetBanking order
    r_net = client.post(
        "/buy_medicine",
        data={
            "medicine_name": "Paracetamol",
            "quantity": "2",
            "buyer_name": "Net Tester",
            "phone": "9876543210",
            "state": "Karnataka",
            "address": "Bengaluru",
            "payment_method": "NetBanking",
        },
        follow_redirects=True,
    )
    txn_net = re.search(r"TXN-MEDAI-\d+-\d+", r_net.get_data(as_text=True)).group(0)
    r_bad_otp = client.post(f"/pay/{txn_net}", data={"bank_name": "HDFC Bank", "net_user_id": "cust01", "bank_otp": "12"}, follow_redirects=True)
    assert "6-digit Bank OTP" in r_bad_otp.get_data(as_text=True)

    r_ok_net = client.post(f"/pay/{txn_net}", data={"bank_name": "HDFC Bank", "net_user_id": "cust01", "bank_otp": "654321"}, follow_redirects=True)
    assert "Official Payment Receipt" in r_ok_net.get_data(as_text=True)


def test_medicine_order_edit_delete_clear(client):
    r1 = client.post(
        "/buy_medicine",
        data={
            "medicine_name": "Paracetamol",
            "quantity": "1",
            "buyer_name": "Order CRUD",
            "phone": "9876543210",
            "state": "Telangana",
            "address": "Old Addr",
            "payment_method": "UPI",
        },
        follow_redirects=True,
    )
    txn_id = re.search(r"TXN-MEDAI-\d+-\d+", r1.get_data(as_text=True)).group(0)
    conn = sqlite3.connect(_test_db)
    order_id = conn.execute("SELECT id FROM medicine_orders WHERE transaction_id = ?", (txn_id,)).fetchone()[0]
    conn.close()

    r_edit = client.post(
        f"/buy_medicine/edit/{order_id}",
        data={"buyer_name": "Order Updated", "quantity": "3", "phone": "9999988888", "state": "Delhi", "address": "New Addr"},
        follow_redirects=True,
    )
    assert "Order Updated" in r_edit.get_data(as_text=True)

    r_del = client.post(f"/buy_medicine/delete/{order_id}", follow_redirects=True)
    assert "Order Updated" not in r_del.get_data(as_text=True)

    r_clr = client.post("/buy_medicine/clear", follow_redirects=True)
    assert "No medicine orders placed yet" in r_clr.get_data(as_text=True)


def test_telemedicine_video_room_lock_and_eprescription(client):
    # Patient books appointment
    client.post("/login", data={"username": "patient", "password": "patient123"})
    r_book = client.post(
        "/appointments/book",
        data={
            "doctor": "Dr. Amit Sharma (General Physician)",
            "appointment_time": "2026-12-25T10:00",
            "language": "Hindi",
            "reason": "Seasonal fever",
            "consultation_fee": "199",
            "payment_method": "UPI",
        },
        follow_redirects=True,
    )
    txn_id = re.search(r"TXN-MEDAI-\d+-\d+", r_book.get_data(as_text=True)).group(0)
    conn = sqlite3.connect(_test_db)
    appt_id = conn.execute("SELECT id FROM appointments WHERE transaction_id = ?", (txn_id,)).fetchone()[0]
    conn.close()

    # Unpaid appointment blocked from video room
    r_block = client.get(f"/appointments/video/{appt_id}", follow_redirects=True)
    assert "Please complete consultation payment" in r_block.get_data(as_text=True)

    # Complete payment -> enter video room
    client.post(f"/pay/{txn_id}", data={"utr_number": "434099887766"})
    r_room = client.get(f"/appointments/video/{appt_id}")
    assert r_room.status_code == 200
    assert "Live Telemedicine Video Room" in r_room.get_data(as_text=True)

    # Doctor saves live e-prescription
    client.post("/login", data={"username": "doctor", "password": "doctor123"})
    r_rx = client.post(
        f"/appointments/video/{appt_id}",
        data={"doctor_prescription": "Paracetamol 500mg BD", "status": "Completed"},
        follow_redirects=True,
    )
    assert "Paracetamol 500mg BD" in r_rx.get_data(as_text=True)


def test_state_selector_and_admin_registration(client):
    r_st = client.post("/set_state", data={"state": "Rajasthan"}, follow_redirects=True)
    assert r_st.status_code == 200
    assert "Rajasthan" in r_st.get_data(as_text=True)

    r_adm_reg = client.post(
        "/admin/register",
        data={"role": "doctor", "username": "doc_pytest_99", "password": "pw1", "confirm_password": "pw1"},
        follow_redirects=True,
    )
    assert "Doctor registration successful" in r_adm_reg.get_data(as_text=True)
