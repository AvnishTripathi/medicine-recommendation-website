# MedAI Recommender — Smart Clinical & Rural Healthcare Platform

An AI-powered Medicine Recommendation, Telemedicine, and Rural Healthcare Support platform built with **Flask**, **Scikit-Learn**, **SQLite**, and **Bootstrap 5**.

---

## Problem Statement & Solution Alignment

Rural, village, and low-income patients often lack timely access to doctors, struggle to read complex prescriptions, overpay for branded drugs, and don't know where nearby hospitals/pharmacies are or how to claim free government healthcare.

**MedAI Recommender** bridges this gap with:
1. **AI Disease & Medicine Recommendation (`/`)**
   - Predicts likely conditions from 74 symptoms using a trained ML classifier (`model.pkl`) and estimates medicine effectiveness (`effectiveness_model.pkl`).
   - Enforces **patient safety checks**: age limits, encrypted allergy/medical-history conflict detection (`cryptography.fernet`), and **drug-drug interaction warnings**.
2. **Inclusive Rural & Low-Income Healthcare (`/free_aid`, `/result`)**
   - **Jan Aushadhi Generic Price-Saver:** Displays affordable generic equivalents and savings next to every recommended medicine.
   - **Visual Pill Schedule & 1-Tap Voice Guide:** Converts dosages into `☀️ Morning • 🌤️ Afternoon • 🌙 Night` icons and reads instructions aloud via Web Speech Synthesis.
   - **All-India Free Hospital Aid & BPL Tokens (`/free_aid`):** Works across every Indian state & UT for **Ayushman Bharat (PM-JAY)**, **BPL / White Ration Card**, state schemes, and **ASHA referrals**, with hospital admin approval (`AID-2026-...` tokens).
3. **Live GPS Hospital & Pharmacy Finder (`/pharmacies`)**
   - Interactive **Leaflet + OpenStreetMap** live location map showing nearby **Pharmacies** and **Hospitals** with distances, phone numbers, Google Maps directions, and state/city search.
4. **Telemedicine Video Room & E-Prescriptions (`/appointments`)**
   - Embedded **Jitsi Meet** video consultation room with live patient vitals snapshot and real-time doctor e-prescriptions.
5. **Production-Style Payments & Receipts (`/buy_medicine`, `/pay/<txn_id>`, `/receipt/<txn_id>`)**
   - Supports **UPI QR Code** (12-digit UTR verification), **Debit/Credit Card** (Luhn + expiry + CVV validation), and **NetBanking** (bank + customer ID + 6-digit OTP), with printable QR receipts.
   - Free services (`/`, `/free_aid`, `/pharmacies`, `/vitals`, `/reminders`) remain 100% free.
6. **MedBot AI Assistant (`/api/chat`)**
   - Understands everyday symptom synonyms, detects **108/112 emergency red flags**, and links directly to hospitals, free aid, medicine orders, and doctor bookings.

---

## Security & Accessibility Highlights
- **Security:** Password hashing (`werkzeug.security`), encrypted patient allergies/medical history (`Fernet`), parameterized SQL queries, RBAC (`@login_required`, `@role_required`), `HttpOnly`/`SameSite` session cookies, HTTP security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`), and strict server-side payment verification.
- **Accessibility:** ARIA landmarks (`aria-label` on navigation, chat dialog, state selector, and icon controls), descriptive image alt text, voice readout, and visual icon schedules for non-readers.

---

## Running Locally & Running Tests

```bash
pip install -r requirements.txt
python app.py
```

Run the automated test suite (`pytest`):

```bash
pytest -v
```
