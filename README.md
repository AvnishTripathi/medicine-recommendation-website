# MedAI Recommender — Smart Clinical & Rural Healthcare Platform

An end-to-end **AI Medicine Recommendation, Rural Healthcare Aid, Live Hospital Locator, and Telemedicine** web application built with **Flask**, **Scikit-Learn**, **SQLite**, **Leaflet/OpenStreetMap**, and **Bootstrap 5**.

---

## 1. Problem Statement Alignment

### The Problem
Patients in rural areas, villages, and low-income households face four critical barriers:
1. **Delayed Diagnosis & Unaffordable Medicines:** Limited access to doctors and high branded drug prices cause patients to skip treatment.
2. **Unsafe Self-Medication:** Without checking age limits, allergies, medical history, or drug-drug interactions, patients risk adverse reactions.
3. **Illiteracy & Language Barriers:** Standard medical prescriptions (`1-0-1`, `BD`) are hard to understand for non-readers.
4. **Lack of Local Care & Scheme Awareness:** Patients don't know which nearby hospitals/pharmacies are closest or how to access free government schemes (**Ayushman Bharat PM-JAY**, **Aarogyasri**, **BPL Charity OPD**).

### How MedAI Recommender Solves It
| Feature | Route | Real-World Impact |
| :--- | :--- | :--- |
| **AI Symptom Diagnosis + Confidence** | `/`, `/predict` | MultinomialNB predicts condition from 74 symptoms with **AI Confidence (%)** & top-3 differential diagnoses. |
| **Personalized Medicine Safety** | `/predict` | RandomForest effectiveness score + age check + encrypted allergy/history matching + O(1) drug-drug interaction alerts. |
| **Jan Aushadhi Generic Saver** | `/predict` | Displays low-cost **Jan Aushadhi** generic alternatives (`₹5–₹35`) alongside branded prices. |
| **Visual Schedule & Voice Guide** | `/predict` | Converts dosages to `☀️ Morning • 🌤️ Afternoon • 🌙 Night` icons + **1-Tap Read Aloud** speech synthesis. |
| **All-India Free Hospital Aid** | `/free_aid` | BPL / Ration Card / PM-JAY / ASHA referral requests across **all Indian states** with Hospital Admin `AID-2026-...` tokens. |
| **Live GPS Hospital & Pharmacy Map** | `/pharmacies` | **Leaflet + OpenStreetMap** live GPS tracker & city/state search with Google Maps directions & verified hospital details. |
| **Embedded Telemedicine Video Room** | `/appointments` | Embedded **Jitsi Meet** video consultation room with live patient vitals snapshot & doctor e-prescription. |
| **Production-Style Payments & Receipts** | `/buy_medicine`, `/pay/<txn_id>` | Scannable **UPI QR** (`upi://pay`, 12-digit UTR), **Card** (Luhn + expiry + CVV), **NetBanking** (bank + OTP), and printable QR receipts. |
| **MedBot AI Assistant** | `/api/chat` | Understands symptom synonyms (`fever`, `rash`, `cold`), detects **108/112 emergencies**, and links to all services. |
| **Medicine Reminders** | `/reminders` | 15-second deduplicated polling with browser notifications, in-page alert banner, beep, and TTS voice announcement. |

---

## 2. System Architecture

```mermaid
flowchart LR
    User["Patient / Village Volunteer / Doctor"] --> UI["Bootstrap 5 + Accessible Templates (ARIA)"]
    UI --> Flask["Flask App (app.py) + Security Headers & RBAC"]
    Flask --> ML["Scikit-Learn Models (MultinomialNB + RandomForestRegressor)"]
    Flask --> Crypto["Fernet Encryption (utils.py)"]
    Flask --> DB["SQLite (database.db + Indexed Tables)"]
    UI --> Maps["Leaflet + OpenStreetMap / Overpass / Nominatim"]
    UI --> Video["Embedded Jitsi Meet Video Room"]
```

---

## 3. Code Quality, Efficiency & Security
- **Efficiency:** Indexed SQLite tables (`idx_medicines_disease`, `idx_payments_txn`, `idx_reminders_patient_time`, etc.), batch-fetched side effects (no N+1 queries), and O(1) dictionary lookup for drug interactions.
- **Security:** `werkzeug.security` password hashing, `Fernet` encryption for patient allergies/history, parameterized SQL queries, `@login_required` + `@role_required` RBAC, `HttpOnly`/`SameSite` cookies, HTTP security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`), and strict server-side payment validation.
- **Accessibility:** Skip-to-main-content link, `:focus-visible` keyboard outlines, `aria-label` on all navigation/form/icon controls, `aria-live="polite"` chat updates, visual pill icons, and voice readout.

---

## 4. Setup & Automated Testing

```bash
pip install -r requirements.txt
python app.py
```

Run the full `pytest` unit & integration test suite:

```bash
python -m pytest -v
```
