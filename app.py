import pandas as pd
import numpy as np
import re
import os
import string
import joblib
import datetime
import io
import sqlite3
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from urllib.parse import urlparse
from PIL import Image

# Scikit-learn imports
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

# ReportLab imports for PDF generation with safety check
try:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

# Download NLTK data (Safe/Graceful Check with direct fallback)
try:
    import nltk
    from nltk.corpus import stopwords
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)
    STOPWORDS = set(stopwords.words("english"))
except Exception:
    # Fallback standard English stop words
    STOPWORDS = {
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", 
        "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself", 
        "it", "its", "itself", "they", "them", "their", "theirs", "themselves", "what", "which", 
        "who", "whom", "this", "that", "these", "those", "am", "is", "are", "was", "were", "be", 
        "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an", 
        "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", "at", "by", 
        "for", "with", "about", "against", "between", "into", "through", "during", "before", 
        "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", 
        "under", "again", "further", "then", "once", "here", "there", "when", "where", "why", 
        "how", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such", 
        "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", 
        "will", "just", "don", "should", "now"
    }

# Safe imports for OCR and QR decoding
try:
    from pyzbar.pyzbar import decode as decode_qr
    PYZBAR_AVAILABLE = True
except Exception:
    PYZBAR_AVAILABLE = False

try:
    import pytesseract
    PYTESSERACT_AVAILABLE = True
except Exception:
    PYTESSERACT_AVAILABLE = False

# ==========================================
# DATABASE CONFIGURATION & OPERATIONS
# ==========================================

def get_db_connection():
    """Establish a connection to the SQLite database."""
    conn = sqlite3.connect('cyber_saathi.db', check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize database tables and seed if empty."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # 1. users table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        username TEXT PRIMARY KEY,
        password TEXT NOT NULL,
        role TEXT NOT NULL
    )
    """)
    
    # 2. phishing_reports table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS phishing_reports (
        scan_id TEXT PRIMARY KEY,
        timestamp TEXT NOT NULL,
        email_content TEXT NOT NULL,
        risk_score REAL NOT NULL,
        threat_level TEXT NOT NULL,
        indicators TEXT,
        recommendations TEXT
    )
    """)
    
    # 3. qr_reports table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS qr_reports (
        scan_id TEXT PRIMARY KEY,
        timestamp TEXT NOT NULL,
        url TEXT NOT NULL,
        risk_score REAL NOT NULL,
        threat_level TEXT NOT NULL,
        indicators TEXT,
        recommendations TEXT,
        image_path TEXT
    )
    """)
    
    # 4. complaints table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS complaints (
        case_id TEXT PRIMARY KEY,
        citizen_name TEXT NOT NULL,
        contact TEXT NOT NULL,
        incident_category TEXT NOT NULL,
        description TEXT NOT NULL,
        evidence TEXT,
        timestamp TEXT NOT NULL,
        status TEXT NOT NULL
    )
    """)
    
    # 5. quiz_scores table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS quiz_scores (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT NOT NULL,
        score INTEGER NOT NULL,
        total INTEGER NOT NULL,
        timestamp TEXT NOT NULL
    )
    """)
    
    # 6. threat_logs table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS threat_logs (
        log_id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        threat_type TEXT NOT NULL,
        description TEXT NOT NULL,
        risk_score REAL NOT NULL,
        threat_level TEXT NOT NULL,
        location TEXT
    )
    """)
    
    # 7. job_reports table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS job_reports (
        scan_id TEXT PRIMARY KEY,
        timestamp TEXT NOT NULL,
        message_content TEXT NOT NULL,
        risk_score REAL NOT NULL,
        threat_level TEXT NOT NULL,
        indicators TEXT,
        recommendations TEXT
    )
    """)
    
    # 8. upi_reports table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS upi_reports (
        scan_id TEXT PRIMARY KEY,
        timestamp TEXT NOT NULL,
        extracted_text TEXT NOT NULL,
        risk_score REAL NOT NULL,
        threat_level TEXT NOT NULL,
        indicators TEXT,
        recommendations TEXT,
        image_path TEXT
    )
    """)
    
    # 9. chatbot_logs table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chatbot_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT,
        timestamp TEXT NOT NULL,
        user_message TEXT NOT NULL,
        bot_response TEXT NOT NULL
    )
    """)
    
    conn.commit()
    
    # Check if we should seed default records
    cursor.execute("SELECT COUNT(*) FROM threat_logs")
    if cursor.fetchone()[0] == 0:
        seed_db(cursor)
        conn.commit()
        
    conn.close()

def seed_db(cursor):
    """Seed SQLite database with structured records to demonstrate dashboards."""
    cursor.execute("INSERT OR IGNORE INTO users VALUES (?, ?, ?)", ("admin", "admin123", "administrator"))
    cursor.execute("INSERT OR IGNORE INTO users VALUES (?, ?, ?)", ("volunteer_delhi", "pass123", "volunteer"))
    
    states = ["Maharashtra", "Delhi", "Karnataka", "Uttar Pradesh", "Tamil Nadu", "Telangana", "West Bengal", "Gujarat"]
    today = datetime.datetime.now()
    
    # Phishing scans seed
    phish_data = [
        ("CS-PH-001", (today - datetime.timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S"), "Urgent password reset required for bank logins: http://verify-account-security-hfd.xyz", 88.5, "High Risk", "Insecure HTTP link;Suspicious TLD;Urgent keywords", "Do NOT click the link;Verify via corporate email;Report to security team"),
        ("CS-PH-002", (today - datetime.timedelta(days=5)).strftime("%Y-%m-%d %H:%M:%S"), "Congratulations you won a lottery of 5 Lakh rupees! Claim now at http://lotto-win-credits.xyz", 94.2, "Critical", "Insecure HTTP link;Suspicious TLD;Excessive links;Lottery keywords", "Do NOT open lottery urls;Never share account details;Block sender"),
        ("CS-PH-003", (today - datetime.timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S"), "Meeting agenda for Friday project review and client presentation setup", 12.0, "Safe", "No major threat indicators", "Review normal email protocol")
    ]
    for ph in phish_data:
        cursor.execute("INSERT INTO phishing_reports VALUES (?, ?, ?, ?, ?, ?, ?)", ph)
        cursor.execute("INSERT INTO threat_logs (timestamp, threat_type, description, risk_score, threat_level, location) VALUES (?, ?, ?, ?, ?, ?)",
                       (ph[1], "Phishing Scan", ph[2][:60]+"...", ph[3], ph[4], states[len(ph[0]) % len(states)]))
        
    # QR scans seed
    qr_data = [
        ("CS-QR-001", (today - datetime.timedelta(days=6)).strftime("%Y-%m-%d %H:%M:%S"), "http://paytm-refund-credits.tk/secure-gateway", 82.5, "High Risk", "Insecure HTTP;Suspicious TLD;Shortener redirect", "Never scan to receive money;Verify payee directly", "uploads/qr_evidence1.png"),
        ("CS-QR-002", (today - datetime.timedelta(days=3)).strftime("%Y-%m-%d %H:%M:%S"), "https://phonepe-merchant-payments.com/official", 15.0, "Safe", "No threat anomalies", "Scan only on validated merchant boards", "")
    ]
    for qr in qr_data:
        cursor.execute("INSERT INTO qr_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?)", qr)
        cursor.execute("INSERT INTO threat_logs (timestamp, threat_type, description, risk_score, threat_level, location) VALUES (?, ?, ?, ?, ?, ?)",
                       (qr[1], "QR Code Scan", qr[2][:60]+"...", qr[3], qr[4], states[len(qr[0]) % len(states)]))

    # Job scans seed
    job_data = [
        ("CS-JB-001", (today - datetime.timedelta(days=4)).strftime("%Y-%m-%d %H:%M:%S"), "Earn Rs 3000 daily. Just like YouTube videos. Join our Telegram VIP tasks group and deposit Rs 500 processing fees now.", 85.0, "High Risk", "Promises high earnings;Upfront fees;WhatsApp/Telegram recruitment", "Do NOT pay security deposit;Official hiring is on corporate portals"),
        ("CS-JB-002", (today - datetime.timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S"), "Hi candidates, please send your resume for software engineer vacancy directly at official website email: hr@tata-consulting.com", 15.0, "Safe", "Standard corporate resume intake", "Verify job page on company portal")
    ]
    for jb in job_data:
        cursor.execute("INSERT INTO job_reports VALUES (?, ?, ?, ?, ?, ?, ?)", jb)
        cursor.execute("INSERT INTO threat_logs (timestamp, threat_type, description, risk_score, threat_level, location) VALUES (?, ?, ?, ?, ?, ?)",
                       (jb[1], "Fake Job Scan", jb[2][:60]+"...", jb[3], jb[4], states[len(jb[0]) % len(states)]))

    # UPI screenshot scans seed
    upi_data = [
        ("CS-UP-001", (today - datetime.timedelta(days=5)).strftime("%Y-%m-%d %H:%M:%S"), "Paytm successful. Paid to Amit. Rs 5000. Ref UTR: 000000000000. Demo screens.", 92.0, "Critical", "Contains mock/spoof app keyword 'demo';Missing valid 12-digit UTR sequence", "Check merchant balance directly;Do NOT trust screens", ""),
        ("CS-UP-002", (today - datetime.timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S"), "GPay Successful. Paid to Rajesh. Rs 2500. UTR: 312245678901. Txn ID: 312245.", 12.5, "Safe", "Valid UTR sequence matching genuine GPay receipt", "Always verify funds credit in bank ledger", "")
    ]
    for up in upi_data:
        cursor.execute("INSERT INTO upi_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?)", up)
        cursor.execute("INSERT INTO threat_logs (timestamp, threat_type, description, risk_score, threat_level, location) VALUES (?, ?, ?, ?, ?, ?)",
                       (up[1], "Fake UPI Scan", up[2][:60]+"...", up[3], up[4], states[len(up[0]) % len(states)]))

    # Citizen complaints seed
    complaint_data = [
        ("CS-2026-00001", "Ramesh Kumar", "+91 98765 43210", "UPI Fraud", "Lost Rs. 25,000 to electricity bill refund scam. Scanned a WhatsApp QR code claiming to cancel bill updates.", "electricity_bill_evidence.png", (today - datetime.timedelta(days=5)).strftime("%Y-%m-%d %H:%M:%S"), "Investigating"),
        ("CS-2026-00002", "Priya Sharma", "+91 87654 32109", "Fake Job Scam", "Paid Rs 10,000 for Telegram tasks merchant review task. Group admin banned me immediately after final deposit.", "job_scam_ss.png", (today - datetime.timedelta(days=3)).strftime("%Y-%m-%d %H:%M:%S"), "Flagged"),
        ("CS-2026-00003", "Anil Patel", "+91 76543 21098", "Digital Arrest", "Scammers posing as Customs Officials called over video threatening legal actions. They asked Rs. 50,000 for clearance.", "", (today - datetime.timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S"), "Resolved")
    ]
    for cp in complaint_data:
        cursor.execute("INSERT INTO complaints VALUES (?, ?, ?, ?, ?, ?, ?, ?)", cp)
        cursor.execute("INSERT INTO threat_logs (timestamp, threat_type, description, risk_score, threat_level, location) VALUES (?, ?, ?, ?, ?, ?)",
                       (cp[6], "Citizen Complaint", cp[4][:60]+"...", 90.0, "Critical", states[len(cp[0]) % len(states)]))
        
    # Quiz scores seed
    quiz_data = [
        ("Aman_CyberSec", 4, 5, (today - datetime.timedelta(days=4)).strftime("%Y-%m-%d %H:%M:%S")),
        ("Sneha_Sec", 5, 5, (today - datetime.timedelta(days=3)).strftime("%Y-%m-%d %H:%M:%S")),
        ("Raj_Vigilant", 3, 5, (today - datetime.timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S"))
    ]
    for qz in quiz_data:
        cursor.execute("INSERT INTO quiz_scores (username, score, total, timestamp) VALUES (?, ?, ?, ?)", qz)

def get_db_statistics():
    """Retrieve statistical values from SQLite tables dynamically."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute("SELECT COUNT(*) FROM complaints")
    c_complaints = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM phishing_reports")
    c_phishing = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM qr_reports")
    c_qr = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM job_reports")
    c_job = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM upi_reports")
    c_upi = cursor.fetchone()[0]
    
    total_reports = c_complaints + c_phishing + c_qr + c_job + c_upi
    
    # Calculate average risk across all scans
    cursor.execute("""
        SELECT AVG(risk_score) FROM (
            SELECT risk_score FROM phishing_reports
            UNION ALL
            SELECT risk_score FROM qr_reports
            UNION ALL
            SELECT risk_score FROM job_reports
            UNION ALL
            SELECT risk_score FROM upi_reports
        )
    """)
    row = cursor.fetchone()
    avg_risk = round(row[0], 1) if row and row[0] is not None else 0.0
    
    # High risk counts (between 70.0 and 90.0)
    cursor.execute("""
        SELECT COUNT(*) FROM (
            SELECT risk_score FROM phishing_reports WHERE risk_score >= 70.0 AND risk_score < 90.0
            UNION ALL
            SELECT risk_score FROM qr_reports WHERE risk_score >= 70.0 AND risk_score < 90.0
            UNION ALL
            SELECT risk_score FROM job_reports WHERE risk_score >= 70.0 AND risk_score < 90.0
            UNION ALL
            SELECT risk_score FROM upi_reports WHERE risk_score >= 70.0 AND risk_score < 90.0
        )
    """)
    high_risk_cases = cursor.fetchone()[0]
    
    # Critical risk counts (>= 90.0)
    cursor.execute("""
        SELECT COUNT(*) FROM (
            SELECT risk_score FROM phishing_reports WHERE risk_score >= 90.0
            UNION ALL
            SELECT risk_score FROM qr_reports WHERE risk_score >= 90.0
            UNION ALL
            SELECT risk_score FROM job_reports WHERE risk_score >= 90.0
            UNION ALL
            SELECT risk_score FROM upi_reports WHERE risk_score >= 90.0
        )
    """)
    critical_cases = cursor.fetchone()[0]
    
    conn.close()
    
    return {
        "total_reports": total_reports,
        "complaints": c_complaints,
        "phishing": c_phishing,
        "qr": c_qr,
        "job": c_job,
        "upi": c_upi,
        "avg_risk": avg_risk,
        "high_risk": high_risk_cases,
        "critical": critical_cases
    }

def generate_case_id():
    """Generate automatic incrementing case ID: CS-2026-00001."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT case_id FROM complaints ORDER BY case_id DESC LIMIT 1")
    row = cursor.fetchone()
    conn.close()
    
    if row:
        last_id = row['case_id']
        try:
            parts = last_id.split('-')
            last_num = int(parts[2])
            new_num = last_num + 1
            return f"CS-2026-{new_num:05d}"
        except Exception:
            pass
    return "CS-2026-00001"

# ==========================================
# CORE DATA PROCESSING & FEATURE ENGINEERING
# ==========================================

def clean_text(text):
    """Clean and preprocess the email text body."""
    if not isinstance(text, str):
        return ""
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    words = text.lower().split()
    cleaned = [w for w in words if w not in STOPWORDS]
    return " ".join(cleaned)

def extract_features(email_body):
    """Extract advanced heuristic and URL-based features from email body."""
    if not isinstance(email_body, str):
        email_body = ""
        
    urls = re.findall(r'(https?://[^\s\'"<>]+)', email_body)
    url_count = len(urls)
    http_count = sum(1 for url in urls if url.startswith('http://'))
    
    susp_tlds = ('.xyz', '.top', '.tk', '.club', '.zip', '.info', '.work', '.link', '.loan', '.click', '.gq', '.cf', '.ml', '.ga')
    susp_tld_count = 0
    ip_domain_count = 0
    
    shorteners = ('bit.ly', 'tinyurl.com', 't.co', 'goo.gl', 'ow.ly', 'is.gd', 'buff.ly', 'adf.ly')
    shortened_url_count = 0
    url_details = []
    
    for url in urls:
        try:
            parsed = urlparse(url)
            netloc = parsed.netloc.lower()
            
            is_susp_tld = netloc.endswith(susp_tlds) or any(f'.{tld}.' in netloc for tld in susp_tlds)
            if is_susp_tld:
                susp_tld_count += 1
                
            is_ip = bool(re.match(r'^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(:\d+)?$', netloc))
            if is_ip:
                ip_domain_count += 1
                
            is_short = any(s in netloc for s in shorteners)
            if is_short:
                shortened_url_count += 1
                
            url_details.append({
                "url": url,
                "domain": netloc,
                "protocol": parsed.scheme.upper(),
                "insecure": parsed.scheme.lower() == 'http',
                "susp_tld": is_susp_tld,
                "is_ip_domain": is_ip,
                "shortened": is_short
            })
        except Exception:
            pass
            
    body_len = len(email_body)
    
    urgent_words = [
        'urgent', 'immediately', 'action', 'verify', 'suspended', 'security', 
        'unusual', 'password', 'bank', 'account', 'expire', 'login', 'limit',
        'restrict', 'alert', 'notification', 'transfer', 'billing', 'invoice', 'claim'
    ]
    email_lower = email_body.lower()
    urgent_word_count = sum(email_lower.count(word) for word in urgent_words)
    
    return {
        "url_count": url_count,
        "http_count": http_count,
        "suspicious_tld_count": susp_tld_count,
        "ip_domain_count": ip_domain_count,
        "shortened_url_count": shortened_url_count,
        "body_len": body_len,
        "urgent_word_count": urgent_word_count,
        "url_details": url_details
    }

def get_features_df(data):
    """Convert a DataFrame with 'email_body' into an engineered feature set."""
    features_list = []
    for body in data['email_body']:
        feats = extract_features(body)
        feats['cleaned_body'] = clean_text(body)
        feats.pop('url_details', None)
        features_list.append(feats)
    return pd.DataFrame(features_list)

# ==========================================
# MODEL MANAGEMENT & TRAINING
# ==========================================

def get_default_dataset():
    """Returns a synthetic standard training set for immediate offline app use."""
    data = [
        {"email_body": "Urgent security alert! Your banking account has been locked. Verify your credentials immediately at http://secure-login-bank-verification.xyz/update. Failure to act in 24 hours will result in permanent suspension.", "label": 1},
        {"email_body": "Congratulations! You have won a $1000 Amazon gift card. Click here to claim your prize now: http://amazon-rewards-claim.tk/win. Enter your email and password to log in.", "label": 1},
        {"email_body": "Important notice: Unusual sign-in activity detected on your PayPal account. Please click the link to confirm your identity: http://192.168.10.45/paypal-auth/login.php.", "label": 1},
        {"email_body": "Dear customer, your Netflix subscription payment failed. Update your card information immediately at http://bit.ly/netflix-pay-renew to avoid service interruption.", "label": 1},
        {"email_body": "Your account password has expired. Update your Office 365 password now: http://microsoft-update-login-portal.club/auth.", "label": 1},
        {"email_body": "Urgent invoice notification. Please review the attached unpaid invoice and transfer the funds immediately: http://invoice-payment-center.top/download.", "label": 1},
        {"email_body": "Dear Apple User, your iCloud storage is full. Get 50GB free space now. Login instantly to claim: http://apple-space-login.xyz.", "label": 1},
        {"email_body": "ALERT: Your package delivery has failed. Pay the outstanding fee of $1.50 within 12 hours or package will be returned: http://usps-tracking-support.tk.", "label": 1},
        
        {"email_body": "Hi team, just a reminder that our weekly progress meeting is scheduled for tomorrow at 10 AM in the conference room. Please update your slides before then.", "label": 0},
        {"email_body": "Hello John, I have reviewed the draft report you sent over. It looks solid, but let's make sure we double-check the financial figures on page 4. Thanks, Sarah.", "label": 0},
        {"email_body": "Your monthly billing statement is now available online. Log in to your secure client portal at https://www.github.com to view your invoice. Thank you for your business.", "label": 0},
        {"email_body": "Hi there, I wanted to follow up on our discussion yesterday. Let me know if you are free for a quick call on Friday afternoon to finalize the details.", "label": 0},
        {"email_body": "Dear student, this is to confirm your registration for the upcoming Cybersecurity workshop on Saturday. The event starts at 9 AM in Auditorium 2.", "label": 0},
        {"email_body": "Hi, I just shared the project repository with you. Let me know if you can access it: https://github.com/my-project/repo. Looking forward to your feedback.", "label": 0},
        {"email_body": "Hi Team, the company holiday schedule for the upcoming winter break has been uploaded to the intranet HR portal. Please review it.", "label": 0},
        {"email_body": "Your order has shipped! Tracking number details are available at https://www.fedex.com. Delivery estimated by Friday.", "label": 0}
    ]
    return pd.DataFrame(data)

def train_model(data, model_path='phishing_model.pkl'):
    """Trains a ColumnTransformer Random Forest classifier and serializes it."""
    X_feats = get_features_df(data)
    y = data['label']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('text', TfidfVectorizer(max_features=1000), 'cleaned_body'),
            ('num', 'passthrough', [
                'url_count', 'http_count', 'suspicious_tld_count', 
                'ip_domain_count', 'shortened_url_count', 'body_len', 'urgent_word_count'
            ])
        ]
    )
    
    pipeline = make_pipeline(preprocessor, RandomForestClassifier(n_estimators=100, random_state=42))
    pipeline.fit(X_feats, y)
    
    train_acc = pipeline.score(X_feats, y)
    st.session_state['last_train_accuracy'] = train_acc
    
    joblib.dump(pipeline, model_path)
    return pipeline

def load_or_init_model():
    """Loads existing model or initializes a new one on first run."""
    model_path = 'phishing_model.pkl'
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception:
            pass
    default_df = get_default_dataset()
    return train_model(default_df, model_path)

# ==========================================
# SCAM DETECTION LOGIC & ENGINES
# ==========================================

def analyze_email(pipeline, email_body):
    """Calculates AI probability, processes heuristics, triggers indicators, and builds details."""
    feats = extract_features(email_body)
    cleaned = clean_text(email_body)
    
    test_feats = feats.copy()
    test_feats.pop('url_details', None)
    test_feats['cleaned_body'] = cleaned
    df_input = pd.DataFrame([test_feats])
    
    ai_prob = pipeline.predict_proba(df_input)[0][1]
    risk_score = ai_prob * 100
    
    heuristics_triggered = []
    if feats['http_count'] > 0:
        risk_score += 15
        heuristics_triggered.append("Insecure HTTP link(s) found")
    if feats['ip_domain_count'] > 0:
        risk_score += 20
        heuristics_triggered.append("IP address hostname used in URL")
    if feats['shortened_url_count'] > 0:
        risk_score += 10
        heuristics_triggered.append("URL shortener service detected")
    if feats['suspicious_tld_count'] > 0:
        risk_score += 15
        heuristics_triggered.append("Suspicious TLD (e.g., .xyz, .top, .tk)")
    if feats['url_count'] > 5:
        risk_score += 10
        heuristics_triggered.append("Excessive links count (>5)")
    if feats['urgent_word_count'] > 3:
        risk_score += 10
        heuristics_triggered.append("Urgent/Threatening language keywords")
        
    risk_score = min(max(risk_score, 0.0), 100.0)
    risk_score = round(risk_score, 1)
    
    if risk_score <= 20.0:
        threat_level = "Safe"
        color_hex = "#22c55e"
        card_class = "safe"
    elif risk_score <= 45.0:
        threat_level = "Low Risk"
        color_hex = "#3b82f6"
        card_class = "low"
    elif risk_score <= 70.0:
        threat_level = "Medium Risk"
        color_hex = "#f59e0b"
        card_class = "medium"
    elif risk_score <= 90.0:
        threat_level = "High Risk"
        color_hex = "#f97316"
        card_class = "high"
    else:
        threat_level = "Critical"
        color_hex = "#ef4444"
        card_class = "critical"
        
    recommendations = []
    if threat_level == "Safe":
        recommendations.append("This content appears normal. Always verify banking domains manually.")
        recommendations.append("Verify financial or credential requests via official independent channels.")
    else:
        recommendations.append("⚠️ Do NOT click on any link, scan QR, or download attachments.")
        if feats['http_count'] > 0:
            recommendations.append("🔒 Insecure: The links use HTTP. Official logins always require HTTPS.")
        if feats['ip_domain_count'] > 0:
            recommendations.append("🚫 Avoid Host IPs: Real organizations never use direct IP addresses (like http://192.168.x.x) in links.")
        if feats['suspicious_tld_count'] > 0:
            recommendations.append("🌐 Domain Verification: The domains end in unsafe TLDs (e.g., .xyz, .tk). Standard services use .com, .org, or .net.")
        if feats['shortened_url_count'] > 0:
            recommendations.append("🔗 Expander URL: The URL is shortened to mask its target destination. Do not click unless expanded.")
        if feats['urgent_word_count'] > 3:
            recommendations.append("⏰ Emotional Engineering: Phishers rely on fake urgency. Do not let pressure bypass security protocols.")
        recommendations.append("🛡️ Report Incident: Flag this log to your local cybersecurity coordinator immediately.")
        
    return {
        "risk_score": risk_score,
        "threat_level": threat_level,
        "color": color_hex,
        "card_class": card_class,
        "heuristics": heuristics_triggered,
        "recommendations": recommendations,
        "url_details": feats['url_details'],
        "features": feats
    }

def analyze_job_offer(text):
    """Scan and compute risk index of part-time job task offers."""
    if not isinstance(text, str):
        text = ""
        
    urgent_keywords = ["immediately", "urgent", "slots filling", "hurry", "limited seats", "limited spots"]
    financial_keywords = ["deposit", "security fee", "merchant task", "prepayment", "commission", "registration fee", "processing fee", "investment", "invest"]
    earnings_keywords = ["earn", "salary", "daily pay", "part time", "part-time", "extra income", "per day", "income", "rs.", "rs", "rupees", "usd", "likes", "subscribing", "rating"]
    platform_keywords = ["whatsapp", "telegram", "chat", "dm", "message", "t.me", "wa.me"]
    
    triggered_indicators = []
    risk_score = 10.0
    text_lower = text.lower()
    
    earnings_matches = [w for w in earnings_keywords if w in text_lower]
    if len(earnings_matches) >= 2:
        risk_score += 25
        triggered_indicators.append("Promises high task-based earnings / part-time wages")
        
    fin_matches = [w for w in financial_keywords if w in text_lower]
    if len(fin_matches) >= 1:
        risk_score += 35
        triggered_indicators.append("Requires upfront fee, merchant deposit, or security investment")
        
    plat_matches = [w for w in platform_keywords if w in text_lower]
    if len(plat_matches) >= 1:
        risk_score += 15
        triggered_indicators.append("Directs recruitment communication to WhatsApp/Telegram chats")
        
    urg_matches = [w for w in urgent_keywords if w in text_lower]
    if len(urg_matches) >= 1:
        risk_score += 10
        triggered_indicators.append("Uses high-pressure urgency language")
        
    if len(text) < 50:
        risk_score += 10
        triggered_indicators.append("Unusually short job advertisement text")

    risk_score = min(max(risk_score, 0.0), 100.0)
    risk_score = round(risk_score, 1)
    
    if risk_score <= 20.0:
        threat_level = "Safe"
        color = "#22c55e"
        card_class = "safe"
    elif risk_score <= 45.0:
        threat_level = "Low Risk"
        color = "#3b82f6"
        card_class = "low"
    elif risk_score <= 70.0:
        threat_level = "Medium Risk"
        color = "#f59e0b"
        card_class = "medium"
    elif risk_score <= 90.0:
        threat_level = "High Risk"
        color = "#f97316"
        card_class = "high"
    else:
        threat_level = "Critical"
        color = "#ef4444"
        card_class = "critical"
        
    recommendations = []
    if threat_level == "Safe":
        recommendations.append("This recruitment message appears normal. Verify company credentials through official channels.")
        recommendations.append("Verify job vacancies directly on the organization's official website.")
    else:
        recommendations.append("⚠️ DO NOT transfer any money for registration, VIP membership, or merchant tasks.")
        if any(w in text_lower for w in financial_keywords):
            recommendations.append("🔒 Real Jobs Don't Charge: Legitimate companies will NEVER ask a candidate for money to secure a job.")
        if any(w in text_lower for w in platform_keywords):
            recommendations.append("💬 Official Communication: Professional recruiters communicate via corporate email, not Telegram task groups.")
        recommendations.append("🛡️ Block and report the sender contact immediately on 1930 portal.")
        
    return {
        "risk_score": risk_score,
        "threat_level": threat_level,
        "color": color,
        "card_class": card_class,
        "heuristics": triggered_indicators,
        "recommendations": recommendations
    }

def analyze_upi_receipt(text):
    """Scan OCR-extracted screenshot text for fake transaction spoof cues."""
    if not isinstance(text, str):
        text = ""
        
    text_lower = text.lower()
    triggered_indicators = []
    risk_score = 10.0
    
    spoof_words = ["spoof", "demo", "prank", "fake", "mock", "generated", "paytm spoof", "phonepe spoof", "gpay spoof"]
    for word in spoof_words:
        if word in text_lower:
            risk_score += 45
            triggered_indicators.append(f"Contains mock/spoof app keyword: '{word}'")
            
    spelling_errors = ["sucessfuly", "sucess", "successfuly", "received to", "transfered", "refrence"]
    for word in spelling_errors:
        if word in text_lower:
            risk_score += 25
            triggered_indicators.append(f"Grammar/spelling anomaly: '{word}' (indicates fake receipt app generator)")
            
    utr_pattern = r'\b\d{12}\b'
    utr_matches = re.findall(utr_pattern, text)
    
    has_ref_word = any(x in text_lower for x in ["utr", "txn id", "transaction id", "ref no", "reference no", "ref. no"])
    if not has_ref_word:
        risk_score += 20
        triggered_indicators.append("Missing transaction reference keywords (UTR / Txn ID / Ref No)")
        
    if not utr_matches:
        risk_score += 25
        triggered_indicators.append("Missing standard 12-digit UPI UTR transaction reference sequence")
        
    if not ("successful" in text_lower or "completed" in text_lower or "paid" in text_lower or "sent" in text_lower):
        risk_score += 15
        triggered_indicators.append("Receipt does not clearly specify transaction state ('Successful', 'Paid', 'Sent')")

    risk_score = min(max(risk_score, 0.0), 100.0)
    risk_score = round(risk_score, 1)
    
    if risk_score <= 20.0:
        threat_level = "Safe"
        color = "#22c55e"
        card_class = "safe"
    elif risk_score <= 45.0:
        threat_level = "Low Risk"
        color = "#3b82f6"
        card_class = "low"
    elif risk_score <= 70.0:
        threat_level = "Medium Risk"
        color = "#f59e0b"
        card_class = "medium"
    elif risk_score <= 90.0:
        threat_level = "High Risk"
        color = "#f97316"
        card_class = "high"
    else:
        threat_level = "Critical"
        color = "#ef4444"
        card_class = "critical"
        
    recommendations = []
    if threat_level == "Safe":
        recommendations.append("This screenshot contains typical genuine UPI transaction identifiers.")
        recommendations.append("Always check your direct bank account ledger (via official app or net banking) to verify funds receipt.")
    else:
        recommendations.append("⚠️ DO NOT rely on the uploaded screenshot. It shows high indicators of being generated by a spoof app.")
        recommendations.append("🔒 Real-Time Verification: Open your official merchant portal or banking app directly to check if the transaction is credit-cleared.")
        if not utr_matches:
            recommendations.append("🚫 No Valid UTR: Genuine UPI payments always generate a 12-digit UTR beginning with 3 or 4.")
        recommendations.append("📞 Contact Banking Support: If the sender claims the amount is debited, ask them to provide their official debit SMS.")
        
    return {
        "risk_score": risk_score,
        "threat_level": threat_level,
        "color": color,
        "card_class": card_class,
        "heuristics": triggered_indicators,
        "recommendations": recommendations
    }

# ==========================================
# REPORT & CERTIFICATE GENERATION
# ==========================================

def generate_report_file(risk_score, threat_level, heuristics, recommendations, text_snippet=None, scan_type="Phishing Detection"):
    """Generates a downloadable PDF report, or falls back to a text report if ReportLab is missing."""
    if REPORTLAB_AVAILABLE:
        try:
            buffer = io.BytesIO()
            p = canvas.Canvas(buffer, pagesize=letter)
            p.setTitle("Cyber Saathi Threat Incident Report")
            
            p.setFillColorRGB(0.05, 0.08, 0.15)
            p.rect(0, 710, 612, 110, fill=1, stroke=0)
            
            p.setFillColorRGB(0.0, 1.0, 0.8)
            p.setFont("Helvetica-Bold", 24)
            p.drawString(40, 770, "CYBER SAATHI")
            p.setFillColorRGB(1.0, 1.0, 1.0)
            p.setFont("Helvetica", 10)
            p.drawString(40, 750, f"AI-Powered Citizen Cyber Safety Platform | {scan_type}")
            p.drawString(410, 750, f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            
            p.setFillColorRGB(0.1, 0.1, 0.1)
            p.setFont("Helvetica-Bold", 14)
            p.drawString(40, 670, "Threat Evaluation Assessment Profile")
            
            p.setFont("Helvetica", 11)
            p.drawString(40, 640, f"Calculated AI Risk Score: {risk_score}%")
            p.drawString(40, 620, f"Threat Level Classification: {threat_level}")
            
            if threat_level == "Safe":
                p.setFillColorRGB(0.0, 0.8, 0.3)
            elif threat_level in ["Low Risk", "Medium Risk"]:
                p.setFillColorRGB(0.9, 0.6, 0.0)
            else:
                p.setFillColorRGB(0.9, 0.0, 0.2)
            p.rect(260, 615, 120, 40, fill=1, stroke=0)
            p.setFillColorRGB(1.0, 1.0, 1.0)
            p.setFont("Helvetica-Bold", 12)
            p.drawCentredString(320, 630, threat_level.upper())
            
            p.setFillColorRGB(0.1, 0.1, 0.1)
            p.setFont("Helvetica-Bold", 12)
            p.drawString(40, 570, "Flagged Threat Indicators:")
            p.setFont("Helvetica", 10)
            y = 550
            if heuristics:
                for h in heuristics:
                    p.drawString(50, y, f"- {h}")
                    y -= 18
            else:
                p.drawString(50, y, "No major threat indicators or heuristic anomalies flagged.")
                y -= 18
                
            y -= 15
            p.setFont("Helvetica-Bold", 12)
            p.drawString(40, y, "Actionable Security Recommendations:")
            p.setFont("Helvetica", 10)
            y -= 20
            for r in recommendations:
                words = r.split()
                line = ""
                for word in words:
                    if len(line + " " + word) < 85:
                        line += " " + word
                    else:
                        p.drawString(55, y, f"* {line.strip()}")
                        y -= 15
                        line = word
                if line:
                    p.drawString(55, y, f"* {line.strip()}")
                    y -= 15
                    
            if text_snippet:
                y -= 15
                p.setFont("Helvetica-Bold", 12)
                p.drawString(40, y, "Analyzed Content Snippet:")
                p.setFont("Courier", 9)
                p.setFillColorRGB(0.2, 0.2, 0.2)
                y -= 20
                snippet = text_snippet[:300] + ("..." if len(text_snippet) > 300 else "")
                lines = snippet.split('\n')
                for l in lines:
                    if y < 60:
                        break
                    p.drawString(50, y, l[:90])
                    y -= 12
                    
            p.setFillColorRGB(0.9, 0.9, 0.9)
            p.rect(0, 0, 612, 35, fill=1, stroke=0)
            p.setFillColorRGB(0.3, 0.3, 0.3)
            p.setFont("Helvetica-Oblique", 8)
            p.drawCentredString(306, 15, "Generated securely via Cyber Saathi Platform. Report digital scams to local authority links.")
            
            p.showPage()
            p.save()
            buffer.seek(0)
            return buffer.getvalue(), "application/pdf", "pdf"
        except Exception:
            pass

    # Safe Fallback to standard Text report
    report_text = f"""==================================================
CYBER SAATHI - THREAT INCIDENT SECURITY REPORT
==================================================
Scan Type: {scan_type}
Date/Time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
--------------------------------------------------
Threat Evaluation Assessment Profile
--------------------------------------------------
Calculated AI Risk Score: {risk_score}%
Threat Level Classification: {threat_level.upper()}

Flagged Threat Indicators:
"""
    if heuristics:
        for h in heuristics:
            report_text += f"- {h}\n"
    else:
        report_text += "- No major threat indicators flagged.\n"
        
    report_text += "\nActionable Security Recommendations:\n"
    for r in recommendations:
        report_text += f"* {r}\n"
        
    if text_snippet:
        report_text += f"\nAnalyzed Content Snippet:\n{text_snippet}\n"
        
    report_text += "\n==================================================\n"
    return report_text.encode('utf-8'), "text/plain", "txt"

def generate_quiz_certificate(name, score, total):
    """Generates a downloadable PDF completion certificate using ReportLab."""
    if REPORTLAB_AVAILABLE:
        try:
            buffer = io.BytesIO()
            p = canvas.Canvas(buffer, pagesize=letter)
            p.setTitle("Cyber Saathi Certification of Achievement")
            
            # Certificate Border
            p.setStrokeColorRGB(0.0, 1.0, 0.8) # Neon Cyan
            p.setLineWidth(5)
            p.rect(20, 20, 572, 752)
            
            p.setStrokeColorRGB(0.05, 0.08, 0.15)
            p.setLineWidth(1)
            p.rect(25, 25, 562, 742)
            
            # Header block
            p.setFillColorRGB(0.05, 0.08, 0.15)
            p.rect(30, 600, 552, 160, fill=1, stroke=0)
            
            # Title
            p.setFillColorRGB(0.0, 1.0, 0.8)
            p.setFont("Helvetica-Bold", 26)
            p.drawCentredString(306, 680, "CYBER SAATHI")
            
            p.setFillColorRGB(1.0, 1.0, 1.0)
            p.setFont("Helvetica", 12)
            p.drawCentredString(306, 640, "National Citizen Cyber Vigilance Portal")
            
            # Certificate Text
            p.setFillColorRGB(0.1, 0.1, 0.1)
            p.setFont("Helvetica-Bold", 22)
            p.drawCentredString(306, 500, "CERTIFICATE OF ACHIEVEMENT")
            
            p.setFont("Helvetica", 14)
            p.drawCentredString(306, 450, "This is proudly presented to")
            
            p.setFillColorRGB(0.0, 0.6, 0.8)
            p.setFont("Helvetica-Bold", 24)
            p.drawCentredString(306, 400, name.upper())
            
            p.setFillColorRGB(0.1, 0.1, 0.1)
            p.setFont("Helvetica", 14)
            p.drawCentredString(306, 350, "for successfully demonstrating safety knowledge in the")
            p.setFont("Helvetica-Bold", 16)
            p.drawCentredString(306, 310, "National Cyber Security Awareness Quiz")
            
            p.setFont("Helvetica", 14)
            p.drawCentredString(306, 260, f"Passing Score: {score} / {total} (Percentage: {int(score/total*100)}%)")
            
            # Date and verification
            p.setFont("Helvetica", 10)
            p.drawString(80, 150, f"Date Issued: {datetime.datetime.now().strftime('%Y-%m-%d')}")
            p.drawRightString(532, 150, "Authorized by: Cyber Saathi SOC")
            
            p.setStrokeColorRGB(0.5, 0.5, 0.5)
            p.line(80, 140, 200, 140)
            p.line(412, 140, 532, 140)
            
            p.setFont("Helvetica-Oblique", 8)
            p.drawCentredString(306, 50, "Verify certificate authenticity at https://cybercrime.gov.in")
            
            p.showPage()
            p.save()
            buffer.seek(0)
            return buffer.getvalue(), "application/pdf", "pdf"
        except Exception:
            pass
            
    # Text certificate fallback
    cert_text = f"""
============================================================
                     CYBER SAATHI
          CERTIFICATE OF CYBER SAFETY AWARENESS
============================================================
This is to certify that:
Name: {name.upper()}

has successfully completed the National Cyber Security Awareness Quiz
with a score of {score} / {total} ({int(score/total*100)}%).

Date of Completion: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Issued By: Cyber Saathi Security Operations Center (SOC)
Verify at: https://cybercrime.gov.in
============================================================
"""
    return cert_text.encode('utf-8'), "text/plain", "txt"

# ==========================================
# SECURE FILE UPLOAD UTILITY
# ==========================================

def save_uploaded_file(uploaded_file):
    """Validates and saves uploaded evidence file securely, returning the saved path."""
    if uploaded_file is None:
        return None
    file_name = uploaded_file.name
    ext = os.path.splitext(file_name)[1].lower()
    if ext not in ['.jpg', '.jpeg', '.png']:
        st.error("Invalid file format. Only JPG, JPEG, and PNG are allowed.")
        return None
        
    if uploaded_file.size > 5 * 1024 * 1024:
        st.error("File is too large. Maximum size allowed is 5MB.")
        return None
        
    os.makedirs("uploads", exist_ok=True)
    unique_name = f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{file_name}"
    safe_path = os.path.join("uploads", unique_name)
    
    with open(safe_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
        
    return safe_path

# ==========================================
# GEOSPATIAL MAP DRAWING UTILITY
# ==========================================

def draw_india_threat_map():
    """Renders a Plotly scatter plot acting as an India threat density map based on DB values."""
    conn = get_db_connection()
    df = pd.read_sql_query("SELECT location, COUNT(*) as incident_count, AVG(risk_score) as avg_risk FROM threat_logs GROUP BY location", conn)
    conn.close()
    
    coords = {
        "Maharashtra": {"lat": 19.7515, "lon": 75.7139},
        "Delhi": {"lat": 28.7041, "lon": 77.1025},
        "Karnataka": {"lat": 15.3173, "lon": 75.7139},
        "Uttar Pradesh": {"lat": 26.8467, "lon": 80.9462},
        "Tamil Nadu": {"lat": 11.1271, "lon": 78.6569},
        "Telangana": {"lat": 18.1124, "lon": 79.0193},
        "West Bengal": {"lat": 22.9868, "lon": 87.8550},
        "Gujarat": {"lat": 22.2587, "lon": 71.1924},
        "Other": {"lat": 20.5937, "lon": 78.9629}
    }
    
    if df.empty:
        fig = go.Figure()
        fig.update_layout(title="No threat data logged for mapping.")
        return fig
        
    df['lat'] = df['location'].map(lambda x: coords.get(x, coords["Other"])["lat"])
    df['lon'] = df['location'].map(lambda x: coords.get(x, coords["Other"])["lon"])
    
    fig = px.scatter(
        df,
        x="lon",
        y="lat",
        size="incident_count",
        color="avg_risk",
        hover_name="location",
        text="location",
        size_max=30,
        color_continuous_scale=["#22c55e", "#f59e0b", "#ef4444"],
        title="Geospatial Threat Log Distribution (India Center-Grid)"
    )
    
    fig.update_traces(
        textposition='top center',
        marker=dict(line=dict(width=1, color='#5b8dff'))
    )
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='#0e131f',
        font={'color': "#e2e8f0"},
        xaxis=dict(showgrid=False, zeroline=False, visible=False),
        yaxis=dict(showgrid=False, zeroline=False, visible=False),
        height=380,
        margin=dict(l=0, r=0, t=40, b=0)
    )
    
    return fig

# ==========================================
# STREAMLIT APPLICATION ROUTER
# ==========================================

def main():
    # Make sure DB schema is setup
    init_db()
    
    st.set_page_config(
        page_title="Cyber Saathi Portal",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # PREMIUM ENTERPRISE DESIGN SYSTEM — visual layer only, no functional changes
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

    :root {
        --bg-app: #0a0e1a;
        --bg-card: #131826;
        --bg-card-hover: #171d2e;
        --bg-elevated: #1a2033;
        --border-subtle: rgba(148, 163, 184, 0.12);
        --border-strong: rgba(148, 163, 184, 0.22);
        --text-primary: #f1f5f9;
        --text-secondary: #94a3b8;
        --text-muted: #64748b;
        --accent: #5b8dff;
        --accent-2: #22d3ee;
        --accent-soft: rgba(91, 141, 255, 0.12);
        --safe: #22c55e;
        --low: #3b82f6;
        --medium: #f59e0b;
        --high: #f97316;
        --critical: #ef4444;
        --radius-md: 10px;
        --radius-lg: 14px;
        --shadow-soft: 0 4px 16px rgba(0, 0, 0, 0.35);
        --shadow-elevated: 0 12px 32px rgba(0, 0, 0, 0.45);
    }

    * { font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important; }

    .stApp {
        background:
            radial-gradient(1200px 600px at 15% -5%, rgba(91,141,255,0.08), transparent 60%),
            radial-gradient(1000px 500px at 100% 0%, rgba(34,211,238,0.05), transparent 55%),
            var(--bg-app) !important;
        color: var(--text-primary) !important;
    }

    /* Typography */
    h1, h2, h3 {
        color: var(--text-primary) !important;
        font-weight: 800 !important;
        letter-spacing: -0.02em;
        text-shadow: none !important;
    }
    h4, h5, h6 { color: var(--text-primary) !important; font-weight: 700 !important; }
    p, span, li, label, .stMarkdown { color: var(--text-secondary); }
    hr { border-color: var(--border-subtle) !important; margin: 1.75rem 0 !important; }

    /* Main content padding */
    .block-container { padding-top: 2rem !important; padding-bottom: 3rem !important; max-width: 1300px; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1120 0%, #0a0d18 100%) !important;
        border-right: 1px solid var(--border-subtle);
    }
    [data-testid="stSidebar"] .block-container { padding-top: 1.25rem; }
    [data-testid="stSidebar"] label, [data-testid="stSidebar"] p { color: var(--text-secondary) !important; }

    /* Sidebar radio nav styled as a modern menu list */
    [data-testid="stSidebar"] div[role="radiogroup"] { gap: 4px; display: flex; flex-direction: column; }
    [data-testid="stSidebar"] div[role="radiogroup"] label {
        background: transparent;
        border-radius: var(--radius-md);
        padding: 10px 14px !important;
        margin: 1px 0 !important;
        transition: all 0.18s ease;
        border: 1px solid transparent;
        cursor: pointer;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: var(--bg-card-hover);
        border-color: var(--border-subtle);
    }
    [data-testid="stSidebar"] div[role="radiogroup"] input:checked ~ div {
        border-color: var(--accent) !important;
    }

    /* Metric / result cards */
    .metric-card {
        border-radius: var(--radius-lg);
        padding: 22px 24px;
        margin-top: 8px;
        margin-bottom: 20px;
        color: var(--text-primary);
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        box-shadow: var(--shadow-soft);
        height: 160px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-sizing: border-box;
        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
        position: relative;
        overflow: hidden;
    }
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: var(--shadow-elevated);
        border-color: var(--border-strong);
    }
    .metric-card h4 {
        margin: 0 0 8px 0 !important;
        font-size: 0.78rem !important;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        font-weight: 700 !important;
        color: var(--text-secondary) !important;
    }
    .metric-card div.value {
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        font-variant-numeric: tabular-nums;
    }
    .metric-card p { color: var(--text-muted) !important; }

    .safe    { border-left: 3px solid var(--safe); }
    .low     { border-left: 3px solid var(--low); }
    .medium  { border-left: 3px solid var(--medium); }
    .high    { border-left: 3px solid var(--high); }
    .critical{ border-left: 3px solid var(--critical); box-shadow: 0 0 0 1px rgba(239,68,68,0.15), var(--shadow-soft); }

    .safe    div.value { color: var(--safe); }
    .low     div.value { color: var(--low); }
    .medium  div.value { color: var(--medium); }
    .high    div.value { color: var(--high); }
    .critical div.value{ color: var(--critical); }

    /* Buttons */
    div.stButton > button {
        background: var(--bg-card) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: var(--radius-md) !important;
        font-weight: 600 !important;
        padding: 0.55rem 1.1rem !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 1px 2px rgba(0,0,0,0.2);
    }
    div.stButton > button:hover {
        background: linear-gradient(135deg, var(--accent) 0%, #4a72e0 100%) !important;
        color: #ffffff !important;
        border-color: var(--accent) !important;
        box-shadow: 0 8px 20px rgba(91, 141, 255, 0.35) !important;
        transform: translateY(-1px);
    }
    div.stButton > button:active { transform: translateY(0); }

    button[kind="primary"] {
        background: linear-gradient(135deg, var(--accent) 0%, #4a72e0 100%) !important;
        border: none !important;
        color: #fff !important;
    }

    /* Download buttons */
    div.stDownloadButton > button {
        background: linear-gradient(135deg, var(--accent) 0%, #4a72e0 100%) !important;
        color: #fff !important;
        border: none !important;
        border-radius: var(--radius-md) !important;
        font-weight: 700 !important;
        padding: 0.65rem 1.2rem !important;
        box-shadow: 0 6px 18px rgba(91, 141, 255, 0.28) !important;
        transition: all 0.2s ease !important;
    }
    div.stDownloadButton > button:hover {
        box-shadow: 0 10px 26px rgba(91, 141, 255, 0.42) !important;
        transform: translateY(-1px);
    }

    /* Inputs */
    .stTextInput input, .stTextArea textarea, .stNumberInput input {
        background: var(--bg-card) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: var(--radius-md) !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .stTextInput input:focus, .stTextArea textarea:focus, .stNumberInput input:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 3px var(--accent-soft) !important;
    }
    .stTextInput input::placeholder, .stTextArea textarea::placeholder { color: var(--text-muted) !important; }

    /* File uploader */
    [data-testid="stFileUploaderDropzone"] {
        background: var(--bg-card) !important;
        border: 1.5px dashed var(--border-strong) !important;
        border-radius: var(--radius-lg) !important;
        transition: border-color 0.2s ease, background 0.2s ease;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--accent) !important;
        background: var(--bg-card-hover) !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--border-subtle); }
    .stTabs [data-baseweb="tab"] {
        color: var(--text-secondary) !important;
        font-weight: 600 !important;
        border-radius: var(--radius-md) var(--radius-md) 0 0 !important;
        padding: 10px 18px !important;
    }
    .stTabs [aria-selected="true"] {
        color: var(--accent) !important;
        background: var(--accent-soft) !important;
    }

    /* Alerts */
    [data-testid="stAlert"] {
        border-radius: var(--radius-md) !important;
        border: 1px solid var(--border-subtle) !important;
        backdrop-filter: blur(6px);
    }

    /* Dataframes / tables */
    [data-testid="stDataFrame"], .stTable {
        border-radius: var(--radius-lg) !important;
        overflow: hidden;
        border: 1px solid var(--border-subtle) !important;
    }

    /* Metric widget (st.metric) */
    [data-testid="stMetric"] {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: var(--radius-lg);
        padding: 16px 18px;
    }
    [data-testid="stMetricLabel"] { color: var(--text-secondary) !important; }
    [data-testid="stMetricValue"] { color: var(--text-primary) !important; font-weight: 800 !important; }

    /* Expander */
    .streamlit-expanderHeader {
        background: var(--bg-card) !important;
        border-radius: var(--radius-md) !important;
        border: 1px solid var(--border-subtle) !important;
        font-weight: 600 !important;
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 10px; height: 10px; }
    ::-webkit-scrollbar-track { background: var(--bg-app); }
    ::-webkit-scrollbar-thumb { background: var(--bg-elevated); border-radius: 6px; }
    ::-webkit-scrollbar-thumb:hover { background: var(--border-strong); }

    /* Fade-in animation for content blocks */
    .block-container { animation: fadeIn 0.4s ease; }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(6px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* Badge pill helper */
    .css-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid var(--border-subtle);
        background: var(--bg-card);
        color: var(--text-secondary);
    }
    </style>
    """, unsafe_allow_html=True)

    # Initialize model in session state
    if 'model' not in st.session_state:
        st.session_state['model'] = load_or_init_model()
    if 'last_train_accuracy' not in st.session_state:
        st.session_state['last_train_accuracy'] = 0.94
        
    # Caches for results
    if 'scan_result' not in st.session_state:
        st.session_state['scan_result'] = None
    if 'qr_scan_result' not in st.session_state:
        st.session_state['qr_scan_result'] = None
    if 'job_scan_result' not in st.session_state:
        st.session_state['job_scan_result'] = None
    if 'upi_scan_result' not in st.session_state:
        st.session_state['upi_scan_result'] = None

    # Title block
    st.markdown("""
    <div style="text-align: center; margin-top: 4px; margin-bottom: 32px; padding-bottom: 24px; border-bottom: 1px solid var(--border-subtle);">
        <div style="display:inline-flex; align-items:center; gap:12px; padding: 8px 20px; border-radius: 999px;
                    background: linear-gradient(135deg, rgba(91,141,255,0.12), rgba(34,211,238,0.08));
                    border: 1px solid rgba(91,141,255,0.25); margin-bottom: 18px;">
            <span style="font-size: 1.4rem;">🛡️</span>
            <span style="font-size: 0.78rem; font-weight: 700; letter-spacing: 0.08em; color: #5b8dff; text-transform: uppercase;">Enterprise Cyber Defense Platform</span>
        </div>
        <h1 style="font-size: 2.8rem; margin: 0; line-height: 1.1;
                   background: linear-gradient(135deg, #f1f5f9 20%, #5b8dff 65%, #22d3ee 100%);
                   -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
                   font-weight: 900; letter-spacing: -0.03em;">
            Cyber Saathi
        </h1>
        <p style="color: #94a3b8; font-size: 1.02rem; letter-spacing: 0.01em; margin: 10px 0 0 0; font-weight: 500;">
            AI-Powered Citizen Cyber Safety &amp; Volunteer Intelligence Platform
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar Navigation Router
    st.sidebar.markdown("""
    <div style="text-align: center; padding: 6px 0 22px 0; margin-bottom: 10px; border-bottom: 1px solid rgba(148,163,184,0.12);">
        <div style="display:inline-flex; align-items:center; justify-content:center; width:52px; height:52px;
                    border-radius: 14px; background: linear-gradient(135deg, #5b8dff, #22d3ee);
                    box-shadow: 0 6px 18px rgba(91,141,255,0.35); margin-bottom: 10px;">
            <span style="font-size: 1.7rem;">🛡️</span>
        </div>
        <div style="font-size: 1.05rem; font-weight: 800; color: #f1f5f9; letter-spacing: -0.01em;">Cyber Saathi</div>
        <div style="font-size: 0.68rem; font-weight: 700; letter-spacing: 0.1em; color: #64748b; text-transform: uppercase; margin-top: 2px;">Command Console</div>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown("""
    <div style="font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; color: #64748b;
                text-transform: uppercase; margin: 4px 0 6px 4px;">Modules</div>
    """, unsafe_allow_html=True)

    menu_choice = st.sidebar.radio(
        "Modules",
        [
            "🏠 Home Dashboard",
            "🔍 Phishing Detection",
            "📷 QR Scam Detection",
            "💼 Fake Job Scam Detector",
            "💳 Fake UPI Screenshot Analyzer",
            "🚨 Complaint Reporting Center",
            "🤖 AI Cyber Safety Assistant",
            "💡 Cyber Awareness Hub",
            "📊 Threat Analytics",
            "🤝 Community Intelligence",
            "⚙️ Model Manager"
        ],
        label_visibility="collapsed"
    )
    
    st.sidebar.markdown("""
    <div style="margin-top: 18px; padding-top: 16px; border-top: 1px solid rgba(148,163,184,0.12);">
        <div style="font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; color: #64748b;
                    text-transform: uppercase; margin: 0 0 10px 4px;">System Status</div>
        <div style="background: #131826; border: 1px solid rgba(148,163,184,0.12); border-radius: 10px; padding: 12px 14px; margin-bottom: 8px;">
            <div style="display:flex; align-items:center; justify-content:space-between;">
                <span style="font-size:0.8rem; color:#94a3b8; font-weight:500;">Platform Mode</span>
                <span style="display:inline-flex; align-items:center; gap:5px; font-size:0.76rem; font-weight:700; color:#22c55e;">
                    <span style="width:6px; height:6px; border-radius:50%; background:#22c55e; box-shadow:0 0 6px #22c55e;"></span>
                    Citizen Vigilance
                </span>
            </div>
        </div>
        <div style="background: #131826; border: 1px solid rgba(148,163,184,0.12); border-radius: 10px; padding: 12px 14px; margin-bottom: 8px;">
            <div style="display:flex; align-items:center; justify-content:space-between;">
                <span style="font-size:0.8rem; color:#94a3b8; font-weight:500;">Volunteer Nodes</span>
                <span style="font-size:0.76rem; font-weight:700; color:#f1f5f9;">Active (SQLite)</span>
            </div>
        </div>
        <div style="background: #131826; border: 1px solid rgba(148,163,184,0.12); border-radius: 10px; padding: 12px 14px;">
            <div style="display:flex; align-items:center; justify-content:space-between;">
                <span style="font-size:0.8rem; color:#94a3b8; font-weight:500;">Classifier Engine</span>
                <span style="font-size:0.76rem; font-weight:700; color:#f1f5f9;">RandomForest ML</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Fetch fresh DB statistics for display
    stats = get_db_statistics()

    # ==========================================
    # MODULE 1: HOME DASHBOARD
    # ==========================================
    if menu_choice == "🏠 Home Dashboard":
        st.subheader("🏠 Citizen Safety Command Center")
        st.write("Welcome to Cyber Saathi. Monitor community safety metrics, recent threats, and alerts reported across national volunteer networks.")
        
        # Render Metric Cards (Accented & Identical Height Grid)
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.markdown(f"""
            <div class="metric-card low">
                <h4>Total Incident Reports</h4>
                <div class="value">{stats['total_reports']}</div>
                <p style="margin:5px 0 0 0; opacity:0.8; font-size:0.85rem;">Recorded in active SQLite DB.</p>
            </div>
            """, unsafe_allow_html=True)
        with col_m2:
            st.markdown(f"""
            <div class="metric-card medium">
                <h4>Phishing Scans</h4>
                <div class="value">{stats['phishing']}</div>
                <p style="margin:5px 0 0 0; opacity:0.8; font-size:0.85rem;">Scanned emails and URLs.</p>
            </div>
            """, unsafe_allow_html=True)
        with col_m3:
            st.markdown(f"""
            <div class="metric-card high">
                <h4>QR Code Scans</h4>
                <div class="value">{stats['qr']}</div>
                <p style="margin:5px 0 0 0; opacity:0.8; font-size:0.85rem;">Decoded QR destination links.</p>
            </div>
            """, unsafe_allow_html=True)
        with col_m4:
            st.markdown(f"""
            <div class="metric-card critical">
                <h4>Average Risk Score</h4>
                <div class="value">{stats['avg_risk']}%</div>
                <p style="margin:5px 0 0 0; opacity:0.8; font-size:0.85rem;">AI risk assessment index.</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        col_l, col_r = st.columns([2, 1])
        
        with col_l:
            st.markdown("### 🗺️ Incident Demographics Map")
            st.plotly_chart(draw_india_threat_map(), use_container_width=True)
            
            st.markdown("### 🔔 Recent Threat Activity Feed")
            st.write("Chronological logs of suspicious digital artifacts investigated on the portal:")
            
            conn = get_db_connection()
            feed_df = pd.read_sql_query("SELECT timestamp as Time, threat_type as Type, description as Details, threat_level as Level, risk_score as 'Risk (%)' FROM threat_logs ORDER BY timestamp DESC LIMIT 5", conn)
            conn.close()
            
            if not feed_df.empty:
                st.dataframe(feed_df, use_container_width=True)
            else:
                st.info("No activity feed recorded.")
            
        with col_r:
            st.markdown("### ⚠️ Active Community Alerts")
            st.markdown("""
            <div style="background:#131826; border:1px solid rgba(148,163,184,0.12); border-left:3px solid #ef4444;
                        border-radius:10px; padding:14px 16px; margin-bottom:10px;">
                <div style="font-size:0.85rem; font-weight:700; color:#f1f5f9; margin-bottom:4px;">🔴 Digital Arrest Alert</div>
                <div style="font-size:0.8rem; color:#94a3b8; line-height:1.5;">Callers posing as CBI/Police over Skype threatening immediate arrests over parcels. Legitimate agencies never arrest online.</div>
            </div>
            <div style="background:#131826; border:1px solid rgba(148,163,184,0.12); border-left:3px solid #f59e0b;
                        border-radius:10px; padding:14px 16px; margin-bottom:10px;">
                <div style="font-size:0.85rem; font-weight:700; color:#f1f5f9; margin-bottom:4px;">🟡 Cashback QR Code Fraud</div>
                <div style="font-size:0.8rem; color:#94a3b8; line-height:1.5;">Fraudsters sending WhatsApp stickers saying 'Scan to receive payment'. Scanning UPI QRs always debits money.</div>
            </div>
            <div style="background:#131826; border:1px solid rgba(148,163,184,0.12); border-left:3px solid #f59e0b;
                        border-radius:10px; padding:14px 16px;">
                <div style="font-size:0.85rem; font-weight:700; color:#f1f5f9; margin-bottom:4px;">🟡 Fake Job Offers</div>
                <div style="font-size:0.8rem; color:#94a3b8; line-height:1.5;">Telegram task groups asking deposits for movie reviews and "VIP" task unlocks.</div>
            </div>
            """, unsafe_allow_html=True)

    # ==========================================
    # MODULE 2: PHISHING DETECTION
    # ==========================================
    elif menu_choice == "🔍 Phishing Detection":
        st.subheader("🔍 ML Phishing & URL Audit scanner")
        st.write("Analyze suspicious email contents or web links. Our machine learning pipeline parses word distributions and numeric URL heuristics.")

        email_input = st.text_area("Enter Message Body / Link to inspect:", height=180, placeholder="Paste email content here...")
        
        col_btn1, col_btn2 = st.columns([1, 5])
        with col_btn1:
            check_clicked = st.button("Analyze Artifact")
        with col_btn2:
            if st.button("Load Email Phishing Template"):
                email_input = "URGENT NOTICE: Suspicious activity detected on your PayPal account. Update credentials immediately or account will be frozen permanently: http://192.168.12.33/paypal-security/login.html"
                st.info("Template loaded! Click 'Analyze Artifact' above.")

        if check_clicked:
            if email_input.strip() == "":
                st.warning("Please supply input text to analyze.")
            else:
                with st.spinner("Analyzing text elements & URL signatures..."):
                    result = analyze_email(st.session_state['model'], email_input)
                    st.session_state['scan_result'] = {
                        "result": result,
                        "email_input": email_input
                    }
                    
                    # Save to database
                    conn = get_db_connection()
                    cursor = conn.cursor()
                    scan_id = f"CS-PH-{int(datetime.datetime.now().timestamp())}"
                    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    
                    cursor.execute("""
                        INSERT INTO phishing_reports VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (scan_id, timestamp, email_input, result['risk_score'], result['threat_level'], 
                          ";".join(result['heuristics']), ";".join(result['recommendations'])))
                    
                    cursor.execute("""
                        INSERT INTO threat_logs (timestamp, threat_type, description, risk_score, threat_level, location)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """, (timestamp, "Phishing Scan", email_input[:60]+"...", result['risk_score'], result['threat_level'], "Other"))
                    
                    conn.commit()
                    conn.close()

        if st.session_state['scan_result'] is not None:
            scan_data = st.session_state['scan_result']
            result = scan_data['result']
            email_input = scan_data['email_input']
            
            st.markdown("---")
            c_card1, c_card2 = st.columns(2)
            with c_card1:
                st.markdown(f"""
                <div class="metric-card {result['card_class']}">
                    <h4>Threat Level Evaluation</h4>
                    <div class="value">{result['threat_level']}</div>
                </div>
                """, unsafe_allow_html=True)
            with c_card2:
                st.markdown(f"""
                <div class="metric-card {result['card_class']}">
                    <h4>Integrated Risk Score</h4>
                    <div class="value">{result['risk_score']} %</div>
                </div>
                """, unsafe_allow_html=True)

            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = result['risk_score'],
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': result['color']},
                    'bgcolor': "#131826",
                    'steps': [
                        {'range': [0, 20], 'color': 'rgba(0, 255, 102, 0.1)'},
                        {'range': [20, 45], 'color': 'rgba(0, 153, 255, 0.1)'},
                        {'range': [45, 70], 'color': 'rgba(255, 170, 0, 0.1)'},
                        {'range': [70, 90], 'color': 'rgba(255, 102, 0, 0.1)'},
                        {'range': [90, 100], 'color': 'rgba(255, 7, 58, 0.1)'}
                    ]
                }
            ))
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font={'color': "#e2e8f0"}, height=220)
            st.plotly_chart(fig, use_container_width=True)

            c_l, c_r = st.columns(2)
            with c_l:
                st.markdown("### 🔍 Flags Triggered")
                if result['heuristics']:
                    for h in result['heuristics']:
                        st.markdown(f"- 🔴 **{h}**")
                else:
                    st.markdown("- ✅ No suspicious heuristics flagged.")
            with c_r:
                st.markdown("### 🛡️ Actions Checklist")
                for rec in result['recommendations']:
                    st.markdown(rec)

            report_bytes, mime_type, file_ext = generate_report_file(
                result['risk_score'], 
                result['threat_level'], 
                result['heuristics'], 
                result['recommendations'], 
                email_input,
                scan_type="Phishing Detection Scanner"
            )
            
            if not REPORTLAB_AVAILABLE:
                st.info("Notice: reportlab is not installed. Platform generated a TXT security report. Run `pip install reportlab` to unlock PDF downloads.")
            
            st.markdown("---")
            st.download_button(
                label=f"📥 Download Threat Incident Report ({file_ext.upper()})",
                data=report_bytes,
                file_name=f"cyber_saathi_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.{file_ext}",
                mime=mime_type
            )

    # ==========================================
    # MODULE 3: QR CODE SCAM DETECTION
    # ==========================================
    elif menu_choice == "📷 QR Scam Detection":
        st.subheader("📷 QR Code Scam & Destination URL Analyzer")
        st.write("Scammers place QR codes in public zones or send them via chat. Upload a QR code image to decode and analyze its web safety signature.")

        qr_file = st.file_uploader("Upload QR Code Image:", type=["jpg", "png", "jpeg"])
        manual_url_div = st.empty()
        
        qr_url_input = ""
        
        if qr_file is not None:
            if not PYZBAR_AVAILABLE:
                st.warning("QR decoding libraries (pyzbar) are missing on this server instance. Please copy and paste the decoded QR destination URL below.")
                qr_url_input = st.text_input("Paste Decoded URL:")
            else:
                try:
                    img = Image.open(qr_file)
                    decoded_list = decode_qr(img)
                    if decoded_list:
                        qr_url_input = decoded_list[0].data.decode('utf-8')
                        st.success(f"Successfully decoded URL: `{qr_url_input}`")
                    else:
                        st.error("No QR code found in the image. Please enter the URL manually.")
                        qr_url_input = st.text_input("Enter QR Destination URL:")
                except Exception as e:
                    st.error(f"Decoding failed: {str(e)}")
                    qr_url_input = st.text_input("Enter QR Destination URL:")
        else:
            qr_url_input = st.text_input("Paste QR Destination URL directly to scan:")

        col_btn1, col_btn2 = st.columns([1, 5])
        with col_btn1:
            check_qr = st.button("Scan QR Destination")
        with col_btn2:
            if st.button("Load Mock QR Scam URL"):
                st.info("Paste this inside the URL box: `http://electricity-bill-refunds-secure.xyz/invoice` and click Scan.")

        if check_qr:
            if qr_url_input.strip() == "":
                st.warning("Please supply a URL to analyze.")
            else:
                with st.spinner("Analyzing destination safety parameters..."):
                    result = analyze_email(st.session_state['model'], qr_url_input)
                    st.session_state['qr_scan_result'] = {
                        "result": result,
                        "url": qr_url_input
                    }
                    
                    # Store scan in database
                    conn = get_db_connection()
                    cursor = conn.cursor()
                    scan_id = f"CS-QR-{int(datetime.datetime.now().timestamp())}"
                    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    
                    cursor.execute("""
                        INSERT INTO qr_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, (scan_id, timestamp, qr_url_input, result['risk_score'], result['threat_level'], 
                          ";".join(result['heuristics']), ";".join(result['recommendations']), ""))
                    
                    cursor.execute("""
                        INSERT INTO threat_logs (timestamp, threat_type, description, risk_score, threat_level, location)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """, (timestamp, "QR Code Scan", qr_url_input[:60]+"...", result['risk_score'], result['threat_level'], "Other"))
                    
                    conn.commit()
                    conn.close()

        if st.session_state['qr_scan_result'] is not None:
            qr_data = st.session_state['qr_scan_result']
            result = qr_data['result']
            qr_url_input = qr_data['url']
            
            st.markdown("---")
            c_card1, c_card2 = st.columns(2)
            with c_card1:
                st.markdown(f"""
                <div class="metric-card {result['card_class']}">
                    <h4>Threat Level Evaluation</h4>
                    <div class="value">{result['threat_level']}</div>
                </div>
                """, unsafe_allow_html=True)
            with c_card2:
                st.markdown(f"""
                <div class="metric-card {result['card_class']}">
                    <h4>QR Scams Risk Score</h4>
                    <div class="value">{result['risk_score']} %</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("### 🔍 QR Destination Threat Flags")
            if result['heuristics']:
                for h in result['heuristics']:
                    st.markdown(f"- 🔴 **{h}**")
            else:
                st.markdown("- ✅ No suspicious parameters flagged.")
                
            st.markdown("### 🛡️ Recommended QR Actions")
            st.markdown("* 🚫 **Never Scan to Receive Money**: Remember, scanning a QR code is exclusively used to pay money, never to receive credits.")
            st.markdown("* 🔍 **Verify Gateway**: Ensure the destination link redirects to a registered bank gateway.")

            report_bytes, mime_type, file_ext = generate_report_file(
                result['risk_score'],
                result['threat_level'],
                result['heuristics'],
                result['recommendations'],
                qr_url_input,
                scan_type="QR Code Destination Audit"
            )
            
            st.markdown("---")
            st.download_button(
                label=f"📥 Download QR Incident Report ({file_ext.upper()})",
                data=report_bytes,
                file_name=f"cyber_saathi_qr_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.{file_ext}",
                mime=mime_type
            )

    # ==========================================
    # MODULE 4: FAKE JOB SCAM DETECTOR
    # ==========================================
    elif menu_choice == "💼 Fake Job Scam Detector":
        st.subheader("💼 Part-Time YouTube & Task Job Scam Detector")
        st.write("Scammers target individuals on chats offering daily pay for completing small tasks (likes, ratings) and then demanding VIP fees.")

        job_input = st.text_area("Enter Job Offer Message Details:", height=180, placeholder="Paste recruitment text or WhatsApp offer...")
        
        col_btn1, col_btn2 = st.columns([1, 5])
        with col_btn1:
            check_job = st.button("Audit Job Offer")
        with col_btn2:
            if st.button("Load Task Scam Offer Template"):
                job_input = "Hi dear! You have been selected for part-time work. You can earn Rs 3000 to Rs 8000 daily by simply subscribing to our YouTube channels. No experience needed. Contact admin on Telegram VIP Tasks group. First task pays immediately, but VIP upgrade requires Rs. 1000 deposit."
                st.info("Job Template loaded. Click Audit Job Offer above.")

        if check_job:
            if job_input.strip() == "":
                st.warning("Please supply job text to analyze.")
            else:
                with st.spinner("Parsing linguistic markers..."):
                    result = analyze_job_offer(job_input)
                    st.session_state['job_scan_result'] = {
                        "result": result,
                        "text": job_input
                    }
                    
                    # Store scan in database
                    conn = get_db_connection()
                    cursor = conn.cursor()
                    scan_id = f"CS-JB-{int(datetime.datetime.now().timestamp())}"
                    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    
                    cursor.execute("""
                        INSERT INTO job_reports VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (scan_id, timestamp, job_input, result['risk_score'], result['threat_level'], 
                          ";".join(result['heuristics']), ";".join(result['recommendations'])))
                    
                    cursor.execute("""
                        INSERT INTO threat_logs (timestamp, threat_type, description, risk_score, threat_level, location)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """, (timestamp, "Fake Job Scan", job_input[:60]+"...", result['risk_score'], result['threat_level'], "Other"))
                    
                    conn.commit()
                    conn.close()

        if st.session_state['job_scan_result'] is not None:
            job_data = st.session_state['job_scan_result']
            result = job_data['result']
            job_input = job_data['text']
            
            st.markdown("---")
            c_card1, c_card2 = st.columns(2)
            with c_card1:
                st.markdown(f"""
                <div class="metric-card {result['card_class']}">
                    <h4>Threat Evaluation</h4>
                    <div class="value">{result['threat_level']}</div>
                </div>
                """, unsafe_allow_html=True)
            with c_card2:
                st.markdown(f"""
                <div class="metric-card {result['card_class']}">
                    <h4>Fake Job Risk index</h4>
                    <div class="value">{result['risk_score']} %</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("### 🔍 Risk Indicators Detected")
            if result['heuristics']:
                for h in result['heuristics']:
                    st.markdown(f"- 🔴 **{h}**")
            else:
                st.markdown("- ✅ No major task-scam triggers detected.")

            st.markdown("### 🛡️ Recommended Protections")
            for rec in result['recommendations']:
                st.markdown(rec)

            report_bytes, mime_type, file_ext = generate_report_file(
                result['risk_score'],
                result['threat_level'],
                result['heuristics'],
                result['recommendations'],
                job_input,
                scan_type="Fake Job Heuristic Analysis"
            )
            
            st.markdown("---")
            st.download_button(
                label=f"📥 Download Job Incident Report ({file_ext.upper()})",
                data=report_bytes,
                file_name=f"cyber_saathi_job_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.{file_ext}",
                mime=mime_type
            )

    # ==========================================
    # MODULE 5: FAKE UPI SCREENSHOT ANALYZER
    # ==========================================
    elif menu_choice == "💳 Fake UPI Screenshot Analyzer":
        st.subheader("💳 Fake UPI Receipt Screenshot OCR Analyzer")
        st.write("Scan screenshots of payment receipts to verify their authenticity. Our engine checks for spelling errors and missing reference patterns.")

        uploaded_img = st.file_uploader("Upload Payment Receipt Screenshot:", type=["jpg", "png", "jpeg"])
        manual_ocr_text = ""
        
        if uploaded_img is not None:
            if not PYTESSERACT_AVAILABLE:
                st.warning("OCR Engine (pytesseract) is not configured on this server. Please enter the text content of the receipt manually below.")
                manual_ocr_text = st.text_area("Paste receipt text content:")
            else:
                try:
                    img = Image.open(uploaded_img)
                    extracted = pytesseract.image_to_string(img)
                    if extracted.strip() != "":
                        manual_ocr_text = extracted
                        st.success("OCR successfully extracted receipt text!")
                        st.text_area("Extracted OCR Text:", value=manual_ocr_text, height=120)
                    else:
                        st.error("OCR extracted no text. Please paste details manually below.")
                        manual_ocr_text = st.text_area("Paste receipt text content:")
                except Exception as e:
                    st.error(f"OCR scan failed: {str(e)}. Enter details manually below.")
                    manual_ocr_text = st.text_area("Paste receipt text content:")
        else:
            manual_ocr_text = st.text_area("Enter receipt text directly:")

        col_btn1, col_btn2 = st.columns([1, 5])
        with col_btn1:
            check_receipt = st.button("Analyze Receipt Text")
        with col_btn2:
            if st.button("Load Spoof Paytm Receipt Example"):
                manual_ocr_text = "Paytm Successfuly Received. Rs 5000 sent to Priya. Transaction Demo mode. Txn ID: null. Ref: refrence."
                st.info("Spoof text loaded! Click Analyze Receipt Text above.")

        if check_receipt:
            if manual_ocr_text.strip() == "":
                st.warning("Please supply screenshot text to analyze.")
            else:
                with st.spinner("Analyzing receipt text indicators..."):
                    result = analyze_upi_receipt(manual_ocr_text)
                    st.session_state['upi_scan_result'] = {
                        "result": result,
                        "text": manual_ocr_text
                    }
                    
                    # Store scan in database
                    conn = get_db_connection()
                    cursor = conn.cursor()
                    scan_id = f"CS-UP-{int(datetime.datetime.now().timestamp())}"
                    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    
                    cursor.execute("""
                        INSERT INTO upi_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, (scan_id, timestamp, manual_ocr_text, result['risk_score'], result['threat_level'], 
                          ";".join(result['heuristics']), ";".join(result['recommendations']), ""))
                    
                    cursor.execute("""
                        INSERT INTO threat_logs (timestamp, threat_type, description, risk_score, threat_level, location)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """, (timestamp, "Fake UPI Scan", manual_ocr_text[:60]+"...", result['risk_score'], result['threat_level'], "Other"))
                    
                    conn.commit()
                    conn.close()

        if st.session_state['upi_scan_result'] is not None:
            upi_data = st.session_state['upi_scan_result']
            result = upi_data['result']
            manual_ocr_text = upi_data['text']
            
            st.markdown("---")
            c_card1, c_card2 = st.columns(2)
            with c_card1:
                st.markdown(f"""
                <div class="metric-card {result['card_class']}">
                    <h4>Threat Evaluation</h4>
                    <div class="value">{result['threat_level']}</div>
                </div>
                """, unsafe_allow_html=True)
            with c_card2:
                st.markdown(f"""
                <div class="metric-card {result['card_class']}">
                    <h4>Fake Screen Risk index</h4>
                    <div class="value">{result['risk_score']} %</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("### 🔍 Risk Indicators Detected")
            if result['heuristics']:
                for h in result['heuristics']:
                    st.markdown(f"- 🔴 **{h}**")
            else:
                st.markdown("- ✅ No receipt validation anomalies detected.")

            st.markdown("### 🛡️ Recommended Protections")
            for rec in result['recommendations']:
                st.markdown(rec)

            report_bytes, mime_type, file_ext = generate_report_file(
                result['risk_score'],
                result['threat_level'],
                result['heuristics'],
                result['recommendations'],
                manual_ocr_text,
                scan_type="Fake UPI Screenshot Analysis"
            )
            
            st.markdown("---")
            st.download_button(
                label=f"📥 Download Screenshot Incident Report ({file_ext.upper()})",
                data=report_bytes,
                file_name=f"cyber_saathi_upi_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.{file_ext}",
                mime=mime_type
            )

    # ==========================================
    # MODULE 6: COMPLAINT REPORTING CENTER
    # ==========================================
    elif menu_choice == "🚨 Complaint Reporting Center":
        st.subheader("🚨 Citizen Scam reporting Center")
        st.write("Report suspicious numbers, links, UPI IDs, or messages to volunteer networks. Auto-generates Case IDs for national tracking.")

        with st.form("reporting_form"):
            report_name = st.text_input("Name (Leave empty to report anonymously):", placeholder="Optional")
            threat_type = st.selectbox("Scam/Threat Category:", ["UPI Fraud", "Fake Job Scam", "QR Code Scam", "Digital Arrest", "OTP Scam", "Phishing Web Link", "Social Engineering", "Other"])
            scam_details = st.text_area("Scam Details (Describe what happened):", placeholder="Describe phone calls, messages received...")
            scam_url_phone = st.text_input("Scam URL / Phishing Phone Number / UPI ID:", placeholder="Enter links, numbers, etc.")
            scam_location = st.selectbox("State/Location of Scam Occurrence:", ["Maharashtra", "Delhi", "Karnataka", "Uttar Pradesh", "Tamil Nadu", "Telangana", "West Bengal", "Gujarat", "Other"])
            screenshot_file = st.file_uploader("Upload Scam Screenshot / Evidence:", type=["jpg", "png", "jpeg"])
            
            submit_report = st.form_submit_button("Submit Threat Report")

        if submit_report:
            if scam_details.strip() == "" or scam_url_phone.strip() == "":
                st.error("Please supply both Scam details and URL/Phone info to submit report.")
            else:
                saved_path = save_uploaded_file(screenshot_file) if screenshot_file else ""
                case_id = generate_case_id()
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                name = report_name.strip() if report_name.strip() != "" else "Anonymous"
                
                # Insert complaint into DB
                conn = get_db_connection()
                cursor = conn.cursor()
                
                cursor.execute("""
                    INSERT INTO complaints VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (case_id, name, scam_url_phone, threat_type, scam_details, saved_path, timestamp, "Reported"))
                
                cursor.execute("""
                    INSERT INTO threat_logs (timestamp, threat_type, description, risk_score, threat_level, location)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (timestamp, "Citizen Complaint", scam_details[:60]+"...", 90.0, "Critical", scam_location))
                
                conn.commit()
                conn.close()
                
                st.success(f"Thank you! Your threat report has been filed. Generated Case ID: **{case_id}**.")
                st.balloons()

        st.markdown("---")
        st.markdown("### 📋 Filed Complaints Registry")
        conn = get_db_connection()
        complaints_df = pd.read_sql_query("SELECT case_id as 'Case ID', citizen_name as Citizen, contact as 'Details', incident_category as Category, timestamp as Date, status as Status FROM complaints ORDER BY timestamp DESC", conn)
        conn.close()
        
        if not complaints_df.empty:
            st.dataframe(complaints_df, use_container_width=True)
        else:
            st.info("No reports filed in the database yet.")

    # ==========================================
    # MODULE 7: AI CYBER SAFETY ASSISTANT
    # ==========================================
    elif menu_choice == "🤖 AI Cyber Safety Assistant":
        st.subheader("🤖 Cyber Saathi AI Safety Assistant")
        st.write("Ask Cyber Saathi safety guidance on UPI refunds, QR hacks, digital arrest notices, or safe browsing practices.")

        user_msg = st.text_input("Enter your cybersecurity query:", placeholder="e.g. Someone is threatening me with Digital Arrest online, what to do?")
        
        if st.button("Ask Assistant"):
            if user_msg.strip() == "":
                st.warning("Please enter a safety query.")
            else:
                msg_lower = user_msg.lower()
                response = ""
                
                if any(x in msg_lower for x in ["upi", "refund", "cashback"]):
                    response = "**UPI Safety Rules**:\n1. UPI PIN is only required to *send/debit* money. It is **NEVER** required to receive a payment or cashback.\n2. Do not enter your UPI PIN on screens prompted by strangers.\n3. Always cross-check account balances directly in your banking app ledger."
                elif any(x in msg_lower for x in ["job", "part time", "task", "youtube"]):
                    response = "**Fake Job scam Advice**:\n1. Legitimate companies never request candidate security deposits, registration fees, or processing charges.\n2. Task commissions for liking videos or rating movies are standard hooks for advance fee fraud.\n3. Only communicate with recruiters through official corporate email domains."
                elif any(x in msg_lower for x in ["qr", "scan"]):
                    response = "**QR Code Safety Instructions**:\n1. QR codes represent payment pathways; scanning QR codes debits money from your account, never credits it.\n2. Verify the merchant name on your UPI screen matches the establishment name before payment confirmation.\n3. Inspect merchant boards for sticker overlays."
                elif any(x in msg_lower for x in ["arrest", "cbi", "police", "customs"]):
                    response = "**Digital Arrest Fraud Prevention**:\n1. Law enforcement authorities in India **never** place citizens under 'Digital Arrest' via Skype, Zoom, or video call.\n2. Do not transfer funds to secure accounts for 'bail' or verification under telephone pressure.\n3. Hang up, block the caller, and register an official report on national portal 1930."
                elif any(x in msg_lower for x in ["otp", "sim", "sms"]):
                    response = "**OTP Security Guidelines**:\n1. Never share One-Time Passwords (OTPs) with banking agents, customer representatives, or service partners.\n2. If your mobile phone network drops out permanently, alert your operator immediately to check for SIM swap attempts.\n3. Banks never call asking you to authorize password updates over the phone."
                elif any(x in msg_lower for x in ["hygiene", "browsing", "safe"]):
                    response = "**Cyber Hygiene Principles**:\n1. Enable Multi-Factor Authentication (MFA) on all messaging, mail, and banking profiles.\n2. Do not click links received from unknown messaging accounts.\n3. Ensure URLs use the secure protocol prefix 'https://' before inputting any credentials."
                else:
                    response = "I am Cyber Saathi, your cybersecurity guidance assistant. You can query me on UPI scams, QR code hacks, fake job tasks, digital arrests, or passwords. Please contact the National Cyber Crime Helpline at 1930 immediately if you have lost money."

                # Log session in SQLite database
                conn = get_db_connection()
                cursor = conn.cursor()
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                cursor.execute("""
                    INSERT INTO chatbot_logs (session_id, timestamp, user_message, bot_response)
                    VALUES (?, ?, ?, ?)
                """, ("default_session", timestamp, user_msg, response))
                conn.commit()
                conn.close()
                
                st.markdown("### 🤖 Cyber Saathi Advice:")
                st.info(response)

        st.markdown("---")
        st.markdown("### 💬 Active Session Audit Logs")
        conn = get_db_connection()
        logs_df = pd.read_sql_query("SELECT timestamp as Date, user_message as User, bot_response as 'Saathi Response' FROM chatbot_logs ORDER BY timestamp DESC LIMIT 5", conn)
        conn.close()
        
        if not logs_df.empty:
            st.dataframe(logs_df, use_container_width=True)

    # ==========================================
    # MODULE 8: CYBER AWARENESS HUB
    # ==========================================
    elif menu_choice == "💡 Cyber Awareness Hub":
        st.subheader("💡 Digital Safety Awareness Hub")
        st.write("Learn how digital scams target Indian citizens and test your safety safety index below.")

        tab_articles, tab_quiz = st.tabs(["📚 Educational Articles", "🏆 Security Quiz & Certificate"])

        with tab_articles:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("""
                ### 💼 Part-Time YouTube Job Scams
                * **The Trap**: Attackers offer Rs. 50-100 per task for liking videos. Once you join their VIP group, they block withdrawals until you make deposit investments.
                * **Prevention**: Never pay money to receive salary or complete tasks.
                
                ### 💳 UPI Refund & GPay Cashback Frauds
                * **The Trap**: Attackers call claiming you won Google Pay cashback. They ask you to scan a QR code and type your UPI PIN to collect.
                * **Prevention**: UPI PIN is only used for payments. You **never** enter PIN to receive money.
                """)
            with col2:
                st.markdown("""
                ### 🚓 Digital Arrest Scams
                * **The Trap**: Scammers call claiming customs officials seized illegal packages in your name and place you under 'digital arrest' via video calls.
                * **Prevention**: Police never execute arrests or demand settlements over video apps.
                
                ### 🔑 OTP & SIM Swap Scams
                * **The Trap**: Attackers ask for OTPs to confirm KYC details, bypassing account security parameters.
                * **Prevention**: Never share banking codes or verification SMS numbers with anyone.
                """)

        with tab_quiz:
            st.markdown("### 🏆 National Cyber Security Challenge")
            st.write("Complete the security quiz with a score of 80% (4/5) or above to unlock your printable Certificate of Cyber Safety Awareness.")
            
            quiz_user = st.text_input("Enter your Full Name for Certificate printing:", placeholder="Your Name")
            
            q1 = st.radio("Q1. You receive a text stating your banking login credentials expired, with a link to login. What is the correct response?",
                          ["Click and update details", "Ignore and contact bank via official number", "Forward link to friends"])
            
            q2 = st.radio("Q2. When is a UPI PIN required?",
                          ["Only when sending/paying money", "Only when receiving money", "To check phone battery status"])
            
            q3 = st.radio("Q3. A caller claiming to be a CBI officer places you under 'Digital Arrest' over Skype. What should you do?",
                          ["Pay security deposit immediately", "Disconnect call and report to 1930 helpline", "Follow instructions silently"])
            
            q4 = st.radio("Q4. What does 'http://' (instead of secure 'https://') indicate on a payment gateway page?",
                          ["The page is secure", "The page is unencrypted and insecure", "The site is official government portal"])
            
            q5 = st.radio("Q5. A WhatsApp code says 'Scan to receive Rs 1000 cashback'. What occurs if you scan and enter your UPI PIN?",
                          ["You receive Rs 1000 cashback", "Money is debited from your account", "Nothing occurs"])

            if st.button("Submit Quiz Answers"):
                if quiz_user.strip() == "":
                    st.warning("Please supply your name to take the quiz and generate a certificate.")
                else:
                    score = 0
                    if q1 == "Ignore and contact bank via official number": score += 1
                    if q2 == "Only when sending/paying money": score += 1
                    if q3 == "Disconnect call and report to 1930 helpline": score += 1
                    if q4 == "The page is unencrypted and insecure": score += 1
                    if q5 == "Money is debited from your account": score += 1
                    
                    # Store score in DB
                    conn = get_db_connection()
                    cursor = conn.cursor()
                    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    cursor.execute("""
                        INSERT INTO quiz_scores (username, score, total, timestamp) VALUES (?, ?, ?, ?)
                    """, (quiz_user, score, 5, timestamp))
                    conn.commit()
                    conn.close()
                    
                    st.success(f"Quiz completed! Score: **{score}/5** ({int(score/5*100)}%)")
                    
                    if score >= 4:
                        st.balloons()
                        st.success("Congratulations! You qualified for the Certificate of Cyber Safety Awareness.")
                        
                        cert_bytes, mime_type, file_ext = generate_quiz_certificate(quiz_user, score, 5)
                        
                        st.download_button(
                            label=f"📥 Download Completion Certificate ({file_ext.upper()})",
                            data=cert_bytes,
                            file_name=f"cyber_saathi_certificate_{quiz_user.replace(' ', '_')}.{file_ext}",
                            mime=mime_type
                        )
                    else:
                        st.error("Score is below 80%. Review safety guides above and re-try.")

            st.markdown("---")
            st.markdown("### 🏆 Platform Leaderboard")
            conn = get_db_connection()
            leaderboard_df = pd.read_sql_query("SELECT username as Username, score as Score, total as 'Total Questions', timestamp as Date FROM quiz_scores ORDER BY score DESC, timestamp DESC LIMIT 5", conn)
            conn.close()
            
            if not leaderboard_df.empty:
                st.table(leaderboard_df)

    # ==========================================
    # MODULE 9: THREAT ANALYTICS
    # ==========================================
    elif menu_choice == "📊 Threat Analytics":
        st.subheader("📊 Threat Analytics & Trend Dashboards")
        
        conn = get_db_connection()
        logs_count = pd.read_sql_query("SELECT COUNT(*) FROM threat_logs", conn).iloc[0, 0]
        conn.close()
        
        if logs_count == 0:
            st.info("No threat logs recorded in the SQLite database yet.")
        else:
            conn = get_db_connection()
            df_hist = pd.read_sql_query("SELECT timestamp as Date, threat_type as Category, risk_score as 'Risk Score', threat_level as 'Threat Level' FROM threat_logs", conn)
            conn.close()
            
            col_kpi1, col_kpi2, col_kpi3 = st.columns(3)
            with col_kpi1:
                st.metric("Total Logged Threats", len(df_hist))
            with col_kpi2:
                st.metric("Mean System Risk Score", f"{round(df_hist['Risk Score'].mean(), 1)}%")
            with col_kpi3:
                st.metric("Critical Alerts Flagged", len(df_hist[df_hist['Risk Score'] >= 90.0]))

            col_ch1, col_ch2 = st.columns(2)
            with col_ch1:
                st.markdown("#### Threat Severity Distribution")
                fig_pie = px.pie(
                    df_hist, 
                    names='Threat Level', 
                    color='Threat Level',
                    color_discrete_map={
                        'Safe': '#22c55e',
                        'Low Risk': '#3b82f6',
                        'Medium Risk': '#f59e0b',
                        'High Risk': '#f97316',
                        'Critical': '#ef4444'
                    }
                )
                fig_pie.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font={'color': "#e2e8f0"})
                st.plotly_chart(fig_pie, use_container_width=True)
                
            with col_ch2:
                st.markdown("#### Chronological Threat Trend")
                df_hist['Date'] = pd.to_datetime(df_hist['Date'])
                df_trend = df_hist.groupby(df_hist['Date'].dt.date)['Risk Score'].mean().reset_index()
                
                fig_line = px.line(df_trend, x='Date', y='Risk Score', markers=True)
                fig_line.update_traces(line_color='#5b8dff')
                fig_line.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', 
                    plot_bgcolor='rgba(0,0,0,0)', 
                    font={'color': "#e2e8f0"},
                    xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                    yaxis=dict(gridcolor='rgba(255,255,255,0.05)')
                )
                st.plotly_chart(fig_line, use_container_width=True)

            st.markdown("### 📋 Platform threat Log ledger")
            st.dataframe(df_hist, use_container_width=True)

    # ==========================================
    # MODULE 10: COMMUNITY INTELLIGENCE
    # ==========================================
    elif menu_choice == "🤝 Community Intelligence":
        st.subheader("🤝 Community Threat Intelligence Ledger")
        st.write("Explore spatial categories and categories of scams reported by active citizens and volunteers.")
        
        conn = get_db_connection()
        rep_count = pd.read_sql_query("SELECT COUNT(*) FROM complaints", conn).iloc[0, 0]
        conn.close()
        
        if rep_count == 0:
            st.info("No complaint reports logged in the database yet.")
        else:
            conn = get_db_connection()
            df_rep = pd.read_sql_query("SELECT case_id as ID, citizen_name as Citizen, incident_category as Category, description as Details, timestamp as Date, status as Status, 'Other' as Location FROM complaints", conn)
            df_locs = pd.read_sql_query("SELECT location as Location, threat_type as Category FROM threat_logs", conn)
            conn.close()
            
            col_ch1, col_ch2 = st.columns(2)
            with col_ch1:
                st.markdown("#### Reported Scams Categories")
                fig_bar = px.bar(
                    df_rep['Category'].value_counts().reset_index(),
                    x='Category',
                    y='count',
                    labels={'Category': 'Category', 'count': 'Reports Count'},
                    color_discrete_sequence=['#5b8dff']
                )
                fig_bar.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', 
                    plot_bgcolor='rgba(0,0,0,0)', 
                    font={'color': "#e2e8f0"},
                    xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                    yaxis=dict(gridcolor='rgba(255,255,255,0.05)')
                )
                st.plotly_chart(fig_bar, use_container_width=True)
                
            with col_ch2:
                st.markdown("#### Incident Geographical Distribution")
                fig_loc = px.pie(
                    df_locs,
                    names='Location',
                    hole=0.4,
                    color_discrete_sequence=px.colors.sequential.Blues  
                )
                fig_loc.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font={'color': "#e2e8f0"})
                st.plotly_chart(fig_loc, use_container_width=True)

            st.markdown("### 📋 National Reports Database (Exportable)")
            st.dataframe(df_rep, use_container_width=True)
            
            csv_data = df_rep.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Export Ledger Data as CSV",
                data=csv_data,
                file_name=f"cyber_saathi_community_intel_{datetime.datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )

    # ==========================================
    # MODULE 11: MODEL MANAGER
    # ==========================================
    elif menu_choice == "⚙️ Model Manager":
        st.subheader("⚙️ Model Pipeline Operations & Retraining")
        st.write("Manage active machine learning columns, pipeline transforms, and fit classifier parameters.")
        
        st.markdown("### Current Active Model Metadata")
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.info(f"**Pipeline Model Type**: `RandomForestClassifier` (100 estimators)")
            st.info(f"**Default Base Set Accuracy**: `{st.session_state['last_train_accuracy']*100:.1f}%`")
        with col_m2:
            st.info("**Feature Matrix Dimensions**: `TF-IDF Matrix (1000 max words) + 7 Numeric Features`")
            st.info("**Heuristic Rules Layer**: `Hybrid Classifier Weights Combined`")

        st.markdown("---")
        st.markdown("### Custom Training Interface")
        st.write("Upload a CSV file containing training dataset with two columns: **`email_body`** and **`label`**.")

        uploaded_file = st.file_uploader("Upload CSV Dataset for Model Retraining:", type=["csv"])
        if uploaded_file is not None:
            try:
                df_upload = pd.read_csv(uploaded_file)
                st.success("File uploaded successfully!")
                
                if 'email_body' in df_upload.columns and 'label' in df_upload.columns:
                    st.write("#### Uploaded Data Sample:")
                    st.dataframe(df_upload.head(3), use_container_width=True)
                    
                    if st.button("Train Active Model Pipeline"):
                        with st.spinner("Train active model pipeline..."):
                            st.session_state['model'] = train_model(df_upload)
                            st.success("Model pipeline retrained successfully!")
                            st.balloons()
                            st.write(f"New Model Pipeline Accuracy: **{st.session_state['last_train_accuracy']*100:.1f}%**")
                else:
                    st.error("Error: CSV does not match schema requirements.")
            except Exception as e:
                st.error(f"Error parsing dataset file: {str(e)}")
                
        st.markdown("---")
        st.markdown("### Reset Model Pipeline")
        st.write("Reset classifier to base weights trained on standard datasets.")
        if st.button("Reset to Factory Default Pipeline"):
            try:
                if os.path.exists('phishing_model.pkl'):
                    os.remove('phishing_model.pkl')
                st.session_state['model'] = load_or_init_model()
                st.session_state['last_train_accuracy'] = 0.94
                st.success("Active pipeline weights reset to factory default!")
                st.rerun()
            except Exception as e:
                st.error(f"Error resetting pipeline weights: {str(e)}")

    # ==========================================
    # PLATFORM FOOTER
    # ==========================================
    st.markdown("""
    <div style="margin-top: 40px; padding: 24px 28px; border-radius: 14px;
                background: linear-gradient(135deg, rgba(91,141,255,0.06), rgba(34,211,238,0.04));
                border: 1px solid rgba(148,163,184,0.12); text-align: center;">
        <div style="display:flex; align-items:center; justify-content:center; gap: 28px; flex-wrap: wrap; margin-bottom: 12px;">
            <span style="font-size: 0.86rem; color:#f1f5f9; font-weight: 600;">
                🚨 National Cyber Crime Helpline&nbsp;
                <span style="color:#5b8dff; font-weight:800;">1930</span>
            </span>
            <span style="color:#334155;">|</span>
            <span style="font-size: 0.86rem; color:#f1f5f9; font-weight: 600;">
                🌐 <a href="https://cybercrime.gov.in" target="_blank" style="color: #5b8dff; text-decoration:none;">cybercrime.gov.in</a>
            </span>
        </div>
        <p style="color: #64748b; font-size: 0.78rem; margin: 0; letter-spacing: 0.01em;">
            🛡️ Cyber Saathi platform uses hybrid heuristic rulesets and Random Forest ML models to analyze digital threats. Do not share secure PINs or OTPs.
        </p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == '__main__':
    main()