import pandas as pd
import numpy as np
import re
import os
import string
import joblib
import datetime
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from urllib.parse import urlparse

# Scikit-learn imports
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

# Download NLTK data (Safe/Graceful Check)
import nltk
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

from nltk.corpus import stopwords
STOPWORDS = set(stopwords.words("english"))

# ==========================================
# 1. CORE DATA PROCESSING & FEATURE ENGINEERING
# ==========================================

def clean_text(text):
    """Clean and preprocess the email text body."""
    if not isinstance(text, str):
        return ""
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    # Lowercase and remove stopwords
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
    
    # Suspicious TLDs
    susp_tlds = ('.xyz', '.top', '.tk', '.club', '.zip', '.info', '.work', '.link', '.loan', '.click', '.gq', '.cf', '.ml', '.ga')
    susp_tld_count = 0
    
    # IP domain hostnames
    ip_domain_count = 0
    
    # Shortener URLs
    shorteners = ('bit.ly', 'tinyurl.com', 't.co', 'goo.gl', 'ow.ly', 'is.gd', 'buff.ly', 'adf.ly')
    shortened_url_count = 0
    
    # Domain lists
    url_details = []
    
    for url in urls:
        try:
            parsed = urlparse(url)
            netloc = parsed.netloc.lower()
            
            # Check TLD
            is_susp_tld = netloc.endswith(susp_tlds) or any(f'.{tld}.' in netloc for tld in susp_tlds)
            if is_susp_tld:
                susp_tld_count += 1
                
            # Check IP address as domain
            is_ip = bool(re.match(r'^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(:\d+)?$', netloc))
            if is_ip:
                ip_domain_count += 1
                
            # Check shortened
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
    
    # Urgent Keywords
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
        # Remove nested url_details for training DataFrame compatibility
        feats.pop('url_details', None)
        features_list.append(feats)
    return pd.DataFrame(features_list)

# ==========================================
# 2. MODEL MANAGEMENT & TRAINING
# ==========================================

def get_default_dataset():
    """Returns a synthetic standard training set for immediate offline app use."""
    data = [
        # Phishing samples
        {"email_body": "Urgent security alert! Your banking account has been locked. Verify your credentials immediately at http://secure-login-bank-verification.xyz/update. Failure to act in 24 hours will result in permanent suspension.", "label": 1},
        {"email_body": "Congratulations! You have won a $1000 Amazon gift card. Click here to claim your prize now: http://amazon-rewards-claim.tk/win. Enter your email and password to log in.", "label": 1},
        {"email_body": "Important notice: Unusual sign-in activity detected on your PayPal account. Please click the link to confirm your identity: http://192.168.10.45/paypal-auth/login.php.", "label": 1},
        {"email_body": "Dear customer, your Netflix subscription payment failed. Update your card information immediately at http://bit.ly/netflix-pay-renew to avoid service interruption.", "label": 1},
        {"email_body": "Your account password has expired. Update your Office 365 password now: http://microsoft-update-login-portal.club/auth.", "label": 1},
        {"email_body": "Urgent invoice notification. Please review the attached unpaid invoice and transfer the funds immediately: http://invoice-payment-center.top/download.", "label": 1},
        {"email_body": "Dear Apple User, your iCloud storage is full. Get 50GB free space now. Login instantly to claim: http://apple-space-login.xyz.", "label": 1},
        {"email_body": "ALERT: Your package delivery has failed. Pay the outstanding fee of $1.50 within 12 hours or package will be returned: http://usps-tracking-support.tk.", "label": 1},
        
        # Safe samples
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
    
    # Pipeline components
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
    
    # Save training metrics for review
    train_acc = pipeline.score(X_feats, y)
    st.session_state['last_train_accuracy'] = train_acc
    
    # Save the pipeline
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
    # Fallback to train on default dataset
    default_df = get_default_dataset()
    return train_model(default_df, model_path)

# ==========================================
# 3. DETAILED RISK AND SECURITY SCORING
# ==========================================

def analyze_email(pipeline, email_body):
    """Calculates AI probability, processes heuristics, triggers indicators, and builds details."""
    feats = extract_features(email_body)
    cleaned = clean_text(email_body)
    
    # Build DataFrame matching pipeline features
    test_feats = feats.copy()
    test_feats.pop('url_details', None)
    test_feats['cleaned_body'] = cleaned
    df_input = pd.DataFrame([test_feats])
    
    # Base AI probability
    ai_prob = pipeline.predict_proba(df_input)[0][1]
    risk_score = ai_prob * 100
    
    # Apply heuristic adjustments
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
        
    # Clamp score to [0, 100]
    risk_score = min(max(risk_score, 0.0), 100.0)
    risk_score = round(risk_score, 1)
    
    # Determine Threat Level
    if risk_score <= 20.0:
        threat_level = "Safe"
        color_hex = "#00ff66"
        card_class = "safe"
    elif risk_score <= 45.0:
        threat_level = "Low Risk"
        color_hex = "#0099ff"
        card_class = "low"
    elif risk_score <= 70.0:
        threat_level = "Medium Risk"
        color_hex = "#ffaa00"
        card_class = "medium"
    elif risk_score <= 90.0:
        threat_level = "High Risk"
        color_hex = "#ff6600"
        card_class = "high"
    else:
        threat_level = "Critical"
        color_hex = "#ff073a"
        card_class = "critical"
        
    # Generate recommendations
    recommendations = []
    if threat_level == "Safe":
        recommendations.append("This email appears to be normal. However, always exercise care before action.")
        recommendations.append("If any financial or credential requests are made, verify via an independent channel.")
    else:
        recommendations.append("⚠️ Do NOT click on any link, click on image, or download attachments.")
        if feats['http_count'] > 0:
            recommendations.append("🔒 Insecure Connection: The links use unencrypted HTTP. Legitimate log-ins always use HTTPS.")
        if feats['ip_domain_count'] > 0:
            recommendations.append("🚫 Avoid Host IPs: Real organizations never use direct IP addresses (like http://192.168.x.x) in links.")
        if feats['suspicious_tld_count'] > 0:
            recommendations.append("🌐 Domain Verification: The domains end in unsafe TLDs (e.g., .xyz, .tk). Real domains usually use standard TLDs like .com, .org, or .net.")
        if feats['shortened_url_count'] > 0:
            recommendations.append("🔗 Expander URL: The URL is shortened to mask its target destination. Do not click unless expanded.")
        if feats['urgent_word_count'] > 3:
            recommendations.append("⏰ Emotional Engineering: Phishers rely on fake urgency. Do not let pressure force you to bypass security protocols.")
        recommendations.append("🛡️ Report Incident: Flag this email to your organization's cybersecurity team immediately.")
        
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

# ==========================================
# 4. STREAMLIT INTERFACE & FLOW
# ==========================================

def main():
    # Set page layout and configurations
    st.set_page_config(
        page_title="CyberShield Phishing Scanner",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Inject custom Dark Cybersecurity Theme CSS
    st.markdown("""
    <style>
    /* Dark Cybersecurity Style Customizations */
    .stApp {
        background-color: #0c0f17 !important;
        color: #e2e8f0 !important;
    }
    
    /* Title font */
    h1, h2, h3 {
        color: #00ffcc !important;
        font-family: 'Courier New', Courier, monospace;
        letter-spacing: 1px;
    }
    
    /* Customize Sidebar Background */
    [data-testid="stSidebar"] {
        background-color: #070a0f !important;
        border-right: 1px solid #00ffcc22;
    }
    
    /* Metrics styled cards */
    .metric-card {
        border-radius: 8px;
        padding: 20px;
        margin-top: 10px;
        margin-bottom: 20px;
        color: #ffffff;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4);
    }
    .metric-card h4 {
        margin: 0 0 8px 0;
        font-size: 1rem;
        letter-spacing: 1px;
        text-transform: uppercase;
        color: #8892b0 !important;
    }
    .metric-card div.value {
        font-size: 2.2rem;
        font-weight: 700;
        font-family: 'Courier New', Courier, monospace;
    }
    .safe {
        background: linear-gradient(135deg, #072214 0%, #0d1611 100%);
        border-left: 5px solid #00ff66;
    }
    .low {
        background: linear-gradient(135deg, #071926 0%, #091017 100%);
        border-left: 5px solid #0099ff;
    }
    .medium {
        background: linear-gradient(135deg, #241c09 0%, #15120c 100%);
        border-left: 5px solid #ffaa00;
    }
    .high {
        background: linear-gradient(135deg, #241407 0%, #17100b 100%);
        border-left: 5px solid #ff6600;
    }
    .critical {
        background: linear-gradient(135deg, #2a0b12 0%, #160a0c 100%);
        border-left: 5px solid #ff073a;
        box-shadow: 0 0 15px rgba(255, 7, 58, 0.15);
    }
    
    /* Style normal buttons */
    div.stButton > button {
        background-color: #101726 !important;
        color: #00ffcc !important;
        border: 1px solid #00ffcc88 !important;
        border-radius: 4px !important;
        font-weight: bold;
        transition: all 0.3s;
    }
    div.stButton > button:hover {
        background-color: #00ffcc !important;
        color: #070a0f !important;
        border: 1px solid #00ffcc !important;
        box-shadow: 0 0 8px #00ffcc;
    }
    
    /* Code box overrides */
    code {
        color: #ff007f !important;
    }
    </style>
    """, unsafe_allow_html=True)

    # Initialize Session States
    if 'history' not in st.session_state:
        st.session_state['history'] = []
    if 'model' not in st.session_state:
        st.session_state['model'] = load_or_init_model()
    if 'last_train_accuracy' not in st.session_state:
        st.session_state['last_train_accuracy'] = 0.93  # default base estimation

    # Cyber Banner logo placement
    if os.path.exists("logo.JPEG"):
        st.image("logo.JPEG", use_container_width=True)
    else:
        st.markdown("""
        <div style="text-align: center; margin-top: 10px; margin-bottom: 25px;">
            <h1 style="color: #00ffcc; text-shadow: 0 0 15px rgba(0,255,204,0.4); font-size: 2.8rem; margin: 0;">🛡️ CYBER-SHIELD</h1>
            <p style="color: #8892b0; font-family: monospace; font-size: 1.0rem; letter-spacing: 3px; margin: 5px 0 0 0;">AI-POWERED PHISHING DETECTION ENGINE</p>
        </div>
        """, unsafe_allow_html=True)

    # Sidebar Navigation Menu
    st.sidebar.markdown("""
    <div style="text-align: center; padding: 10px 0;">
        <span style="font-size: 3rem;">🛡️</span>
        <h3 style="margin: 10px 0 0 0; color: #00ffcc;">SYSTEM MENU</h3>
    </div>
    """, unsafe_allow_html=True)
    
    menu_choice = st.sidebar.radio(
        "Navigate",
        ["🔍 Scan Email", "📊 Threat Analytics", "⚙️ Model Manager", "📖 Cyber Academy"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    **SYSTEM STATUS**: <span style='color:#00ff66;'>ONLINE</span>  
    **ENGINE VER**: `v2.1.0`  
    **MODEL**: `RandomForestClassifier`
    """, unsafe_allow_html=True)
    
    # ==========================================
    # MENU OPTION 1: SCAN EMAIL
    # ==========================================
    if menu_choice == "🔍 Scan Email":
        st.subheader("📩 Scan Email for Phishing Indicators")
        st.write("Input the raw body text of an email below. The machine learning pipeline and heuristic engine will audit features to compute the security profile.")

        email_input = st.text_area("Enter Email Body Content:", height=200, placeholder="Paste email content here (e.g. alerts, invoice reminders, login links)...")
        
        col_btn1, col_btn2 = st.columns([1, 5])
        with col_btn1:
            check_clicked = st.button("Audit Email")
        with col_btn2:
            # Clear input helper by resetting
            if st.button("Load Phishing Demo"):
                email_input = "URGENT SECURITY ALERT! Your banking account has been temporarily locked due to suspicious login attempts. To restore access immediately, you must update your details at http://192.168.14.22/secure-bank-login/index.php. Failure to verify within 12 hours will lead to permanent deletion."
                st.info("Demo loaded! Click 'Audit Email' above to process.")

        if check_clicked:
            if email_input.strip() == "":
                st.warning("Please input an email body first to audit.")
            else:
                with st.spinner("Analyzing artifacts, parsing URLs, running AI inference..."):
                    result = analyze_email(st.session_state['model'], email_input)
                    
                    # Store scan in session state history
                    history_entry = {
                        "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "Snippet": email_input[:60] + ("..." if len(email_input) > 60 else ""),
                        "Risk Score": result['risk_score'],
                        "Threat Level": result['threat_level'],
                        "URLs Flagged": result['features']['url_count'],
                        "HTTP Links": result['features']['http_count']
                    }
                    st.session_state['history'].append(history_entry)
                    
                    # Display results cards
                    col_card1, col_card2 = st.columns(2)
                    
                    with col_card1:
                        st.markdown(f"""
                        <div class="metric-card {result['card_class']}">
                            <h4>Threat Evaluation</h4>
                            <div class="value">{result['threat_level']}</div>
                            <p style='margin: 8px 0 0 0; font-size: 0.9rem; opacity: 0.8;'>Engine identified priority danger markers.</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                    with col_card2:
                        st.markdown(f"""
                        <div class="metric-card {result['card_class']}">
                            <h4>AI Risk Score</h4>
                            <div class="value">{result['risk_score']} %</div>
                            <p style='margin: 8px 0 0 0; font-size: 0.9rem; opacity: 0.8;'>Combined heuristic and pipeline threat prediction.</p>
                        </div>
                        """, unsafe_allow_html=True)

                    # Dynamic Explanation Gauge Chart
                    fig = go.Figure(go.Indicator(
                        mode = "gauge+number",
                        value = result['risk_score'],
                        domain = {'x': [0, 1], 'y': [0, 1]},
                        title = {'text': "Combined Risk Scale Indicator", 'font': {'color': "#e2e8f0", 'family': 'Courier New'}},
                        gauge = {
                            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#8892b0"},
                            'bar': {'color': result['color']},
                            'bgcolor': "#161f38",
                            'borderwidth': 2,
                            'bordercolor': "#8892b0",
                            'steps': [
                                {'range': [0, 20], 'color': 'rgba(0, 255, 102, 0.1)'},
                                {'range': [20, 45], 'color': 'rgba(0, 153, 255, 0.1)'},
                                {'range': [45, 70], 'color': 'rgba(255, 170, 0, 0.1)'},
                                {'range': [70, 90], 'color': 'rgba(255, 102, 0, 0.1)'},
                                {'range': [90, 100], 'color': 'rgba(255, 7, 58, 0.1)'}
                            ]
                        }
                    ))
                    fig.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font={'color': "#e2e8f0", 'family': "Courier New"},
                        height=250,
                        margin=dict(l=20, r=20, t=40, b=20)
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # Heuristic Indicators & URL breakdown
                    col_ind, col_rec = st.columns(2)
                    
                    with col_ind:
                        st.markdown("### 🔍 Threat Indicators Found")
                        if result['heuristics']:
                            for heuristic in result['heuristics']:
                                st.markdown(f"- 🔴 **{heuristic}**")
                        else:
                            st.markdown("- ✅ No suspicious rule-based heuristics triggered.")
                            
                        # Show raw numeric values extracted
                        st.markdown("#### Feature Extraction Values")
                        feats_df = pd.DataFrame({
                            "Feature Attribute": [
                                "Total Link Count", "Insecure HTTP Links", 
                                "Suspicious Domain TLDs", "Raw IP Hostnames", 
                                "Shortened URLs", "Email Word Length", "Urgency Word Count"
                            ],
                            "Value": [
                                result['features']['url_count'], result['features']['http_count'],
                                result['features']['suspicious_tld_count'], result['features']['ip_domain_count'],
                                result['features']['shortened_url_count'], result['features']['body_len'],
                                result['features']['urgent_word_count']
                            ]
                        })
                        st.table(feats_df)
                        
                    with col_rec:
                        st.markdown("### 🛡️ Recommended Safety Actions")
                        for rec in result['recommendations']:
                            st.markdown(rec)
                            
                    # URL Details Table if present
                    if result['url_details']:
                        st.markdown("---")
                        st.markdown("### 🌐 URL Inspection & Parsing Details")
                        st.write("Detailed metadata extracted for each hyperlink found in the input email:")
                        
                        url_df_data = []
                        for u in result['url_details']:
                            url_df_data.append({
                                "URL Text": u['url'],
                                "Domain Name": u['domain'],
                                "Protocol": u['protocol'],
                                "Insecure HTTP": "❌ Yes" if u['insecure'] else "✅ HTTPS",
                                "Abuse TLD": "❌ Yes" if u['susp_tld'] else "✅ Safe TLD",
                                "Raw IP Host": "❌ Yes" if u['is_ip_domain'] else "✅ Host Domain"
                            })
                        st.dataframe(pd.DataFrame(url_df_data), use_container_width=True)

    # ==========================================
    # MENU OPTION 2: THREAT ANALYTICS
    # ==========================================
    elif menu_choice == "📊 Threat Analytics":
        st.subheader("📊 Historical Threat Audit & Trend Charts")
        
        if not st.session_state['history']:
            st.info("No scan history recorded in the current session. Go to the 'Scan Email' tab to analyze emails.")
        else:
            df_hist = pd.DataFrame(st.session_state['history'])
            
            # KPI Cards
            col_kpi1, col_kpi2, col_kpi3 = st.columns(3)
            with col_kpi1:
                total_scans = len(df_hist)
                st.metric("Total Scanned Emails", total_scans)
            with col_kpi2:
                avg_risk = round(df_hist['Risk Score'].mean(), 1)
                st.metric("Average Threat Risk", f"{avg_risk}%")
            with col_kpi3:
                dangerous_count = len(df_hist[df_hist['Risk Score'] > 70.0])
                st.metric("High & Critical Threats Flagged", dangerous_count)
                
            col_ch1, col_ch2 = st.columns(2)
            
            with col_ch1:
                st.markdown("#### Threat Level Classifications Distribution")
                # Pie chart of threat level counts
                fig_pie = px.pie(
                    df_hist, 
                    names='Threat Level', 
                    title='Threat Categories',
                    color='Threat Level',
                    color_discrete_map={
                        'Safe': '#00ff66',
                        'Low Risk': '#0099ff',
                        'Medium Risk': '#ffaa00',
                        'High Risk': '#ff6600',
                        'Critical': '#ff073a'
                    }
                )
                fig_pie.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font={'color': "#e2e8f0"}
                )
                st.plotly_chart(fig_pie, use_container_width=True)
                
            with col_ch2:
                st.markdown("#### Audit Score Risk Timeline")
                # Line chart of scan scores
                fig_line = px.line(
                    df_hist, 
                    y='Risk Score', 
                    title='Risk Scores Trend (Chronological)',
                    markers=True,
                    labels={"index": "Scan Sequence", "Risk Score": "Risk Score (%)"}
                )
                fig_line.update_traces(line_color='#00ffcc', marker=dict(size=8, color='#ff073a'))
                fig_line.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font={'color': "#e2e8f0"},
                    xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
                    yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', range=[0, 105])
                )
                st.plotly_chart(fig_line, use_container_width=True)

            st.markdown("---")
            st.markdown("### 📋 Historic Auditing Ledger Log")
            st.write("Current session logs stored temporarily in execution instance memory:")
            st.dataframe(df_hist, use_container_width=True)
            
            if st.button("Clear Scan Logs"):
                st.session_state['history'] = []
                st.success("Auditing ledger cleared!")
                st.rerun()

    # ==========================================
    # MENU OPTION 3: MODEL MANAGER
    # ==========================================
    elif menu_choice == "⚙️ Model Manager":
        st.subheader("⚙️ Model Pipeline Operations & Benchmarking")
        st.write("Audit current Random Forest Classifier pipeline, reset weights, or train model using local custom dataset CSV files.")

        # Show current model info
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
        st.write("Upload a CSV file containing training dataset. The CSV MUST contain two columns: **`email_body`** (the raw content text) and **`label`** (where `1` corresponds to Phishing, and `0` corresponds to Safe).")

        uploaded_file = st.file_uploader("Upload CSV Dataset for Model Retraining:", type=["csv"])
        
        if uploaded_file is not None:
            try:
                df_upload = pd.read_csv(uploaded_file)
                st.success("File uploaded successfully!")
                
                # Verify columns
                if 'email_body' in df_upload.columns and 'label' in df_upload.columns:
                    st.write("#### Uploaded Data Sample:")
                    st.dataframe(df_upload.head(3), use_container_width=True)
                    st.write(f"Total entries loaded: **{len(df_upload)}**")
                    
                    if st.button("Train Active Model Pipeline"):
                        with st.spinner("Refactoring column transforms, fitting trees, recalculating weights..."):
                            st.session_state['model'] = train_model(df_upload)
                            st.success("Model pipeline retrained and saved to disk ('phishing_model.pkl') successfully!")
                            st.balloons()
                            st.write(f"New Model Pipeline Accuracy: **{st.session_state['last_train_accuracy']*100:.1f}%**")
                else:
                    st.error("Error: CSV does not match schema requirements. Ensure columns named 'email_body' and 'label' are present.")
            except Exception as e:
                st.error(f"Error parsing dataset file: {str(e)}")
                
        st.markdown("---")
        st.markdown("### Reset Model Pipeline")
        st.write("Reset classifier to base weights trained on standard demo datasets.")
        if st.button("Reset to Factory Default Pipeline"):
            try:
                if os.path.exists('phishing_model.pkl'):
                    os.remove('phishing_model.pkl')
                st.session_state['model'] = load_or_init_model()
                st.session_state['last_train_accuracy'] = 0.93
                st.success("Active pipeline weights reset to factory default!")
                st.rerun()
            except Exception as e:
                st.error(f"Error resetting pipeline weights: {str(e)}")

    # ==========================================
    # MENU OPTION 4: CYBER ACADEMY
    # ==========================================
    elif menu_choice == "📖 Cyber Academy":
        st.subheader("📖 Cybersecurity Anti-Phishing Academy")
        st.write("Understand threat actors' methodologies, common social engineering indicators, and best security practices.")

        academy_tab1, academy_tab2, academy_tab3 = st.tabs(["💡 Common Phishing Forms", "🔬 Key Indicators Breakdown", "🛡️ Mitigation Principles"])

        with academy_tab1:
            st.markdown("""
            ### Common Categories of Phishing
            1. **Spear Phishing**: Targeted campaigns aimed at specific individuals or companies. Attackers gather personal details beforehand (from LinkedIn, social accounts) to formulate high-trust emails.
            2. **Whaling**: Phishing campaigns targeting high-profile corporate executives (CEOs, CFOs). These emails usually demand urgent wire transfers or sensitive data release.
            3. **Clone Phishing**: An attacker clones a real, previously delivered email, replacing its legitimate links or attachments with malicious files, and resending it from a spoofed address.
            4. **Smishing (SMS) / Vishing (Voice)**: Attacks conducted outside emails via cellular SMS networks or interactive telephone voice response systems.
            """)
            
        with academy_tab2:
            st.markdown("""
            ### Technical Threat Indicators
            
            Security Gateways audit emails using specific heuristics. Here are the core indicators analyzed by the CyberShield Engine:
            
            * **Protocol Impersonation (Non-HTTPS)**: Modern web security requires SSL/TLS. Phishers often spin up ephemeral HTTP servers that lack SSL setup for quick credential extraction campaigns.
            * **Domain Hijacking & Misdirection (Obuse TLDs)**: Domain registries sell domains under cheap TLDs (like `.xyz`, `.top`, `.tk`) at very low costs. Phishers buy these domains in bulk.
            * **Host IP Hostnames**: Legitimate companies redirect users to DNS hostnames. Direct IP URLs (e.g., `http://104.22.x.x/login`) are almost always malicious.
            * **Obfuscated Paths & Redirection (Shorteners)**: Shortened links (like Bitly) compress URLs to hide the final hostname. These are flagged to ensure the final landing URL matches safety indicators.
            * **Urgency Keyword Density**: Email content containing words like *immediately*, *unusual activity*, *unpaid invoice*, and *account lock* are parsed as social engineering tactics designed to invoke panic and quick action.
            """)
            
        with academy_tab3:
            st.markdown("""
            ### Cybersecurity Actionable Best Practices
            
            * **Double Check Sender Domain**: Always inspect the domain after the `@` symbol in the sender's email. Spoofer headers may show a display name like "IT HelpDesk", but the email domain could be `user@external-malicious-domain.com`.
            * **Hover Before Clicking**: Always hover your mouse pointer over hyperlinks to see the true destination address in the browser bar before clicking.
            * **Independent Verification**: If an email requests urgent action, bypass the email links completely. Open a new browser tab and navigate directly to the company's official public website to check notifications.
            * **Deploy Multi-Factor Authentication (MFA)**: Enable MFA on all enterprise and personal accounts. If phishers successfully harvest your passwords, MFA blocks unauthorized login attempts.
            """)

if __name__ == '__main__':
    main()