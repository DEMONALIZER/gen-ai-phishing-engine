import math
import joblib
import os
import whois
import dns.resolver
import numpy as np
import tensorflow as tf
import csv

from urllib.parse import urlparse
from datetime import datetime
from tensorflow.keras.preprocessing.sequence import pad_sequences

from .feature_engineering import extract_features
from intelligence.whitelist import is_trusted


# =========================
# LOAD MODELS
# =========================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ML_MODEL_PATH = os.path.join(BASE_DIR, "ultra_research_model.pkl")
DL_MODEL_PATH = os.path.join(BASE_DIR, "deep_url_model.h5")
TOKENIZER_PATH = os.path.join(BASE_DIR, "deep_tokenizer.pkl")
TOP_1M_PATH = os.path.join(BASE_DIR, "data/top-1m.csv")

ml_model = joblib.load(ML_MODEL_PATH)
dl_model = tf.keras.models.load_model(DL_MODEL_PATH)
tokenizer = joblib.load(TOKENIZER_PATH)

MAX_LEN = 200
TEMPERATURE = 1.5


# =========================
# LOAD SAFE DOMAINS
# =========================

SAFE_DOMAINS = set()

if os.path.exists(TOP_1M_PATH):
    with open(TOP_1M_PATH, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) > 1:
                SAFE_DOMAINS.add(row[1].strip().lower())


# =========================
# UTILITY FUNCTIONS
# =========================

def entropy(s):
    if len(s) == 0:
        return 0
    prob = [float(s.count(c)) / len(s) for c in dict.fromkeys(list(s))]
    return -sum([p * math.log2(p) for p in prob])


def get_domain_age(domain):
    try:
        w = whois.whois(domain)
        creation_date = w.creation_date
        if isinstance(creation_date, list):
            creation_date = creation_date[0]
        if creation_date is None:
            return None
        return (datetime.now() - creation_date).days
    except:
        return None


def dns_check(domain):
    try:
        dns.resolver.resolve(domain, "A")
        return 0, "Valid"
    except:
        return 0.2, "DNS Resolution Failed"


def domain_reputation_score(domain):
    score = 0
    suspicious_words = ["login", "verify", "secure", "update", "bank", "account"]

    if len(domain) < 6:
        score += 0.1

    if domain.count("-") > 2:
        score += 0.1

    if any(word in domain for word in suspicious_words):
        score += 0.2

    return score


def deep_predict(url):
    seq = tokenizer.texts_to_sequences([url])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post")
    raw_prob = dl_model.predict(padded, verbose=0)[0][0]

    epsilon = 1e-7
    logit = np.log(raw_prob + epsilon) - np.log(1 - raw_prob + epsilon)
    scaled_logit = logit / TEMPERATURE
    calibrated_prob = 1 / (1 + np.exp(-scaled_logit))

    return float(calibrated_prob)


# =========================
# ENTERPRISE GEN-AI STYLE EXPLANATION
# =========================

def generate_smart_explanation(
    url,
    ml_prob,
    dl_prob,
    age_days,
    dns_status,
    final_score,
    threat_type
):

    explanation = []

    explanation.append(
        f"The system conducted a multi-layer security analysis on the URL: {url}."
    )

    explanation.append(
        "Both Machine Learning and Deep Learning engines evaluated structural patterns, character entropy, domain behavior, and reputation signals."
    )

    explanation.append(
        f"The combined risk score is {round(final_score*100,2)}%, classified as '{threat_type}'."
    )

    # ML reasoning
    if ml_prob > 0.75:
        explanation.append(
            "The machine learning model identified strong similarities with previously confirmed phishing datasets."
        )
    elif ml_prob > 0.55:
        explanation.append(
            "The machine learning engine detected moderate suspicious structural indicators."
        )
    else:
        explanation.append(
            "The machine learning system did not detect major phishing signatures."
        )

    # DL reasoning
    if dl_prob > 0.75:
        explanation.append(
            "The deep learning model observed abnormal character distributions commonly used in obfuscated malicious URLs."
        )
    elif dl_prob > 0.55:
        explanation.append(
            "The deep learning engine detected minor irregularities in the URL sequence."
        )
    else:
        explanation.append(
            "The deep learning engine considers the URL sequence largely normal."
        )

    # Domain Age
    if age_days is None:
        explanation.append(
            "Domain age could not be verified, which may indicate hidden WHOIS information."
        )
    elif age_days < 30:
        explanation.append(
            f"The domain is newly registered ({age_days} days old), significantly increasing phishing risk."
        )
    elif age_days < 180:
        explanation.append(
            f"The domain is relatively young ({age_days} days old), representing moderate risk."
        )
    else:
        explanation.append(
            f"The domain has existed for {age_days} days, reducing phishing likelihood."
        )

    # DNS
    if dns_status != "Valid":
        explanation.append(
            "DNS resolution issues were detected, which is common in malicious infrastructure."
        )
    else:
        explanation.append(
            "DNS records appear valid and properly configured."
        )

    # Final Verdict
    if final_score >= 0.8:
        explanation.append(
            "⚠️ High-confidence phishing indicators detected. Access should be blocked."
        )
    elif final_score >= 0.6:
        explanation.append(
            "⚠️ Significant suspicious behavior observed. Avoid submitting credentials."
        )
    elif final_score >= 0.4:
        explanation.append(
            "⚠️ Minor suspicious signals present. Proceed with caution."
        )
    else:
        explanation.append(
            "✅ No strong phishing behavior detected based on current analysis."
        )

    explanation.append(
        "Recommended Action: Always verify domain authenticity before entering sensitive information."
    )

    return " ".join(explanation)


# =========================
# MAIN ANALYSIS FUNCTION
# =========================

def analyze_url(url):

    parsed = urlparse(url)
    domain = parsed.netloc.lower()

    if domain.startswith("www."):
        domain = domain[4:]

    # WHITELIST
    if is_trusted(domain):
        return {
            "Threat Level": "Legitimate 🟢",
            "Threat Type": "Trusted Domain",
            "Final Risk Score": 0.0,
            "AI Explanation": "This domain is verified and included in the trusted whitelist."
        }

    # MODEL PREDICTIONS
    ml_features = [extract_features(url)]
    ml_prob = ml_model.predict_proba(ml_features)[0][1]
    dl_prob = deep_predict(url)

    # DOMAIN AGE
    age_days = get_domain_age(domain)

    if age_days is None:
        age_risk = 0.05
    elif age_days < 30:
        age_risk = 0.25
    elif age_days < 90:
        age_risk = 0.15
    else:
        age_risk = 0

    # DNS
    dns_risk, dns_status = dns_check(domain)

    # ENTROPY
    entropy_value = entropy(domain)
    entropy_risk = 0.05 if entropy_value > 3.8 else 0

    # REPUTATION
    rep_risk = domain_reputation_score(domain)

    # RAW SCORE
    raw_score = (
        (ml_prob * 0.4) +
        (dl_prob * 0.4) +
        age_risk +
        dns_risk +
        entropy_risk +
        rep_risk
    )

    final_score = 1 / (1 + np.exp(-raw_score))

    # FALSE POSITIVE REDUCTION
    if domain in SAFE_DOMAINS:
        final_score *= 0.5

    # THREAT TYPE
    if final_score >= 0.85:
        threat_type = "Malware / Critical Phishing"
    elif final_score >= 0.65:
        threat_type = "Credential Harvesting"
    elif final_score >= 0.45:
        threat_type = "Suspicious"
    else:
        threat_type = "Legitimate"

    # THREAT LEVEL
    if final_score >= 0.85:
        level = "Critical 🔴"
    elif final_score >= 0.65:
        level = "High 🟠"
    elif final_score >= 0.45:
        level = "Medium 🟡"
    else:
        level = "Low 🟢"

    # SMART AI EXPLANATION
    ai_text = generate_smart_explanation(
        url,
        ml_prob,
        dl_prob,
        age_days,
        dns_status,
        final_score,
        threat_type
    )

    return {
        "ML Probability": round(ml_prob, 3),
        "Deep Learning Probability": round(dl_prob, 3),
        "Domain Age (days)": age_days if age_days else "Unknown",
        "DNS Status": dns_status,
        "Final Risk Score": round(float(final_score), 3),
        "Threat Level": level,
        "Threat Type": threat_type,
        "AI Explanation": ai_text
    }