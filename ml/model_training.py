import os
import pandas as pd
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import GradientBoostingClassifier
from scipy.sparse import hstack
from feature_engineering import extract_features


# ============================
# LOAD DATASET
# ============================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "master_dataset.csv")

print("Loading dataset...")
data = pd.read_csv(DATA_PATH)

# Optional speed control (can remove later)
data = data.sample(200000, random_state=42)

X_urls = data["url"].astype(str)
y = data["label"]

# ============================
# STRUCTURAL FEATURES
# ============================

print("Extracting structural features...")
struct_features = np.array(X_urls.apply(extract_features).tolist())

# ============================
# TF-IDF CHARACTER FEATURES
# ============================

print("Extracting TF-IDF features...")
tfidf = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    max_features=5000
)

tfidf_features = tfidf.fit_transform(X_urls)

# ============================
# COMBINE FEATURES
# ============================

X_combined = hstack([struct_features, tfidf_features])

# ============================
# TRAIN TEST SPLIT
# ============================

X_train, X_test, y_train, y_test = train_test_split(
    X_combined,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ============================
# MODEL
# ============================

print("Training Gradient Boosting...")
model = GradientBoostingClassifier(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=5
)

model.fit(X_train, y_train)

# ============================
# EVALUATION
# ============================

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\n========== RESULTS ==========")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ============================
# SAVE MODEL + TFIDF
# ============================

MODEL_PATH = os.path.join(BASE_DIR, "hybrid_ultra_model.pkl")

joblib.dump((model, tfidf), MODEL_PATH)

print("\nHybrid Model Saved Successfully!")