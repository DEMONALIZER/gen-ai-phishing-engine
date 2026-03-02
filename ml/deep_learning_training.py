import os
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense, Dropout

# ============================
# LOAD DATA
# ============================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "master_dataset.csv")

print("Loading dataset...")
data = pd.read_csv(DATA_PATH)

# Optional sample for faster training
data = data.sample(200000, random_state=42)

X = data["url"].astype(str)
y = data["label"]

# ============================
# TOKENIZATION (Character-level)
# ============================

print("Tokenizing URLs...")

tokenizer = Tokenizer(char_level=True)
tokenizer.fit_on_texts(X)

sequences = tokenizer.texts_to_sequences(X)

MAX_LEN = 200
X_padded = pad_sequences(sequences, maxlen=MAX_LEN, padding="post")

# ============================
# TRAIN TEST SPLIT
# ============================

X_train, X_test, y_train, y_test = train_test_split(
    X_padded,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ============================
# MODEL ARCHITECTURE
# ============================

vocab_size = len(tokenizer.word_index) + 1

model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=32, input_length=MAX_LEN),
    Conv1D(filters=128, kernel_size=5, activation="relu"),
    GlobalMaxPooling1D(),
    Dense(64, activation="relu"),
    Dropout(0.5),
    Dense(1, activation="sigmoid")
])

model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.summary()

# ============================
# TRAIN MODEL
# ============================

print("Training Deep Learning Model...")

history = model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=256,
    validation_data=(X_test, y_test)
)

# ============================
# EVALUATE
# ============================

y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("ROC-AUC:", roc_auc_score(y_test, y_pred_prob))

# ============================
# SAVE MODEL + TOKENIZER
# ============================

model.save(os.path.join(BASE_DIR, "deep_url_model.h5"))

import joblib
joblib.dump(tokenizer, os.path.join(BASE_DIR, "deep_tokenizer.pkl"))

print("Deep Learning Model Saved Successfully!")