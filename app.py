from flask import Flask, request, jsonify, render_template
from ml.hybrid_risk_engine import analyze_url
import json
import os
from datetime import datetime

app = Flask(__name__)

HISTORY_FILE = "history.json"

# Create history file if not exists
if not os.path.exists(HISTORY_FILE):
    with open(HISTORY_FILE, "w") as f:
        json.dump([], f)


# =========================
# HOME ROUTE
# =========================
@app.route("/")
def home():
    return render_template("index.html")


# =========================
# GET HISTORY API
# =========================
@app.route("/history", methods=["GET"])
def get_history():
    with open(HISTORY_FILE, "r") as f:
        history = json.load(f)
    return jsonify(history)


# =========================
# SCAN API
# =========================
@app.route("/scan", methods=["POST"])
def scan_url():

    data = request.get_json()

    if not data or "url" not in data:
        return jsonify({"error": "Please provide a valid URL"}), 400

    url = data["url"].strip()

    if url == "":
        return jsonify({"error": "URL cannot be empty"}), 400

    try:
        result = analyze_url(url)

        result_copy = result.copy()
        result_copy["URL"] = url
        result_copy["Scanned At"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with open(HISTORY_FILE, "r") as f:
            history = json.load(f)

        history.insert(0, result_copy)
        history = history[:10]

        with open(HISTORY_FILE, "w") as f:
            json.dump(history, f, indent=4)

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# =========================
# RUN SERVER
# =========================
if __name__ == "__main__":
    app.run(debug=True)