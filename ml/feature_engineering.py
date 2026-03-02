import re
import math
from urllib.parse import urlparse


# -------------------------
# Entropy Function
# -------------------------

def entropy(s):
    if len(s) == 0:
        return 0
    prob = [float(s.count(c)) / len(s) for c in dict.fromkeys(list(s))]
    return -sum([p * math.log2(p) for p in prob])


# -------------------------
# Extract Advanced Features
# -------------------------

def extract_features(url):

    parsed = urlparse(url)
    domain = parsed.netloc
    path = parsed.path

    features = []

    # 1️⃣ Basic Length Features
    features.append(len(url))
    features.append(len(domain))
    features.append(len(path))

    # 2️⃣ Dot / Special Counts
    features.append(url.count("."))
    features.append(url.count("-"))
    features.append(url.count("_"))
    features.append(url.count("@"))
    features.append(url.count("?"))
    features.append(url.count("="))

    # 3️⃣ Digit Features
    digit_count = sum(c.isdigit() for c in url)
    features.append(digit_count)
    features.append(digit_count / len(url) if len(url) > 0 else 0)

    # 4️⃣ Special Character Ratio
    special_chars = len(re.findall(r"[^a-zA-Z0-9]", url))
    features.append(special_chars / len(url) if len(url) > 0 else 0)

    # 5️⃣ Subdomain Depth
    parts = domain.split(".")
    features.append(len(parts) - 2 if len(parts) > 2 else 0)

    # 6️⃣ HTTPS Flag
    features.append(1 if parsed.scheme == "https" else 0)

    # 7️⃣ IP Address in Domain
    features.append(1 if re.match(r"\d+\.\d+\.\d+\.\d+", domain) else 0)

    # 8️⃣ Suspicious Keywords
    suspicious_keywords = [
        "login", "verify", "secure", "update",
        "bank", "account", "free", "bonus",
        "paypal", "signin", "confirm"
    ]
    features.append(1 if any(word in url.lower() for word in suspicious_keywords) else 0)

    # 9️⃣ Suspicious TLD
    suspicious_tlds = [".xyz", ".top", ".club", ".info", ".online", ".site"]
    features.append(1 if any(tld in domain.lower() for tld in suspicious_tlds) else 0)

    # 🔟 URL Entropy
    features.append(entropy(url))

    # 1️⃣1️⃣ Domain Entropy
    features.append(entropy(domain))

    # 1️⃣2️⃣ Consecutive Special Characters
    features.append(1 if re.search(r"[-_/]{2,}", url) else 0)

    # 1️⃣3️⃣ Repeated Characters
    features.append(1 if re.search(r"(.)\1{2,}", url) else 0)

    # 1️⃣4️⃣ Vowel Ratio in Domain
    vowels = sum(c in "aeiou" for c in domain.lower())
    features.append(vowels / len(domain) if len(domain) > 0 else 0)

    # 1️⃣5️⃣ URL Token Count
    tokens = re.split(r"[./\-?=&_]", url)
    features.append(len(tokens))

    return features