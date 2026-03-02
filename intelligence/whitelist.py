# intelligence/whitelist.py

TRUSTED_DOMAINS = [
    "google.com",
    "youtube.com",
    "microsoft.com",
    "github.com",
    "amazon.com",
    "apple.com",
    "linkedin.com",
    "facebook.com",
    "twitter.com",
    "instagram.com",
    "wikipedia.org"
]

def is_trusted(domain):
    domain = domain.lower()

    for trusted in TRUSTED_DOMAINS:
        if domain == trusted or domain.endswith("." + trusted):
            return True

    return False