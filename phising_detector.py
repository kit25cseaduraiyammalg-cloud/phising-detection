import pandas as pd
import numpy as np
import re
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# ==========================
# LOAD DATASET
# ==========================

try:
    df = pd.read_csv("emails.csv")
    print("Loaded emails.csv successfully")
except:
    print("emails.csv not found. Using sample dataset...")

    data = {
        "text": [
            "Your account has been suspended. Click here to verify.",
            "Meeting scheduled tomorrow at 10 AM.",
            "Congratulations! You won a free iPhone.",
            "Please find attached the report.",
            "Urgent! Login to update your bank details.",
            "Thank you for your purchase."
        ],
        "label": [
            "phishing",
            "safe",
            "phishing",
            "safe",
            "phishing",
            "safe"
        ]
    }

    df = pd.DataFrame(data)

# ==========================
# FEATURE EXTRACTION
# ==========================

def extract_features(text):

    text = str(text).lower()

    url_count = len(
        re.findall(r'https?://|www\.', text)
    )

    suspicious_words = [
        "verify",
        "account",
        "password",
        "bank",
        "login",
        "urgent",
        "click",
        "free",
        "winner",
        "claim"
    ]

    keyword_count = sum(
        word in text for word in suspicious_words
    )

    return [url_count, keyword_count]

# ==========================
# PREPARE DATA
# ==========================

X_text = df["text"]
y = df["label"]

tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=1000
)

X_tfidf = tfidf.fit_transform(X_text)

custom_features = np.array(
    [extract_features(text) for text in X_text]
)

custom_features = csr_matrix(custom_features)

X = hstack([X_tfidf, custom_features])

# ==========================
# TRAIN TEST SPLIT
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# TRAIN MODEL
# ==========================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================
# EVALUATION
# ==========================

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# ==========================
# REAL TIME TESTING
# ==========================

while True:

    email = input(
        "\nEnter Email (or quit): "
    )

    if email.lower() == "quit":
        break

    tfidf_feature = tfidf.transform(
        [email]
    )

    custom_feature = csr_matrix(
        [extract_features(email)]
    )

    final_feature = hstack(
        [tfidf_feature, custom_feature]
    )

    result = model.predict(
        final_feature
    )[0]

    print("\nPrediction:", result.upper())

    if result == "phishing":
        print("⚠ Suspicious Email Detected!")
    else:
        print("✓ Safe Email")
