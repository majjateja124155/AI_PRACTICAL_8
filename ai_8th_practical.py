import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# 1. Sample Training Dataset (Balanced across 3 support categories)
DATA = [
    # Billing (0)
    ("I was charged twice on my credit card this month", 0),
    ("Can I get a refund for my cancelled subscription?", 0),
    ("Where can I download my latest tax invoice?", 0),
    ("My payment failed even though my card is valid", 0),
    ("Why did my monthly plan price increase suddenly?", 0),
    ("Please update my billing address and payment method", 0),
    # Technical Support (1)
    ("The mobile app crashes whenever I upload a PDF", 1),
    ("API requests are returning a 504 gateway timeout error", 1),
    ("How do I export my dashboard data to a CSV file?", 1),
    ("The page freezes when filtering large datasets", 1),
    ("Webhook notifications stopped firing after the update", 1),
    ("Dark mode toggle is broken on the settings screen", 1),
    # Account Security (2)
    ("I received a password reset email I did not request", 2),
    ("Someone logged into my account from an unknown IP address", 2),
    ("How do I enable two-factor authentication on my profile?", 2),
    ("My account is locked after too many failed login attempts", 2),
    ("I suspect unauthorized access to my API keys", 2),
    ("Need to revoke active sessions immediately due to breach", 2),
]

LABELS = ["Billing", "Technical Support", "Account Security"]
CONFIDENCE_THRESHOLD = 0.55  # Human-in-the-loop escalation threshold


class ExplainableTextClassifier:
    def __init__(self):
        # TF-IDF + Logistic Regression offers native, exact linear feature weights
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
            ("clf", LogisticRegression(C=2.0, max_iter=500, random_state=42)),
        ])

    def train(self, texts, y):
        self.pipeline.fit(texts, y)

    def predict_with_explanation(self, text: str, top_k: int = 3) -> dict:
        vectorizer = self.pipeline.named_steps["tfidf"]
        classifier = self.pipeline.named_steps["clf"]

        # Vectorize input and predict probabilities
        X_vec = vectorizer.transform([text])
        probs = classifier.predict_proba(X_vec)[0]
        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx])

        # Local Feature Attribution: w_i * x_i for active n-grams in the input
        feature_names = np.array(vectorizer.get_feature_names_out())
        class_weights = classifier.coef_[pred_idx]
        active_indices = X_vec.nonzero()[1]

        contributions = []
        for idx in active_indices:
            score = float(X_vec[0, idx] * class_weights[idx])
            contributions.append((feature_names[idx], score))

        # Sort by absolute contribution magnitude
        contributions.sort(key=lambda item: abs(item[1]), reverse=True)

        # Ethics / Safety Guardrail: Flag uncertain or high-risk security cases
        needs_human_review = (
            confidence < CONFIDENCE_THRESHOLD or LABELS[pred_idx] == "Account Security"
        )

        return {
            "text": text,
            "predicted_category": LABELS[pred_idx],
            "confidence": round(confidence, 4),
            "all_probabilities": {
                LABELS[i]: round(float(probs[i]), 4) for i in range(len(LABELS))
            },
            "top_influential_tokens": [
                {"token": tok, "weight": round(w, 4)} for tok, w in contributions[:top_k]
            ],
            "human_review_required": needs_human_review,
        }


def main():
    texts, labels = zip(*DATA)
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=42, stratify=labels
    )

    model = ExplainableTextClassifier()
    model.train(X_train, y_train)

    print("=== Evaluation on Hold-Out Test Split ===")
    y_pred = model.pipeline.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=LABELS, zero_division=0))

    # Test real-world incoming tickets (including an ambiguous/edge case)
    incoming_tickets = [
        "I noticed an unauthorized charge and suspicious login from another country",
        "The dashboard throws a timeout error when I export my invoice",
        "Can you help me change my settings?",
    ]

    print("=== Live Inference & Local Explanations ===")
    for ticket in incoming_tickets:
        result = model.predict_with_explanation(ticket)
        print(f"\nInput: \"{result['text']}\"")
        print(f"Prediction: {result['predicted_category']} (Confidence: {result['confidence']:.2%})")
        print(f"Probabilities: {result['all_probabilities']}")
        print(f"Top Drivers: {result['top_influential_tokens']}")
        print(f"Human Review Escalation: {result['human_review_required']}")


if __name__ == "__main__":
    main()
