"""
=============================================================================
  AUTO EMAIL / TICKET CATEGORIZER
  ─────────────────────────────────
  AI/ML Internship Assessment — Fobes Skill Itech Pvt Ltd
  
  A lightweight NLP classifier that reads incoming support tickets
  (subject + body) and predicts the department: Billing, Technical, HR,
  or General.  Includes confidence scoring, human-review flagging,
  priority tagging, and a live CLI demo.
  
  Stack: Python · pandas · scikit-learn (TF-IDF + Logistic Regression)
=============================================================================
"""

# ── Imports ──────────────────────────────────────────────────────────────────
import re
import warnings
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

warnings.filterwarnings("ignore")

# =============================================================================
# 1. LOAD LABELED DATASET  (inline — swap with your CSV via pd.read_csv)
# =============================================================================
# Each ticket has: subject, body, category (Billing / Technical / HR / General)
# 6–7 examples per category ⇒ enough for a demo; replace with real data easily.

data = {
    "subject": [
        # ── Billing (10 tickets) ──
        "Invoice not received",
        "Double charged on my card",
        "Refund request for order #4521",
        "Subscription renewal pricing",
        "Payment failed at checkout",
        "Need updated billing address",
        "Promo code not applying at checkout",
        "Cancel my subscription immediately",
        "Unexpected charge on my account",
        "Request for payment receipt",
        # ── Technical (10 tickets) ──
        "App crashes on login",
        "Cannot connect to VPN",
        "Error 500 on dashboard page",
        "Printer not detected on network",
        "Software update stuck at 90%",
        "Database connection timeout",
        "Laptop freezes after booting",
        "API returning 403 forbidden error",
        "Email client not syncing new messages",
        "Website loads very slowly",
        # ── HR (10 tickets) ──
        "Leave balance query",
        "Onboarding documents required",
        "Salary slip discrepancy",
        "Work from home policy question",
        "Resignation process steps",
        "Health insurance enrollment",
        "Appraisal cycle timeline",
        "Transfer request to another branch",
        "Attendance regularization needed",
        "Maternity leave policy details",
        # ── General (10 tickets) ──
        "General product question",
        "How to reset my password",
        "Feedback on new feature",
        "Where is your office located",
        "How do I contact support",
        "What are your business hours",
        "Need help navigating the website",
        "Can I get a product demo",
        "Partnership inquiry",
        "How does your referral program work",
    ],
    "body": [
        # ── Billing bodies (10) ──
        "I placed an order last week but never received the invoice via email. Please resend it.",
        "My credit card was charged twice for the same transaction. Please refund the extra charge.",
        "I would like a full refund for order 4521, the item arrived damaged.",
        "Can you tell me the renewal price for my annual subscription before it auto-renews?",
        "I tried to pay but the payment gateway keeps failing with an error. Please help.",
        "I recently moved and need to update the billing address on my account.",
        "I have a valid promo code but it says invalid when I try to apply it during checkout.",
        "Please cancel my monthly subscription effective immediately and confirm no further charges.",
        "There is a charge of $29.99 on my statement that I did not authorize. Please investigate.",
        "Can you email me the payment receipt for my last three transactions for tax purposes?",
        # ── Technical bodies (10) ──
        "Every time I open the app and try to log in, it crashes immediately. Using iOS 17.",
        "I cannot establish a VPN connection from home. I get a timeout error after 30 seconds.",
        "The dashboard page returns an HTTP 500 internal server error when I click Reports.",
        "My office printer is not showing up in the list of available printers on Windows 11.",
        "The software update has been stuck at 90 percent for over an hour. What should I do?",
        "Our production database is returning connection timeout errors intermittently since this morning.",
        "My laptop completely freezes about five minutes after booting up. I have to force restart every time.",
        "Our API endpoint is returning a 403 forbidden error for all authenticated users since the last deploy.",
        "My Outlook email client stopped syncing new messages two days ago. I have restarted it multiple times.",
        "The company website takes over 30 seconds to load any page. Multiple users are reporting the same issue.",
        # ── HR bodies (10) ──
        "Could you please check my remaining casual leave balance for this quarter?",
        "I am a new joiner and need the list of onboarding documents to submit on day one.",
        "My June salary slip shows a different amount than what was credited to my bank account.",
        "I wanted to understand the updated work from home policy for the engineering department.",
        "What is the official process and notice period for submitting my resignation?",
        "When does the open enrollment window for health insurance start this year?",
        "Could you share the timeline for this year's annual appraisal and performance review cycle?",
        "I would like to request a transfer to the Bangalore branch for personal reasons. What is the process?",
        "My attendance for last Monday shows absent but I was working from home. Please regularize it.",
        "I need details about the maternity leave policy including duration and required documentation.",
        # ── General bodies (10) ──
        "Can you give me more details about your premium tier product features?",
        "I forgot my password and the reset email is not arriving in my inbox.",
        "Just wanted to share that the new dark mode feature looks fantastic. Great job!",
        "Could you share the address and directions to your main office for a scheduled visit?",
        "What are the different ways I can reach customer support outside business hours?",
        "What are your working hours on weekdays and weekends? Is weekend support available?",
        "I am new to the platform and having trouble finding the settings page. Can you guide me?",
        "We are interested in your enterprise product. Can someone schedule a demo for our team?",
        "Our company is interested in a business partnership. Who should we contact to discuss this?",
        "I referred a friend last month. How does the referral rewards program work and when do I get credited?",
    ],
    "category": [
        "Billing", "Billing", "Billing", "Billing", "Billing",
        "Billing", "Billing", "Billing", "Billing", "Billing",
        "Technical", "Technical", "Technical", "Technical", "Technical",
        "Technical", "Technical", "Technical", "Technical", "Technical",
        "HR", "HR", "HR", "HR", "HR",
        "HR", "HR", "HR", "HR", "HR",
        "General", "General", "General", "General", "General",
        "General", "General", "General", "General", "General",
    ],
}

df = pd.DataFrame(data)

# Combine subject + body into a single text field (more context → better features)
df["text"] = df["subject"] + " " + df["body"]

print("=" * 70)
print("  AUTO EMAIL / TICKET CATEGORIZER")
print("=" * 70)
print(f"\n📊 Dataset loaded: {len(df)} tickets across {df['category'].nunique()} categories")
print(df["category"].value_counts().to_string())

# =============================================================================
# 2. TEXT PREPROCESSING — clean raw text before vectorization
# =============================================================================
# Why clean? Punctuation, mixed casing, and common stopwords add noise without
# carrying useful meaning. Removing them lets the model focus on the words that
# actually distinguish one category from another.

# Simple English stopwords list (avoids needing NLTK download)
STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she", "her",
    "hers", "herself", "it", "its", "itself", "they", "them", "their", "theirs",
    "themselves", "what", "which", "who", "whom", "this", "that", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
    "or", "because", "as", "until", "while", "of", "at", "by", "for", "with",
    "about", "against", "between", "through", "during", "before", "after", "above",
    "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under",
    "again", "further", "then", "once", "here", "there", "when", "where", "why",
    "how", "all", "both", "each", "few", "more", "most", "other", "some", "such",
    "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s",
    "t", "can", "will", "just", "don", "should", "now", "d", "ll", "m", "o", "re",
    "ve", "y", "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn", "haven",
    "isn", "ma", "mightn", "mustn", "needn", "shan", "shouldn", "wasn", "weren",
    "won", "wouldn",
}


def clean_text(text: str) -> str:
    """Lowercase, strip punctuation/numbers, remove stopwords."""
    text = text.lower()                              # uniform casing
    text = re.sub(r"[^a-z\s]", " ", text)            # remove non-alpha chars
    text = re.sub(r"\s+", " ", text).strip()          # collapse whitespace
    tokens = text.split()
    tokens = [w for w in tokens if w not in STOPWORDS]  # drop stopwords
    return " ".join(tokens)


df["clean_text"] = df["text"].apply(clean_text)

print("\n✅ Text cleaning complete (lowercase → remove punctuation → remove stopwords)")
print(f"   Example: '{df['text'].iloc[0][:60]}...'")
print(f"   Cleaned: '{df['clean_text'].iloc[0][:60]}...'")

# =============================================================================
# 3. FEATURE EXTRACTION — TF-IDF Vectorization
# =============================================================================
"""
WHY VECTORIZATION IS NEEDED:
────────────────────────────
Machine learning models operate on numerical arrays, not raw strings.
TF-IDF (Term Frequency – Inverse Document Frequency) converts each ticket
into a vector of numbers where:

  • TF  = how often a word appears in THIS ticket   (local importance)
  • IDF = how rare a word is ACROSS ALL tickets      (global importance)

Words like "invoice" or "refund" will score high for Billing tickets but low
elsewhere, giving the classifier strong discriminating features.  TF-IDF is
preferred over raw Bag-of-Words because it down-weights extremely common
words that appear in every category (less noise, better signal).
"""

vectorizer = TfidfVectorizer(max_features=300, ngram_range=(1, 2), sublinear_tf=True)
# ngram_range=(1,2) captures bigrams like "payment failed" alongside unigrams
# sublinear_tf=True applies log-scaling to term frequencies (better for text)

X = vectorizer.fit_transform(df["clean_text"])
y = df["category"]

print(f"\n🔢 TF-IDF vectorization complete: {X.shape[0]} tickets × {X.shape[1]} features")

# =============================================================================
# 4. TRAIN-TEST SPLIT & MODEL TRAINING
# =============================================================================
"""
MODEL CHOICE: Logistic Regression
───────────────────────────────────
Why Logistic Regression over Multinomial Naive Bayes?

1. Handles sparse TF-IDF features very well — it's the industry default for
   text classification pipelines at companies like Google and Yelp.
2. Outputs well-calibrated probabilities via softmax, which we need for the
   confidence-score bonus objective.
3. Regularization (C parameter) prevents overfitting even on small datasets.
4. Multinomial NB assumes feature independence (rarely true for language);
   Logistic Regression makes no such assumption and usually achieves equal
   or better accuracy on real ticket data.

Both are fast to train (<1 sec on thousands of tickets) and interpretable.
"""

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = LogisticRegression(
    max_iter=1000,
    C=5.0,                # higher C = less regularization (small dataset needs to fit closely)
    solver="lbfgs",
    class_weight="balanced",  # handle any class imbalance automatically
    random_state=42,
)
model.fit(X_train, y_train)

print(f"\n🤖 Logistic Regression trained on {X_train.shape[0]} tickets, testing on {X_test.shape[0]}")

# =============================================================================
# 5. MODEL EVALUATION
# =============================================================================
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 70)
print("  MODEL EVALUATION RESULTS")
print("=" * 70)
print(f"\n📈 Overall Accuracy: {accuracy:.2%}")

print("\n📋 Classification Report:")
print("-" * 60)
print(classification_report(y_test, y_pred, zero_division=0))

"""
UNDERSTANDING THE METRICS:
──────────────────────────
• Accuracy  — % of tickets correctly classified overall.
• Precision — Of all tickets the model PREDICTED as category X,
              what fraction actually belongs to X?  (Fewer false positives → high precision.)
• Recall    — Of all tickets that TRULY belong to category X,
              what fraction did the model catch?  (Fewer misses → high recall.)
• F1-Score  — Harmonic mean of precision & recall; balances both.
              A low F1 means the model struggles with that category.
• Support   — Number of test samples per category.

A confusion matrix shows exact prediction counts per category pair —
diagonal = correct, off-diagonal = mistakes.
"""

print("📊 Confusion Matrix:")
print("-" * 60)
labels = sorted(y.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)
cm_df = pd.DataFrame(cm, index=labels, columns=labels)
print(cm_df.to_string())
print("\n   (Rows = actual category, Columns = predicted category)")
print("   Diagonal values = correct predictions; off-diagonal = errors")

# =============================================================================
# BONUS 3: PRIORITY TAGGING — keyword-based urgent/normal flag
# =============================================================================
URGENT_KEYWORDS = [
    "urgent", "asap", "critical", "emergency", "down", "not working",
    "immediately", "crash", "crashes", "outage", "blocker", "broken",
    "production", "data loss", "security breach", "hacked",
]


def detect_priority(text: str) -> str:
    """Tag a ticket as 🔴 URGENT or 🟢 NORMAL based on keyword rules."""
    text_lower = text.lower()
    for keyword in URGENT_KEYWORDS:
        if keyword in text_lower:
            return "🔴 URGENT"
    return "🟢 NORMAL"


# =============================================================================
# BONUS 1 & 2: CONFIDENCE SCORE + HUMAN REVIEW FLAG
# =============================================================================
CONFIDENCE_THRESHOLD = 0.60  # 60% — below this, flag for human review


def predict_ticket(subject: str, body: str) -> dict:
    """
    End-to-end prediction pipeline for a single ticket.
    Returns category, confidence %, priority, and review flag.
    """
    raw_text = f"{subject} {body}"
    cleaned = clean_text(raw_text)
    features = vectorizer.transform([cleaned])
    
    # Predicted category
    predicted_category = model.predict(features)[0]
    
    # Confidence = max class probability from softmax
    probabilities = model.predict_proba(features)[0]
    confidence = float(np.max(probabilities))
    
    # Human review flag
    needs_review = confidence < CONFIDENCE_THRESHOLD
    
    # Priority tag
    priority = detect_priority(raw_text)
    
    return {
        "category": predicted_category,
        "confidence": confidence,
        "confidence_pct": f"{confidence:.1%}",
        "needs_review": needs_review,
        "review_flag": "⚠️  NEEDS HUMAN REVIEW" if needs_review else "✅ Auto-assigned",
        "priority": priority,
    }


# =============================================================================
# 6. PREDICT ON 5 NEW SAMPLE TICKETS (not in training data)
# =============================================================================
new_tickets = [
    {
        "subject": "Charge appearing twice on my bank statement",
        "body": "Hi, I noticed a duplicate charge of $49.99 on my latest bank statement for my subscription. Please reverse the extra payment and confirm.",
    },
    {
        "subject": "Server is down — URGENT",
        "body": "Our main production server went down 20 minutes ago and nothing is loading. Customers are being affected. Need immediate help!",
    },
    {
        "subject": "Maternity leave application",
        "body": "I would like to apply for maternity leave starting from next month. Please share the required documents and approval process.",
    },
    {
        "subject": "Can I upgrade my plan?",
        "body": "I am currently on the free tier and would like to know what additional features are included if I upgrade to premium.",
    },
    {
        "subject": "Laptop blue screen after update",
        "body": "After installing the latest Windows update, my work laptop keeps showing a blue screen of death and rebooting in a loop.",
    },
]

print("\n" + "=" * 70)
print("  PREDICTIONS ON 5 NEW TICKETS")
print("=" * 70)

for i, ticket in enumerate(new_tickets, 1):
    result = predict_ticket(ticket["subject"], ticket["body"])
    print(f"\n{'─' * 60}")
    print(f"  Ticket #{i}: {ticket['subject']}")
    print(f"  Category:   {result['category']}")
    print(f"  Confidence: {result['confidence_pct']}")
    print(f"  Priority:   {result['priority']}")
    print(f"  Status:     {result['review_flag']}")

# =============================================================================
# BONUS 4: MINI LIVE DEMO — Interactive CLI
# =============================================================================
def run_live_demo():
    """Interactive CLI: type a ticket subject + body, get instant categorization."""
    print("\n" + "=" * 70)
    print("  🎯 LIVE TICKET CATEGORIZER — Interactive Demo")
    print("=" * 70)
    print("  Type a support ticket to see it categorized in real time.")
    print("  Type 'quit' or 'exit' to stop.\n")

    while True:
        print("─" * 50)
        subject = input("📝 Ticket Subject: ").strip()
        if subject.lower() in ("quit", "exit", "q"):
            print("\n👋 Demo ended. Goodbye!\n")
            break
        body = input("📝 Ticket Body:    ").strip()
        if body.lower() in ("quit", "exit", "q"):
            print("\n👋 Demo ended. Goodbye!\n")
            break

        result = predict_ticket(subject, body)

        print(f"\n  ┌──────────────────────────────────────────┐")
        print(f"  │  📂 Category:   {result['category']:<26}│")
        print(f"  │  📊 Confidence: {result['confidence_pct']:<26}│")
        print(f"  │  {result['priority']:<41}│")
        print(f"  │  {result['review_flag']:<41}│")
        print(f"  └──────────────────────────────────────────┘\n")

# =============================================================================
# BONUS 5: REFLECTION NOTE
# =============================================================================
REFLECTION = """
╔══════════════════════════════════════════════════════════════════════╗
║  REFLECTION NOTE — What would improve with more data & time        ║
╠══════════════════════════════════════════════════════════════════════╣
║  1. Dataset size: With only ~40 samples the model memorizes rather  ║
║     than generalizes. 500+ tickets per category with real-world     ║
║     phrasing would dramatically boost accuracy and reduce overfit.  ║
║  2. Cross-validation (k-fold) instead of a single train/test split  ║
║     would give a more reliable accuracy estimate on small data.     ║
║  3. Class imbalance: In production, "General" tickets often dwarf   ║
║     "HR"; SMOTE oversampling or class_weight='balanced' would help. ║
║  4. Feature engineering: adding sender metadata, ticket length,     ║
║     time-of-day, and pre-trained word embeddings (Word2Vec/BERT)    ║
║     would capture semantic meaning beyond simple word frequencies.  ║
║  5. A feedback loop where agents correct wrong labels and retrain   ║
║     the model weekly would continuously improve real-world routing. ║
╚══════════════════════════════════════════════════════════════════════╝
"""

print(REFLECTION)

# =============================================================================
# APPROACH SUMMARY (paste into submission form)
# =============================================================================
APPROACH_SUMMARY = """
APPROACH SUMMARY:
Used TF-IDF vectorization (unigrams + bigrams) with Logistic Regression for
multi-class text classification of support tickets into Billing/Technical/HR/
General. Edge cases handled via a confidence threshold (< 60% → flag for
human review), keyword-based urgent/normal priority tagging, and combined
subject+body text for richer feature context.
"""
print(APPROACH_SUMMARY)

# ── Run the interactive demo ─────────────────────────────────────────────────
if __name__ == "__main__":
    run_live_demo()
