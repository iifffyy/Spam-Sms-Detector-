"""
evaluate_models.py — SMSGuard SMS Spam Detection
=================================================
Evaluates Naive Bayes and SVM on the UCI SMS Spam Collection dataset.
Metrics: Accuracy, Precision, Recall, F1-Score, Inference Latency
Split: 80% Train / 20% Test
"""

import re
import time
import nltk
import pandas as pd
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

DATA_PATH   = 'data/spam.csv'
REPORT_PATH = 'evaluation_report.txt'


def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|@\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = [w for w in text.split() if w not in stop_words]
    return ' '.join(words)


def evaluate():
    print("\n📂  Loading SMS dataset...")
    df = pd.read_csv(DATA_PATH, encoding='latin-1')
    df = df[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'text'})
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    df['clean_text'] = df['text'].apply(preprocess_text)

    print(f"   Total SMS messages : {len(df)}")
    print(f"   Ham  (legitimate)  : {(df['label']==0).sum()}")
    print(f"   Spam               : {(df['label']==1).sum()}")

    X_train, X_test, y_train, y_test = train_test_split(
        df['clean_text'], df['label'],
        test_size=0.2, random_state=42, stratify=df['label']
    )

    print(f"\n   Train SMS : {len(y_train)}  |  Test SMS : {len(y_test)}")

    vectorizer = TfidfVectorizer(max_features=8000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)

    # ── Naive Bayes ──────────────────────────────
    print("\n🔵  Training Naive Bayes...")
    nb = MultinomialNB()
    t0 = time.perf_counter()
    nb.fit(X_train_vec, y_train)
    nb_train_time = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    nb_pred = nb.predict(X_test_vec)
    nb_latency = round((time.perf_counter() - t0) / len(y_test) * 1000, 4)

    # ── SVM ──────────────────────────────────────
    print("🟣  Training SVM (LinearSVC kernel)...")
    svm = SVC(kernel='linear', probability=True, class_weight='balanced')
    t0 = time.perf_counter()
    svm.fit(X_train_vec, y_train)
    svm_train_time = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    svm_pred = svm.predict(X_test_vec)
    svm_latency = round((time.perf_counter() - t0) / len(y_test) * 1000, 4)

    # ── Ensemble ─────────────────────────────────
    print("⚡  Computing ensemble (NB 55% + SVM 45%)...")
    t0 = time.perf_counter()
    nb_proba  = nb.predict_proba(X_test_vec)[:, 1]
    svm_proba = svm.predict_proba(X_test_vec)[:, 1]
    ens_pred  = ((nb_proba * 0.55 + svm_proba * 0.45) >= 0.5).astype(int)
    ens_latency = round((time.perf_counter() - t0) / len(y_test) * 1000, 4)

    # ── Metrics ───────────────────────────────────
    def metrics(y_true, y_pred):
        return {
            'Accuracy' : round(accuracy_score(y_true, y_pred) * 100, 2),
            'Precision': round(precision_score(y_true, y_pred, zero_division=0) * 100, 2),
            'Recall'   : round(recall_score(y_true, y_pred, zero_division=0) * 100, 2),
            'F1 Score' : round(f1_score(y_true, y_pred, zero_division=0) * 100, 2),
        }

    nb_m   = metrics(y_test, nb_pred)
    svm_m  = metrics(y_test, svm_pred)
    ens_m  = metrics(y_test, ens_pred)

    tn, fp, fn, tp = confusion_matrix(y_test, ens_pred).ravel()

    sep = "─" * 65
    lines = [
        "=" * 65,
        "       SMSGUARD — SMS SPAM DETECTION EVALUATION REPORT",
        "=" * 65,
        "",
        f"  Dataset       : UCI SMS Spam Collection ({DATA_PATH})",
        f"  Total SMS     : {len(df)}  (Ham: {(df['label']==0).sum()}  |  Spam: {(df['label']==1).sum()})",
        f"  Train / Test  : 80% / 20%  →  {len(y_train)} / {len(y_test)} SMS messages",
        "",
        sep,
        f"  {'Metric':<20} {'Naive Bayes':>14} {'SVM':>14} {'Ensemble':>14}",
        sep,
        f"  {'Accuracy':<20} {str(nb_m['Accuracy'])+'%':>14} {str(svm_m['Accuracy'])+'%':>14} {str(ens_m['Accuracy'])+'%':>14}",
        f"  {'Precision':<20} {str(nb_m['Precision'])+'%':>14} {str(svm_m['Precision'])+'%':>14} {str(ens_m['Precision'])+'%':>14}",
        f"  {'Recall (Sensitivity)':<20} {str(nb_m['Recall'])+'%':>14} {str(svm_m['Recall'])+'%':>14} {str(ens_m['Recall'])+'%':>14}",
        f"  {'F1 Score':<20} {str(nb_m['F1 Score'])+'%':>14} {str(svm_m['F1 Score'])+'%':>14} {str(ens_m['F1 Score'])+'%':>14}",
        sep,
        "",
        sep,
        f"  {'Operational Performance':<20} {'Naive Bayes':>14} {'SVM':>14} {'Ensemble':>14}",
        sep,
        f"  {'Train Time (s)':<20} {str(nb_train_time)+'s':>14} {str(svm_train_time)+'s':>14} {'N/A':>14}",
        f"  {'Latency (ms/SMS)':<20} {str(nb_latency)+'ms':>14} {str(svm_latency)+'ms':>14} {str(ens_latency)+'ms':>14}",
        sep,
        "",
        "─" * 65,
        "  ENSEMBLE CONFUSION MATRIX",
        "─" * 65,
        "                   Predicted Ham    Predicted Spam",
        f"  Actual Ham            {tn:<12}   {fp}",
        f"  Actual Spam           {fn:<12}   {tp}",
        "",
        f"  True Negatives  (ham correctly identified) : {tn}",
        f"  False Positives (ham wrongly flagged spam) : {fp}",
        f"  False Negatives (spam missed)              : {fn}",
        f"  True Positives  (spam correctly caught)    : {tp}",
        "",
        "─" * 65,
        "  METRIC DEFINITIONS",
        "─" * 65,
        "  Accuracy   : % of all SMS messages classified correctly",
        "  Precision  : Of SMS flagged as spam, how many actually were spam",
        "  Recall     : Of all real spam SMS, how many were caught (Sensitivity)",
        "  F1 Score   : Harmonic mean of Precision and Recall",
        "  Latency    : Average inference time per single SMS message",
        "",
        "=" * 65,
    ]

    report = "\n".join(lines)
    print("\n" + report)

    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        f.write(report)

    print(f"\n✅  Report saved → {REPORT_PATH}")


if __name__ == '__main__':
    evaluate()
