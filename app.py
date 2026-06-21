from flask import Flask, render_template, request, jsonify
import joblib
import os
import re
import nltk
import pandas as pd
import time
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC

app = Flask(__name__)
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

MODEL_PATH = 'models/sms_spam_model.pkl'
VECTORIZER_PATH = 'models/tfidf_vectorizer.pkl'
DATA_PATH = 'data/spam.csv'


def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|@\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)


def train_models():
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        print("✅ Models loaded.")
        return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)

    print("🚀 Training Naive Bayes + SVM on spam.csv...")
    df = pd.read_csv(DATA_PATH, encoding='latin-1')
    df = df[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'text'})
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    df['clean_text'] = df['text'].apply(preprocess_text)

    vectorizer = TfidfVectorizer(max_features=8000)
    X = vectorizer.fit_transform(df['clean_text'])
    y = df['label']

    # Train two models
    nb = MultinomialNB()
    svm = SVC(kernel='linear', probability=True, class_weight='balanced')

    nb.fit(X, y)
    svm.fit(X, y)

    models = {'nb': nb, 'svm': svm}

    os.makedirs('models', exist_ok=True)
    joblib.dump(models, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print("✅ Training completed!")
    return models, vectorizer


models, vectorizer = train_models()


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    start_time = time.time()

    sms_text = request.form.get('sms', '').strip()
    if len(sms_text) < 5:
        return jsonify({'error': 'Please enter valid SMS content.'})

    sms_text = sms_text[:5000]
    clean_text = preprocess_text(sms_text)
    vectorized = vectorizer.transform([clean_text])

    # Ensemble prediction
    nb_proba = models['nb'].predict_proba(vectorized)[0][1]
    svm_proba = models['svm'].predict_proba(vectorized)[0][1]
    final_proba = (nb_proba * 0.55 + svm_proba * 0.45)

    confidence = final_proba * 100
    latency = round((time.time() - start_time) * 1000, 2)  # ms

    lower_text = sms_text.lower()
    url_count = len(re.findall(r'http\S+|www\S+', sms_text))

    urgent_keywords = [
        'urgent', 'immediately', 'click here', 'reset', 'verify',
        'claim', 'prize', 'winner', 'suspended', 'compromised', 'free', 'won'
    ]
    has_urgent = any(word in lower_text for word in urgent_keywords)
    suspicious_domain = any(d in lower_text for d in [
        'delivery-update', 'security-login', 'bank-update'
    ])

    rule_score = 0
    if url_count >= 1 and has_urgent:
        rule_score += 25
    if suspicious_domain:
        rule_score += 20

    final_score = min(confidence + rule_score, 100)

    if final_score >= 75:
        result = "Spam 🚨"
        explanation = "High spam probability from ML ensemble + rule signals"
    elif final_score >= 45:
        result = "Suspicious ⚠️"
        explanation = "Moderate spam risk — review before clicking any links"
    else:
        result = "Ham ✅"
        explanation = "No major spam indicators found"

    return jsonify({
        'result': result,
        'confidence': round(final_score, 1),
        'spam_probability': round(confidence, 1),
        'explanation': explanation,
        'url_count': url_count,
        'latency_ms': latency
    })


if __name__ == '__main__':
    print("🌐 SMSGuard running at http://127.0.0.1:5000")
    app.run(debug=True, host='127.0.0.1', port=5000)
