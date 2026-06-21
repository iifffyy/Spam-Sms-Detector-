from flask import Flask, render_template, request, jsonify
import joblib
import os
import re
import nltk
import pandas as pd
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

app = Flask(__name__)

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

MODEL_PATH = 'models/phishing_model.pkl'
VECTORIZER_PATH = 'models/tfidf_vectorizer.pkl'
DATA_PATH = 'data/final_merged_phishing_dataset.csv'

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|@\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

def train_model():
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        print("✅ Model loaded.")
        return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)
    
    print("🚀 Training on your dataset (first run only - may take 30-60s)...")
    if not os.path.exists(DATA_PATH):
        print("❌ Dataset not found! Place final_merged_phishing_dataset.csv in data/ folder.")
        exit(1)
    
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=['text', 'label'])
    df['clean_text'] = df['text'].apply(preprocess_text)
    
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
    X = vectorizer.fit_transform(df['clean_text'])
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LogisticRegression(max_iter=1000, class_weight='balanced')
    model.fit(X_train, y_train)
    
    # Quick accuracy
    acc = model.score(X_test, y_test)
    print(f"✅ Model trained! Test accuracy: {acc:.4f}")
    
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    return model, vectorizer

model, vectorizer = train_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    email_text = request.form.get('email', '')
    if len(email_text.strip()) < 10:
        return jsonify({'error': 'Please enter valid email content.'})
    
    clean_text = preprocess_text(email_text)
    vectorized = vectorizer.transform([clean_text])
    
    prediction = model.predict(vectorized)[0]
    prob = model.predict_proba(vectorized)[0]
    confidence = max(prob) * 100
    result = "Phishing" if prediction == 1 else "Legitimate"
    color = "danger" if prediction == 1 else "success"
    
    # Explanations
    suspicious = []
    keywords = ['urgent', 'click', 'password', 'account', 'verify', 'prize', 'winner', 'claim', 'bank', 'login']
    for kw in keywords:
        if kw in email_text.lower():
            suspicious.append(kw)
    
    urls = len(re.findall(r'http\S+|www\S+', email_text))
    
    return jsonify({
        'result': result,
        'confidence': round(confidence, 1),
        'color': color,
        'explanation': "Suspicious patterns detected." if suspicious else "Clean email.",
        'suspicious_words': suspicious[:5],
        'url_count': urls,
        'word_count': len(email_text.split())
    })

if __name__ == '__main__':
    print("🌐 PhishGuard running at http://127.0.0.1:5000")
    app.run(debug=True, host='127.0.0.1', port=5000)