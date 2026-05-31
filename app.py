from flask import Flask, render_template, request, jsonify
import pickle
import re
import nltk
import pandas as pd
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
nltk.download('stopwords', quiet=True)

app = Flask(__name__)

# ── Text cleaning ──────────────────────────────────────────
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    stop_words = set(stopwords.words('english'))
    words = [w for w in words if w not in stop_words]
    return ' '.join(words)

# ── Retrain model fresh so there are no version mismatches ─
print("Loading dataset and training model, please wait...")

fake = pd.read_csv('Fake.csv')
real = pd.read_csv('True.csv')
fake['label'] = 1
real['label'] = 0

df = pd.concat([fake, real], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df['clean_text'] = df['text'].apply(clean_text)

vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['clean_text'])
y = df['label']

model = LogisticRegression(max_iter=1000)
model.fit(X, y)

print("Model ready!")

# ── Routes ─────────────────────────────────────────────────
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data.get('text', '')

    if not text.strip():
        return jsonify({'error': 'No text provided'}), 400

    cleaned = clean_text(text)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    confidence = round(max(model.predict_proba(vectorized)[0]) * 100, 2)

    return jsonify({
        'prediction': 'FAKE' if prediction == 1 else 'REAL',
        'confidence': confidence
    })

if __name__ == '__main__':
    app.run(debug=True)