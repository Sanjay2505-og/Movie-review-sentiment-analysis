# ===============================================================
# 🧠 Media-Sense: Intelligent Movie Review Sentiment Analysis App
# ===============================================================

from flask import Flask, render_template, request, jsonify
import os
import threading
import webbrowser
import joblib
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import pipeline

# ---------------------------------------------------------------
# Flask App Setup
# ---------------------------------------------------------------
app = Flask(__name__)

# ---------------------------------------------------------------
# Load NLP Tools and Models
# ---------------------------------------------------------------
nltk.download('stopwords', quiet=True)

# Load classical ML model (if any)
MODEL_PATH = "model/movie_sentiment_model.pkl"
VECTORIZER_PATH = "model/vectorizer.pkl"

model, vectorizer = None, None

try:
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        print("✅ Loaded Logistic Regression / ML model successfully.")
    else:
        print("⚠️ Traditional model files not found — using fallback BERT model.")
except Exception as e:
    print(f"❌ Error loading ML model: {e}")

# Load BERT sentiment pipeline as backup
try:
    bert_model = pipeline("sentiment-analysis")
    print("✅ BERT sentiment model loaded successfully.")
except Exception as e:
    print(f"❌ Failed to load BERT model: {e}")
    bert_model = None

# ---------------------------------------------------------------
# Text Preprocessing
# ---------------------------------------------------------------
def clean_text(text):
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^A-Za-z\s]", "", text)
    text = text.lower().strip()
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in text.split() if word not in stop_words]
    return " ".join(tokens)

# ---------------------------------------------------------------
# Sentiment Prediction
# ---------------------------------------------------------------
def predict_sentiment(review):
    cleaned = clean_text(review)
    
    if model and vectorizer:
        features = vectorizer.transform([cleaned])
        prediction = model.predict(features)[0]
        if prediction == 1:
            return "Positive"
        elif prediction == 0:
            return "Neutral"
        else:
            return "Negative"
    elif bert_model:
        result = bert_model(cleaned[:512])[0]
        label = result['label']
        if label.lower().startswith('pos'):
            return "Positive"
        elif label.lower().startswith('neg'):
            return "Negative"
        else:
            return "Neutral"
    else:
        return "Model not available"

# ---------------------------------------------------------------
# Flask Routes
# ---------------------------------------------------------------
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    review = data.get('review', '')
    if not review:
        return jsonify({"error": "No review text provided."}), 400

    sentiment = predict_sentiment(review)
    return jsonify({"sentiment": sentiment})

# ---------------------------------------------------------------
# Auto Browser Launch
# ---------------------------------------------------------------
def open_browser(port):
    url = f"http://127.0.0.1:{port}"
    threading.Timer(1.5, lambda: webbrowser.open_new(url)).start()

# ---------------------------------------------------------------
# Run Flask App Safely
# ---------------------------------------------------------------
if __name__ == "__main__":
    try:
        port = int(os.environ.get("PORT", 5000))
        print(f"🚀 Starting Media-Sense on http://127.0.0.1:{port}")
        open_browser(port)
        app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)
    except OSError as e:
        print(f"⚠️ Port {port} is busy. Try another port (e.g., 5001). Error: {e}")
    except Exception as e:
        print(f"❌ Flask failed to start: {e}")
