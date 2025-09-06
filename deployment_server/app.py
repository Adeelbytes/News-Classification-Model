import pickle
from flask import Flask, request, jsonify, render_template
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import re
from nltk.corpus import stopwords
import nltk
from models import LogisticRegression, SVM, MLP  # Import classes

# Initialize Flask app
app = Flask(__name__)

# Load models and vectorizer
with open('logistic_regression_model.pkl', 'rb') as f:
    lr_model = pickle.load(f)
with open('svm_model.pkl', 'rb') as f:
    svm = pickle.load(f)
with open('mlp_model.pkl', 'rb') as f:
    mlp = pickle.load(f)
with open('tfidf_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)  # Load the fitted vectorizer

# Load stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Preprocessing function
def preprocess_text(text):
    text = text.lower()
    text = re.sub('[^a-zA-Z0-9]', ' ', text)
    text = re.sub(' +', ' ', text)
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

# Classification function
def classify_text(model, title, description):
    text = preprocess_text(title + ' ' + description)
    X = vectorizer.transform([text]).toarray()
    if model == 'lr':
        prediction = lr_model.predict(X)[0]
    elif model == 'svm':
        prediction = svm.predict(X)[0]
    elif model == 'mlp':
        prediction = mlp.predict(X)[0]
    categories = ['World', 'Sports', 'Business', 'Sci/Tech']
    return categories[prediction]

# Routes
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    title = data['title']
    description = data['description']
    model = data.get('model', 'lr')
    result = classify_text(model, title, description)
    return jsonify({'category': result})

if __name__ == '__main__':
    app.run(debug=True)