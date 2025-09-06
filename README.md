# News Classification Project: Logistic Regression, SVM, and MLP

## Overview
This project presents a comparative study of news article classification using three machine learning models—Logistic Regression, Support Vector Machine (SVM), and Multi-Layer Perceptron (MLP)—implemented from scratch. The models classify news articles into four categories: World, Sports, Business, and Sci/Tech, leveraging the AG News dataset. The project covers data preprocessing, feature extraction, model training, evaluation, and deployment via a Flask web application.

## Project Structure
- `data_exploration_and_training/`
  - `analysis.ipynb`: Exploratory data analysis, preprocessing, and model training workflows.
  - `models.py`: Custom implementations of Logistic Regression, SVM, and MLP classifiers.
- `datasets/`
  - `train.csv`, `test.csv`: AG News dataset splits for training and testing.
- `models/`
  - Pre-trained model files (`.pkl`) and TF-IDF vectorizer for deployment.
- `deployment_server/`
  - `app.py`: Flask web server for real-time news classification.

## Key Features
- **Preprocessing**: Combines article title and description, applies lowercasing, regex-based cleaning, and stopword removal.
- **Feature Extraction**: Uses TF-IDF vectorization (max_features=1,000) to convert text into numerical features.
- **Model Training**:
  - **Logistic Regression**: Softmax activation, cross-entropy loss, L2 regularization.
  - **SVM**: One-vs-rest, hinge loss, L2 regularization.
  - **MLP**: One hidden layer (128 units, ReLU), softmax output, cross-entropy loss, L2 regularization.
- **Evaluation**: Models are compared on accuracy, precision, recall, and F1-score. SVM and Logistic Regression achieve ~82% accuracy; MLP achieves ~74%.
- **Deployment**: Flask app enables users to input news articles and select a model for classification. The backend applies the same preprocessing and feature extraction pipeline.

## Results Summary
- **Logistic Regression**: 81.96% test accuracy
- **SVM**: 82.38% test accuracy
- **MLP**: 74.36% test accuracy
- **Insights**: Linear models (Logistic Regression, SVM) outperform MLP for this task, likely due to the nature of TF-IDF features and model architecture.

## How to Run
1. **Training & Analysis**:
   - Use `analysis.ipynb` to explore data, preprocess, and train models.
   - Trained models and vectorizer are saved in the `models/` directory.
2. **Deployment**:
   - Run `app.py` in `deployment_server/` to start the Flask web server.
   - Access the web interface to classify news articles in real time.

## Requirements
- Python 3.x
- Flask
- scikit-learn
- NLTK
- numpy, pandas

Install dependencies:
```powershell
pip install flask scikit-learn nltk numpy pandas
```

## Authors
Adeel Haider, Maleek Hussain Ali, Muneeb Ur Rehman
Department of Computer Science, FAST-NUCES
Spring 2025

## License
This project is for educational purposes as part of the Applied Artificial Intelligence course.
