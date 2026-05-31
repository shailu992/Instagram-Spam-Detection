# Instagram Spam Detection System

## Project Overview

The Instagram Spam Detection System is a Machine Learning and Natural Language Processing (NLP) project designed to identify whether a user comment is spam or non-spam. The system analyzes comment text, extracts important features, and predicts the likelihood of spam using a trained machine learning model.

This project uses the YouTube Spam Collection Dataset as a training source and applies text classification techniques to simulate spam detection for Instagram comments.

---

## Features

* Detects spam and non-spam comments
* Accepts real-time user input
* Uses NLP preprocessing techniques
* Implements TF-IDF vectorization
* Uses N-Gram feature extraction
* Applies Logistic Regression for classification
* Includes Cosine Similarity analysis
* Displays spam probability score
* Easy to run and understand

---

## Technologies Used

* Python
* Pandas
* NLTK
* Scikit-learn
* TF-IDF Vectorizer
* N-Gram Analysis
* Logistic Regression
* Cosine Similarity
* Machine Learning
* Natural Language Processing (NLP)

---

## Dataset Information

Dataset Name:
YouTube Spam Collection Dataset

Dataset Files:

* Youtube01-Psy.csv
* Youtube02-KatyPerry.csv
* Youtube03-LMFAO.csv
* Youtube04-Eminem.csv
* Youtube05-Shakira.csv

Dataset Source:
UCI Machine Learning Repository

Dataset Link:
https://archive.ics.uci.edu/ml/datasets/YouTube+Spam+Collection

---

## Project Workflow

1. Load and combine dataset files
2. Clean and preprocess comments
3. Remove stopwords and special characters
4. Apply stemming
5. Extract features using TF-IDF and N-Gram
6. Train Logistic Regression model
7. Analyze user comments
8. Generate spam prediction and probability
9. Display final result

---

## Installation

Install the required libraries:

```bash
pip install pandas scikit-learn nltk
```

For Python 3.13 users:

```bash
python -m pip install pandas scikit-learn nltk
```

---

## Project Structure

```text
InstagramSpamDetection/
│
├── app.py
├── Youtube01-Psy.csv
├── Youtube02-KatyPerry.csv
├── Youtube03-LMFAO.csv
├── Youtube04-Eminem.csv
├── Youtube05-Shakira.csv
├── README.md
└── requirements.txt
```

---

## Running the Project

Execute the application using:

```bash
python app.py
```

The program will train the model and then prompt the user to enter comments.

Example:

```text
Enter Comment:
Click here to earn free money now
```

Output:

```text
Prediction: SPAM
Spam Probability: 98.5%
```

---

## Sample Inputs

Spam Comment:

```text
Click this link and earn free money instantly
```

Non-Spam Comment:

```text
Your photography is amazing
```

---

## Model Used

The project combines multiple techniques:

* TF-IDF Vectorization
* N-Gram Analysis
* Logistic Regression
* Cosine Similarity
* Rule-Based Keyword Detection

This hybrid approach improves spam detection accuracy and reliability.

---

## Future Enhancements

* Integration with Instagram API
* Web-based interface using Flask or Streamlit
* Real-time comment monitoring
* Multi-language spam detection
* BERT/ALBERT-based classification models
* Cloud deployment

---

## Author
Project Title:
Hybrid Instagram Spam Detection System Using NLP and Machine Learning
