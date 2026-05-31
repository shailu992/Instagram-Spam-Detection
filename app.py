import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import cosine_similarity

# Download stopwords (first time only)
nltk.download('stopwords')

# --------------------------------------------------
# LOAD DATASET FILES
# --------------------------------------------------

file1 = pd.read_csv("dataset/Youtube01-Psy.csv")
file2 = pd.read_csv("dataset/Youtube02-KatyPerry.csv")
file3 = pd.read_csv("dataset/Youtube03-LMFAO.csv")
file4 = pd.read_csv("dataset/Youtube04-Eminem.csv")
file5 = pd.read_csv("dataset/Youtube05-Shakira.csv")

# Combine all datasets
data = pd.concat(
    [file1, file2, file3, file4, file5],
    ignore_index=True
)

# Select required columns
data = data[['CONTENT', 'CLASS']]

# Rename columns
data.columns = ['comment', 'label']

print("Total Records:", len(data))

# --------------------------------------------------
# TEXT PREPROCESSING
# --------------------------------------------------

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+", "", text)

    # Remove special characters
    text = re.sub(r"[^a-zA-Z]", " ", text)

    words = text.split()

    cleaned_words = []

    for word in words:
        if word not in stop_words:
            cleaned_words.append(
                stemmer.stem(word)
            )

    return " ".join(cleaned_words)

# Apply preprocessing
data['clean_comment'] = data['comment'].apply(clean_text)

# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

X = vectorizer.fit_transform(data['clean_comment'])

y = data['label']

# --------------------------------------------------
# SPLIT DATA
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# --------------------------------------------------
# TRAIN MODEL
# --------------------------------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# --------------------------------------------------
# SPAM KEYWORDS
# --------------------------------------------------

spam_keywords = [
    "free",
    "winner",
    "click",
    "subscribe",
    "buy",
    "money",
    "followers",
    "offer",
    "earn",
    "link"
]

# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def detect_spam(comment):

    cleaned = clean_text(comment)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]

    probability = model.predict_proba(vector)[0][1]

    # Keyword score
    keyword_score = 0

    for keyword in spam_keywords:
        if keyword in cleaned:
            keyword_score += 1

    # Cosine Similarity
    similarity = cosine_similarity(vector, X).max()

    if prediction == 1 or keyword_score >= 2:
        result = "SPAM"
    else:
        result = "NOT SPAM"

    print("\n----------------------------------")
    print("Comment:", comment)
    print("Prediction:", result)
    print("Spam Probability:", round(probability * 100, 2), "%")
    print("Keyword Score:", keyword_score)
    print("Similarity Score:", round(similarity, 2))
    print("----------------------------------")

# --------------------------------------------------
# USER INPUT LOOP
# --------------------------------------------------

print("\nInstagram Spam Detection System")
print("Type 'exit' to quit.\n")

while True:

    user_comment = input("Enter Comment: ")

    if user_comment.lower() == "exit":
        print("Program Closed.")
        break

    detect_spam(user_comment)