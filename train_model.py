
import pandas as pd
import re
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB

# NLP Text Preprocessing
def preprocess_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    text = re.sub(r'\s+', ' ', text)

    stop_words = {
        "is", "the", "a", "an", "are",
        "was", "were", "and", "of", "to",
        "in", "for", "it", "this", "that"
    }

    words = text.split()

    words = [word for word in words if word not in stop_words]

    return " ".join(words)


# Training Dataset
data = {
    "feedback": [
        "Teaching is very good",
        "Excellent teaching",
        "I love this college",
        "Very helpful faculty",
        "Classroom is excellent",
        "Good infrastructure",
        "WiFi is not working",
        "Very bad teaching",
        "Worst experience",
        "Faculty is not helpful",
        "Poor classroom facilities",
        "I am disappointed",
        "Teaching is average",
        "Classroom is okay",
        "Nothing special",
        "Average experience",
        "It is normal",
        "The facilities are moderate"
    ],

    "sentiment": [
        "Positive", "Positive", "Positive",
        "Positive", "Positive", "Positive",
        "Negative", "Negative", "Negative",
        "Negative", "Negative", "Negative",
        "Neutral", "Neutral", "Neutral",
        "Neutral", "Neutral", "Neutral"
    ]
}

df = pd.DataFrame(data)

# Apply NLP preprocessing
df["cleaned_feedback"] = df["feedback"].apply(preprocess_text)

# Create ML Pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# Train Model
model.fit(df["cleaned_feedback"], df["sentiment"])

# Save Model
joblib.dump(model, "sentiment_model.pkl")

print("Model trained successfully!")
print("Model saved as sentiment_model.pkl")

# Test Model
test_feedback = [
    "Teaching is excellent",
    "WiFi is very bad",
    "Classroom is average"
]

cleaned_tests = [preprocess_text(text) for text in test_feedback]

predictions = model.predict(cleaned_tests)

for feedback, sentiment in zip(test_feedback, predictions):
    print(feedback, ":", sentiment)
