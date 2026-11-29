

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


# Improved Training Dataset

data = {
    "feedback": [
        # Positive
        "Teaching is very good",
        "Excellent teaching",
        "I love this college",
        "Very helpful faculty",
        "Classroom is excellent",
        "Good infrastructure",
        "I am very satisfied",
        "I am happy with the teaching",
        "Satisfied",
        "Very satisfied",
        "Happy",
        "Good",
        "Excellent",
        "Wonderful experience",
        "Faculty members are supportive",
        "The college facilities are excellent",
        "The teachers explain topics clearly",
        "The lab facilities are very good",
        "I like this college",
        "Everything is good",

        # Negative
        "WiFi is not working",
        "Very bad teaching",
        "Worst experience",
        "Faculty is not helpful",
        "Poor classroom facilities",
        "I am disappointed",
        "I am not satisfied",
        "Not satisfied",
        "Unhappy",
        "Very disappointed",
        "Bad",
        "Very bad",
        "Poor",
        "Terrible experience",
        "The teaching quality is poor",
        "The WiFi connection is very poor",
        "The classrooms are dirty",
        "The canteen food is terrible",
        "The lab equipment is not working",
        "The college management is not supportive",
                # Additional Negative Feedback
        "I don't like the faculty teaching",
        "I do not like the faculty teaching",
        "I dont like the faculty teaching",
        "I dislike the faculty teaching",
        "I don't like the teaching methods",
        "I am unhappy with the faculty teaching",
        "The faculty teaching is not good",
        "The teacher is not explaining properly",
        "I am not happy with the teaching",
        "The teaching is disappointing",
        "Faculty teaching is very poor",
        "I don't like this college",
        "The faculty is bad",
        "Teachers are not helpful",
        "I hate the teaching methods",
        "The teaching quality is not good",
        "I am dissatisfied with the faculty",
        "I don't like the way teachers explain",
        "The faculty is not supportive",
        "Very disappointing teaching",
        "I don't like the facauly about her his teaching",

        # Neutral
        "Teaching is average",
        "Classroom is okay",
        "Nothing special",
        "Average experience",
        "It is normal",
        "The facilities are moderate",
        "The teaching method is ordinary",
        "The college is okay",
        "The library is average",
        "The WiFi is working normally",
        "worst college, improve things",
        "Things should be improved",
        "Some things need improvement",
        "Classroom is average",
        "The course content is as expected",
        "The canteen food is average",
        "The college bus service is moderate",
        "The staff response is normal",
        "The infrastructure is satisfactory",
        "The facilities are neither good nor bad"
    ],

    "sentiment": (
    ["Positive"] * 20 +
    ["Negative"] * 41 +
    ["Neutral"] * 20
)
}



df = pd.DataFrame(data)

# Apply preprocessing
df["cleaned_feedback"] = df["feedback"].apply(preprocess_text)

# Create ML Pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("classifier", MultinomialNB(alpha=0.3))
])

# Train model
model.fit(df["cleaned_feedback"], df["sentiment"])

# Save trained model
joblib.dump(model, "sentiment_model.pkl")

print("Model trained successfully!")
print("Model saved as sentiment_model.pkl")


# Test Model
test_feedback = [
    "I am very satisfied with the college",
    "The teaching is excellent",
    "The faculty members are very helpful",
    "I am not satisfied with the college",
    "The WiFi is very bad",
    "The teaching quality is poor",
    "The classroom is average",
    "The college environment is normal"
        "I don't like the faculty's teaching",
        "i dont like the facauly about her/his teaching"
]

cleaned_tests = [
    preprocess_text(text) for text in test_feedback
]

predictions = model.predict(cleaned_tests)

print("\nSentiment Test Results:")

for feedback, sentiment in zip(test_feedback, predictions):
    print(feedback, ":", sentiment)
