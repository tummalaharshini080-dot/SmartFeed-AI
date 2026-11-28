
from flask import Flask, render_template, request, redirect, url_for, flash, Response
import sqlite3
import joblib
import re
import csv
import io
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
app = Flask(__name__)
app.secret_key = "smartfeed_secret_key"
model = joblib.load("sentiment_model.pkl")
@app.route('/')
def home():
    return render_template('index.html')
# Feedback Page
@app.route('/feedback')
def feedback():
    return render_template('feedback.html')
# Submit Feedback
@app.route('/submit_feedback', methods=['POST'])
def submit_feedback():

    feedback_text = request.form.get('feedback')

    if feedback_text and feedback_text.strip():

        # NLP preprocessing
        cleaned_text = preprocess_text(feedback_text)

        # ML sentiment prediction
        prediction = model.predict([cleaned_text])[0]

        conn = sqlite3.connect("feedback.db")
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO feedback (feedback, sentiment)
            VALUES (?, ?)
        """, (feedback_text, prediction))

        conn.commit()
        conn.close()

        flash(
            f"Feedback submitted successfully! Sentiment: {prediction}",
            "success"
        )

    return redirect(url_for('feedback'))


# Create database and table
def create_database():
    conn = sqlite3.connect("feedback.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            feedback TEXT NOT NULL,
            sentiment TEXT NOT NULL
        )
    """)
   
    conn.commit()
    conn.close()

# Dashboard route
@app.route('/dashboard')
def dashboard():

    conn = sqlite3.connect("feedback.db")
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM feedback")
    total = cursor.fetchone()[0]

    cursor.execute("""
        SELECT COUNT(*) FROM feedback
        WHERE sentiment = 'Positive'
    """)
    positive = cursor.fetchone()[0]

    cursor.execute("""
        SELECT COUNT(*) FROM feedback
        WHERE sentiment = 'Negative'
    """)
    negative = cursor.fetchone()[0]

    cursor.execute("""
        SELECT COUNT(*) FROM feedback
        WHERE sentiment = 'Neutral'
    """)
    neutral = cursor.fetchone()[0]

    cursor.execute("""
        SELECT feedback, sentiment
        FROM feedback
        ORDER BY id  ASC
        LIMIT 5
    """)
    recent_feedback = cursor.fetchall()

    conn.close()

    return render_template(
        'dashboard.html',
        total=total,
        positive=positive,
        negative=negative,
        neutral=neutral,
        recent_feedback=recent_feedback
    )
# Feedback History Page
@app.route('/history')
def history():

    conn = sqlite3.connect("feedback.db")
    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, feedback, sentiment
        FROM feedback
        ORDER BY id ASC
    """)

    feedback_list = cursor.fetchall()

    conn.close()

    return render_template(
        'history.html',
        feedback_list=feedback_list
    )
# Download Feedback as CSV
@app.route('/download_csv')
def download_csv():

    conn = sqlite3.connect("feedback.db")
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, feedback, sentiment
        FROM feedback
        ORDER BY id ASC
    """)

    feedback_data = cursor.fetchall()
    conn.close()

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow(["ID", "Student Feedback", "AI Sentiment"])
    writer.writerows(feedback_data)

    return Response(
        "\ufeff" + output.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=SmartFeed_Feedback.csv"
        }
    )
# Analytics Page
@app.route('/analysis')
def analysis():

    conn = sqlite3.connect("feedback.db")
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM feedback")
    total = cursor.fetchone()[0]

    cursor.execute("""
        SELECT COUNT(*) FROM feedback
        WHERE sentiment = 'Positive'
    """)
    positive = cursor.fetchone()[0]

    cursor.execute("""
        SELECT COUNT(*) FROM feedback
        WHERE sentiment = 'Negative'
    """)
    negative = cursor.fetchone()[0]

    cursor.execute("""
        SELECT COUNT(*) FROM feedback
        WHERE sentiment = 'Neutral'
    """)
    neutral = cursor.fetchone()[0]

    conn.close()

    return render_template(
        'analysis.html',
        total=total,
        positive=positive,
        negative=negative,
        neutral=neutral
    )
# Create database when application starts
create_database()

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)