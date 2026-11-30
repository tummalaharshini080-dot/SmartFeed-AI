

from flask import Flask, render_template, request, redirect, url_for, flash, Response, session
import sqlite3
import joblib
import re
import csv
import io
import os
import hmac
from functools import wraps
from collections import Counter

app = Flask(__name__)
app.secret_key = os.environ.get(
    "SECRET_KEY",
    "development-secret-key-change-before-deployment"
)

model = joblib.load("sentiment_model.pkl")

# Available feedback categories
CATEGORIES = [
    "Teaching",
    "Infrastructure",
    "Faculty",
    "Library",
    "Labs",
    "Canteen",
    "Other"
]

# AI Improvement Suggestions
SUGGESTION_RULES = {
    "Teaching": "Conduct interactive classes and improve teaching methods.",
    "Infrastructure": "Improve classroom facilities, internet connectivity and campus infrastructure.",
    "Faculty": "Arrange faculty development programs and improve student-faculty interaction.",
    "Library": "Update library books, provide digital resources and improve library facilities.",
    "Labs": "Maintain laboratory equipment and provide practical learning opportunities.",
    "Canteen": "Improve food quality, hygiene and cleanliness in the canteen.",
    "Other": "Review student complaints and take suitable improvement actions."
}

# Check whether the current user is the owner
def owner_required(route_function):
    @wraps(route_function)
    def wrapper(*args, **kwargs):
        if not session.get("owner_logged_in"):
            return redirect(url_for("login"))
        return route_function(*args, **kwargs)

    return wrapper


# Owner Login
@app.route('/login', methods=['GET', 'POST'])
def login():

    if session.get("owner_logged_in"):
        return redirect(url_for("dashboard"))

    error = None

    if request.method == 'POST':
        username = request.form.get('username', '')
        password = request.form.get('password', '')

        owner_username = os.environ.get("OWNER_USERNAME", "")
        owner_password = os.environ.get("OWNER_PASSWORD", "")

        if (
            owner_username
            and owner_password
            and hmac.compare_digest(username, owner_username)
            and hmac.compare_digest(password, owner_password)
        ):
            session.clear()
            session["owner_logged_in"] = True
            flash("Owner login successful!", "success")
            return redirect(url_for("dashboard"))

        error = "Invalid username or password!"

    return render_template("login.html", error=error)


# Owner Logout
@app.route('/logout')
@owner_required
def logout():

    session.clear()
    flash("You have logged out successfully.", "success")

    return redirect(url_for("home"))


def generate_ai_suggestions():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT COALESCE(category, 'Other') AS category,
               COUNT(*) AS total
        FROM feedback
        WHERE sentiment = 'Negative'
        GROUP BY COALESCE(category, 'Other')
        ORDER BY total DESC
    """)

    negative_data = cursor.fetchall()
    conn.close()

    suggestions = []

    for row in negative_data:
        category = row["category"]

        suggestions.append({
            "category": category,
            "count": row["total"],
            "suggestion": SUGGESTION_RULES.get(
                category,
                SUGGESTION_RULES["Other"]
            )
        })

    return suggestions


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


# Database connection
def get_db_connection():
    conn = sqlite3.connect("feedback.db")
    conn.row_factory = sqlite3.Row
    return conn



# Create database and update existing table
def create_database():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            feedback TEXT NOT NULL,
            sentiment TEXT NOT NULL,
            created_at TEXT,
            category TEXT DEFAULT 'Other',
            status TEXT NOT NULL DEFAULT 'New'
        )
    """)

    cursor.execute("PRAGMA table_info(feedback)")
    columns = [column["name"] for column in cursor.fetchall()]

    if "created_at" not in columns:
        cursor.execute(
            "ALTER TABLE feedback ADD COLUMN created_at TEXT"
        )

    if "category" not in columns:
        cursor.execute(
            "ALTER TABLE feedback ADD COLUMN category TEXT DEFAULT 'Other'"
        )

    if "status" not in columns:
        cursor.execute("""
            ALTER TABLE feedback
            ADD COLUMN status TEXT NOT NULL DEFAULT 'New'
        """)

    conn.commit()
    conn.close()


# Home Page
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

    feedback_text = request.form.get('feedback', '').strip()
    category = request.form.get('category', '').strip()

    if not feedback_text:
        flash("Please enter your feedback.", "error")
        return redirect(url_for('feedback'))

    if category not in CATEGORIES:
        flash("Please select a valid feedback category.", "error")
        return redirect(url_for('feedback'))

    cleaned_text = preprocess_text(feedback_text)

    prediction = model.predict([cleaned_text])[0]

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
       INSERT INTO feedback
(feedback, sentiment, created_at, category, status)
VALUES (?, ?, CURRENT_TIMESTAMP, ?, 'New')
    """, (feedback_text, prediction, category))

    conn.commit()
    conn.close()

    flash(
        f"Feedback submitted successfully! Sentiment: {prediction}",
        "success"
    )

    return redirect(url_for('feedback'))


# Dashboard
@app.route('/dashboard')
def dashboard():

    conn = get_db_connection()
    cursor = conn.cursor()

    # Total feedback
    cursor.execute("SELECT COUNT(*) FROM feedback")
    total = cursor.fetchone()[0]

    # Positive feedback
    cursor.execute("""
        SELECT COUNT(*) FROM feedback
        WHERE sentiment = 'Positive'
    """)
    positive = cursor.fetchone()[0]

    # Negative feedback
    cursor.execute("""
        SELECT COUNT(*) FROM feedback
        WHERE sentiment = 'Negative'
    """)
    negative = cursor.fetchone()[0]

    # Neutral feedback
    cursor.execute("""
        SELECT COUNT(*) FROM feedback
        WHERE sentiment = 'Neutral'
    """)
    neutral = cursor.fetchone()[0]

    # Recent feedback - Owner only
    if session.get("owner_logged_in"):
        cursor.execute("""
            SELECT feedback, sentiment, created_at, category
            FROM feedback
            ORDER BY id DESC
            LIMIT 5
        """)
        recent_feedback = cursor.fetchall()
    else:
        recent_feedback = []


    # Monthly feedback trend
    cursor.execute("""
        SELECT
            strftime('%Y-%m', created_at) AS month,
            COUNT(*) AS total,
            SUM(CASE WHEN sentiment = 'Positive' THEN 1 ELSE 0 END) AS positive,
            SUM(CASE WHEN sentiment = 'Negative' THEN 1 ELSE 0 END) AS negative,
            SUM(CASE WHEN sentiment = 'Neutral' THEN 1 ELSE 0 END) AS neutral
        FROM feedback
        WHERE created_at IS NOT NULL
        GROUP BY strftime('%Y-%m', created_at)
        ORDER BY month ASC
    """)

    monthly_data = cursor.fetchall()

    month_labels = [row["month"] for row in monthly_data]
    monthly_totals = [row["total"] for row in monthly_data]
    monthly_positive = [row["positive"] for row in monthly_data]
    monthly_negative = [row["negative"] for row in monthly_data]
    monthly_neutral = [row["neutral"] for row in monthly_data]
    # Alert System
    negative_percentage = (negative / total * 100) if total > 0 else 0

    if negative_percentage >= 50:
        alert_level = "High Alert"
        alert_message = "Negative feedback is very high. Immediate action is required!"

    elif negative_percentage >= 25:
        alert_level = "Warning"
        alert_message = "Negative feedback is increasing. Please review student complaints."

    else:
        alert_level = "Normal"
        alert_message = "Feedback status is normal. Keep improving!"
    # Category-wise feedback counts
    cursor.execute("""
        SELECT category, COUNT(*) AS total
        FROM feedback
        GROUP BY category
        ORDER BY total DESC
    """)

    category_data = cursor.fetchall()

    category_labels = [row["category"] for row in category_data]
    category_counts = [row["total"] for row in category_data]

    conn.close()

    return render_template(
        'dashboard.html',
        total=total,
        positive=positive,
               negative=negative,
        neutral=neutral,
        negative_percentage=negative_percentage,
        alert_level=alert_level,
        alert_message=alert_message,
        recent_feedback=recent_feedback,
        is_owner=session.get("owner_logged_in", False),
        month_labels=month_labels,
        monthly_totals=monthly_totals,
        monthly_positive=monthly_positive,
        monthly_negative=monthly_negative,
        monthly_neutral=monthly_neutral,
        category_labels=category_labels,
        category_counts=category_counts
    )


# AI Suggestions Page
@app.route('/suggestions')
@owner_required
def suggestions():

    ai_suggestions = generate_ai_suggestions()

    total_negative = sum(
        item["count"] for item in ai_suggestions
    )

    return render_template(
        'suggestions.html',
        suggestions=ai_suggestions,
        total_negative=total_negative
    )

# Update Feedback Status
@app.route('/update_status/<int:feedback_id>', methods=['POST'])
@owner_required
def update_status(feedback_id):

    status = request.form.get('status', '')

    allowed_statuses = ['New', 'In Progress', 'Resolved']

    if status not in allowed_statuses:
        flash("Invalid feedback status.", "error")
        return redirect(url_for('history'))

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        UPDATE feedback
        SET status = ?
        WHERE id = ?
    """, (status, feedback_id))

    conn.commit()
    conn.close()

    flash("Feedback status updated successfully!", "success")

    return redirect(url_for('history'))

# Feedback History
@app.route('/history')
@owner_required
def history():

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, feedback, sentiment, category, status
        FROM feedback
        ORDER BY id DESC
    """)

    feedback_list = cursor.fetchall()

    conn.close()

    return render_template(
        'history.html',
        feedback_list=feedback_list
    )


# Download Feedback as CSV
@app.route('/download_csv')
@owner_required
def download_csv():

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, feedback, sentiment, category, created_at
        FROM feedback
        ORDER BY id DESC
    """)

    feedback_data = cursor.fetchall()
    conn.close()

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "ID",
        "Student Feedback",
        "AI Sentiment",
        "Category",
        "Date"
    ])

    writer.writerows([tuple(row) for row in feedback_data])

    return Response(
        "\ufeff" + output.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition":
            "attachment; filename=SmartFeed_Feedback.csv"
        }
    )




# Analytics Page
@app.route('/analysis')
def analysis():

    conn = get_db_connection()
    cursor = conn.cursor()

    # Sentiment counts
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

    # Category-wise counts
    cursor.execute("""
        SELECT category, COUNT(*) AS total
        FROM feedback
        GROUP BY category
        ORDER BY total DESC
    """)
    category_data = cursor.fetchall()

    category_labels = [row["category"] for row in category_data]
    category_counts = [row["total"] for row in category_data]

    # Monthly feedback counts
    cursor.execute("""
        SELECT
            strftime('%Y-%m', created_at) AS month,
            COUNT(*) AS total,
            SUM(CASE WHEN sentiment = 'Positive' THEN 1 ELSE 0 END) AS positive,
            SUM(CASE WHEN sentiment = 'Negative' THEN 1 ELSE 0 END) AS negative,
            SUM(CASE WHEN sentiment = 'Neutral' THEN 1 ELSE 0 END) AS neutral
        FROM feedback
        WHERE created_at IS NOT NULL
        GROUP BY strftime('%Y-%m', created_at)
        ORDER BY month ASC
    """)

    monthly_data = cursor.fetchall()

    month_labels = [row["month"] for row in monthly_data]
    monthly_totals = [row["total"] for row in monthly_data]
    monthly_positive = [row["positive"] for row in monthly_data]
    monthly_negative = [row["negative"] for row in monthly_data]
    monthly_neutral = [row["neutral"] for row in monthly_data]

    # Top Complaint Keywords from Negative Feedback
    cursor.execute("""
        SELECT feedback
        FROM feedback
        WHERE sentiment = 'Negative'
    """)

    negative_feedback = cursor.fetchall()

    stop_words = {
        "is", "the", "a", "an", "are", "was", "were",
        "and", "of", "to", "in", "for", "it", "this",
        "that", "i", "we", "you", "he", "she", "they",
        "my", "our", "very", "not", "do", "does",
        "about", "her", "his", "their", "with", "on",
        "have", "has", "had", "be", "been", "being",
        "good", "excellent", "satisfied", "like","working", "dont"
    }

    keyword_counter = Counter()

    for row in negative_feedback:
        words = re.findall(r'\b[a-zA-Z]{3,}\b', row["feedback"].lower())

        complaint_words = [
            word for word in words
            if word not in stop_words
        ]

        # Count each keyword only once per feedback record
        keyword_counter.update(set(complaint_words))

    top_keywords = keyword_counter.most_common(10)

    keyword_labels = [item[0].title() for item in top_keywords]
    keyword_counts = [item[1] for item in top_keywords]

    conn.close()

    return render_template(
        'analysis.html',
        total=total,
        positive=positive,
        negative=negative,
        neutral=neutral,
        category_labels=category_labels,
        category_counts=category_counts,
        month_labels=month_labels,
        monthly_totals=monthly_totals,
        monthly_positive=monthly_positive,
        monthly_negative=monthly_negative,
        monthly_neutral=monthly_neutral,
        keyword_labels=keyword_labels,
        keyword_counts=keyword_counts
    )

    # Sentiment counts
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

    # Category-wise counts
    cursor.execute("""
        SELECT category, COUNT(*) AS total
        FROM feedback
        GROUP BY category
        ORDER BY total DESC
    """)
    category_data = cursor.fetchall()

    category_labels = [row["category"] for row in category_data]
    category_counts = [row["total"] for row in category_data]

    # Monthly feedback counts
    cursor.execute("""
        SELECT
            strftime('%Y-%m', created_at) AS month,
            COUNT(*) AS total,
            SUM(CASE WHEN sentiment = 'Positive' THEN 1 ELSE 0 END) AS positive,
            SUM(CASE WHEN sentiment = 'Negative' THEN 1 ELSE 0 END) AS negative,
            SUM(CASE WHEN sentiment = 'Neutral' THEN 1 ELSE 0 END) AS neutral
        FROM feedback
        WHERE created_at IS NOT NULL
        GROUP BY strftime('%Y-%m', created_at)
        ORDER BY month ASC
    """)

    monthly_data = cursor.fetchall()

    month_labels = [row["month"] for row in monthly_data]
    monthly_totals = [row["total"] for row in monthly_data]
    monthly_positive = [row["positive"] for row in monthly_data]
    monthly_negative = [row["negative"] for row in monthly_data]
    monthly_neutral = [row["neutral"] for row in monthly_data]

    conn.close()

    return render_template(
        'analysis.html',
        total=total,
        positive=positive,
        negative=negative,
        neutral=neutral,
        category_labels=category_labels,
        category_counts=category_counts,
        month_labels=month_labels,
        monthly_totals=monthly_totals,
        monthly_positive=monthly_positive,
        monthly_negative=monthly_negative,
        monthly_neutral=monthly_neutral
    )


# Initialize database
create_database()


if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)
