
from flask import Flask, render_template
import sqlite3

app = Flask(__name__)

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
    cursor.execute("""
    INSERT INTO feedback (feedback, sentiment)
    VALUES (?, ?)
""", ("Teaching is very good", "Positive"))

    cursor.execute("""
    INSERT INTO feedback (feedback, sentiment)
    VALUES (?, ?)
""", ("WiFi is not working", "Negative"))

    cursor.execute("""
    INSERT INTO feedback (feedback, sentiment)
    VALUES (?, ?)
""", ("Classroom is average", "Neutral"))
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
        ORDER BY id DESC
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


if __name__ == '__main__':
    create_database()
    app.run(debug=True)
