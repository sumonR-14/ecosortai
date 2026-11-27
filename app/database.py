import sqlite3
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "database", "ewaste.db")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they don't already exist. Safe to call every app startup."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            email TEXT PRIMARY KEY,
            name TEXT,
            total_points INTEGER DEFAULT 0,
            items_sorted INTEGER DEFAULT 0,
            joined_at TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT,
            item_class TEXT,
            points_awarded INTEGER,
            was_ai_correct INTEGER,
            confidence REAL,
            sorted_at TEXT,
            FOREIGN KEY (email) REFERENCES users (email)
        )
    """)

    conn.commit()
    conn.close()


def get_or_create_user(email, name=None):
    """Fetch user's current stats, creating a new record if they're new.
    If the user already exists but calls again with a new name, the name is updated."""
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("SELECT * FROM users WHERE email = ?", (email,))
    user = cur.fetchone()

    if user is None:
        cur.execute(
            "INSERT INTO users (email, name, total_points, items_sorted, joined_at) VALUES (?, ?, 0, 0, ?)",
            (email, name, datetime.now().isoformat())
        )
        conn.commit()
        total_points, items_sorted, stored_name = 0, 0, name
    else:
        total_points, items_sorted, stored_name = user["total_points"], user["items_sorted"], user["name"]
        # Update name if a new one was provided and differs from what's stored
        if name and name != stored_name:
            cur.execute("UPDATE users SET name = ? WHERE email = ?", (name, email))
            conn.commit()
            stored_name = name

    conn.close()
    return total_points, items_sorted, stored_name


def add_points(email, points, item_class, was_ai_correct, confidence):
    """Award points to a user and log the sorting event to history."""
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        UPDATE users
        SET total_points = total_points + ?, items_sorted = items_sorted + 1
        WHERE email = ?
    """, (points, email))

    cur.execute("""
        INSERT INTO history (email, item_class, points_awarded, was_ai_correct, confidence, sorted_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (email, item_class, points, int(was_ai_correct), confidence, datetime.now().isoformat()))

    conn.commit()
    conn.close()


def get_user_stats(email):
    """Re-fetch the latest points/items count for a user (used to refresh sidebar after an update)."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT total_points, items_sorted FROM users WHERE email = ?", (email,))
    user = cur.fetchone()
    conn.close()
    if user:
        return user["total_points"], user["items_sorted"]
    return 0, 0


def get_leaderboard(limit=5):
    """Top N users by total points — for the leaderboard display."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT email, name, total_points, items_sorted FROM users
        ORDER BY total_points DESC LIMIT ?
    """, (limit,))
    rows = cur.fetchall()
    conn.close()
    return rows


def get_class_counts(email):
    """How many items of each class a user has sorted — used to total their CO2e impact."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT item_class, COUNT(*) AS n FROM history
        WHERE email = ? GROUP BY item_class
    """, (email,))
    rows = cur.fetchall()
    conn.close()
    return {row["item_class"]: row["n"] for row in rows}


def reset_user_points(email):
    """Set a user's points and sorted-items count to zero and clear their history.
    The account itself (name/email) is kept."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM history WHERE email = ?", (email,))
    cur.execute("UPDATE users SET total_points = 0, items_sorted = 0 WHERE email = ?", (email,))
    conn.commit()
    conn.close()


def delete_user(email):
    """Permanently remove a user and all of their history."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM history WHERE email = ?", (email,))
    cur.execute("DELETE FROM users WHERE email = ?", (email,))
    conn.commit()
    conn.close()
