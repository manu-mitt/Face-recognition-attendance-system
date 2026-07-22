import sqlite3
import os
from datetime import datetime

DB_NAME = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'attendance.db')

def get_db_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    # Enable foreign keys
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn

def init_db():
    """Initializes the database schema if it doesn't already exist."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create students table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            image_path TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    
    # Create attendance table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(name, date)
        );
    """)
    
    conn.commit()
    conn.close()

def add_student(name, image_path):
    """Registers a new student profile in the database."""
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO students (name, image_path) VALUES (?, ?);",
            (name.upper(), image_path)
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        # Student already exists or uniqueness constraint failed
        return False
    finally:
        conn.close()

def remove_student(name):
    """Deletes a student profile from the database."""
    name_upper = name.upper()
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM students WHERE name = ?;", (name_upper,))
    # We also remove matching attendance records? Or keep them?
    # Usually, keeping logs is better, but since it's cascade-like:
    # cursor.execute("DELETE FROM attendance WHERE name = ?;", (name_upper,))
    conn.commit()
    conn.close()

def get_students():
    """Retrieves all registered students."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT name, image_path, created_at FROM students ORDER BY name ASC;")
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def mark_attendance(name):
    """
    Logs attendance for a student.
    Returns:
        tuple: (success (bool), time_string (str))
        success is True if marked now, False if already marked today.
    """
    name_upper = name.upper()
    now = datetime.now()
    date_str = now.strftime('%Y-%m-%d')
    time_str = now.strftime('%H:%M:%S')
    
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO attendance (name, date, time) VALUES (?, ?, ?);",
            (name_upper, date_str, time_str)
        )
        conn.commit()
        return True, time_str
    except sqlite3.IntegrityError:
        # Already marked today
        # Let's get the marked time
        cursor.execute(
            "SELECT time FROM attendance WHERE name = ? AND date = ?;",
            (name_upper, date_str)
        )
        row = cursor.fetchone()
        existing_time = row['time'] if row else time_str
        return False, existing_time
    finally:
        conn.close()

def get_attendance_history(search_query="", start_date=None, end_date=None):
    """
    Queries attendance records with filters.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    query = "SELECT name, date, time, timestamp FROM attendance WHERE 1=1"
    params = []
    
    if search_query:
        query += " AND name LIKE ?"
        params.append(f"%{search_query.upper()}%")
        
    if start_date:
        query += " AND date >= ?"
        params.append(start_date)
        
    if end_date:
        query += " AND date <= ?"
        params.append(end_date)
        
    query += " ORDER BY date DESC, time DESC;"
    
    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]
