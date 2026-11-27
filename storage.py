"""Persist one personal demonstration card in a local SQLite database."""

import json
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "data" / "cards.sqlite3"


def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.execute("CREATE TABLE IF NOT EXISTS cards (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
    return connection


def load_card():
    connection = connect()
    try:
        row = connection.execute("SELECT payload FROM cards WHERE id = 1").fetchone()
        return json.loads(row[0]) if row else None
    finally:
        connection.close()


def save_card(card):
    connection = connect()
    try:
        with connection:
            connection.execute(
                "INSERT INTO cards (id, payload) VALUES (1, ?) "
                "ON CONFLICT(id) DO UPDATE SET payload = excluded.payload",
                (json.dumps(card, ensure_ascii=False),),
            )
    finally:
        connection.close()
