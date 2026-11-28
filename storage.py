"""Local card archive; migrate the original singleton without losing its payload."""
import json
import sqlite3
from pathlib import Path
from uuid import uuid4

DB_PATH = Path(__file__).parent / "data" / "cards.sqlite3"


def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    with connection:
        connection.execute("CREATE TABLE IF NOT EXISTS card_archive (id TEXT PRIMARY KEY, payload TEXT NOT NULL, updated_at TEXT NOT NULL)")
        connection.execute("CREATE TABLE IF NOT EXISTS migrations (name TEXT PRIMARY KEY)")
        if not connection.execute("SELECT 1 FROM migrations WHERE name='archive'").fetchone():
            legacy = connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='cards'").fetchone()
            if legacy:
                for (payload,) in connection.execute("SELECT payload FROM cards"):
                    card = json.loads(payload)
                    card.setdefault("id", str(uuid4()))
                    connection.execute("INSERT OR IGNORE INTO card_archive VALUES (?, ?, strftime('%Y-%m-%dT%H:%M:%fZ','now'))", (card["id"], json.dumps(card, ensure_ascii=False)))
            connection.execute("INSERT INTO migrations VALUES ('archive')")
    return connection


def list_cards():
    connection = connect()
    try:
        return [json.loads(row[0]) for row in connection.execute("SELECT payload FROM card_archive ORDER BY updated_at DESC, rowid DESC")]
    finally:
        connection.close()


def load_card(card_id=None):
    if card_id is None:
        cards = list_cards()
        return cards[0] if cards else None
    connection = connect()
    try:
        row = connection.execute("SELECT payload FROM card_archive WHERE id=?", (card_id,)).fetchone()
        return json.loads(row[0]) if row else None
    finally:
        connection.close()


def save_card(card):
    connection = connect()
    try:
        with connection:
            connection.execute("INSERT INTO card_archive VALUES (?, ?, strftime('%Y-%m-%dT%H:%M:%fZ','now')) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at", (card["id"], json.dumps(card, ensure_ascii=False)))
    finally:
        connection.close()
