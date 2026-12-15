"""Community Cloud entry point with a private archive per Streamlit session."""
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import streamlit as st

from src.storage import session_db


if "_archive" not in st.session_state:
    st.session_state["_archive"] = TemporaryDirectory(prefix="clinic-")
token = session_db.set(Path(st.session_state["_archive"].name) / "cards.sqlite3")
try:
    runpy.run_path(str(Path(__file__).with_name("app.py")))
finally:
    session_db.reset(token)
