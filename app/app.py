"""NBA shot efficiency app.

    cd app
    streamlit run app.py

Reads the tables built by model/build_tables.py from ../tables, falling back to the published copy in
../app_data (or set NBA_TABLES).
"""
import streamlit as st

st.set_page_config(page_title="Shot efficiency", page_icon="🏀", layout="wide")

pages = {
    "player": st.Page("views/player.py", title="Player", icon=":material/person:", default=True),
    "team": st.Page("views/team.py", title="Team", icon=":material/groups:"),
    "leaderboard": st.Page("views/leaderboard.py", title="Leaderboard", icon=":material/leaderboard:"),
    "compare": st.Page("views/compare.py", title="Compare", icon=":material/compare_arrows:"),
    "about": st.Page("views/about.py", title="How it works", icon=":material/info:"),
}
st.session_state["pages"] = pages
st.navigation(list(pages.values()), position="top").run()
