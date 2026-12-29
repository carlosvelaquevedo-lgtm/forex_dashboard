import hmac
import time

import streamlit as st

import settings


def require_login() -> None:
    """Stop the page until the right password is typed. With no password set, nobody gets in."""
    if st.session_state.get("ok"):
        return
    st.title("Forex signals")
    password = settings.get("APP", "password")
    if not password:
        st.error("Set a dashboard password first: `password` under `[APP]` in secrets.toml, or `APP_PASSWORD`.")
        st.stop()
    with st.form("login"):
        typed = st.text_input("Password", type="password")
        if st.form_submit_button("Log in"):
            if hmac.compare_digest(typed.encode(), str(password).encode()):
                st.session_state.ok = True
                st.rerun()
            time.sleep(2)
            st.error("Wrong password")
    st.stop()
