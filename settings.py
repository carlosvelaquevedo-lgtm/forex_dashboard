"""Credentials and switches: environment variables first, then .streamlit/secrets.toml.

Shared by the dashboard and the worker. Values are never printed or logged.
"""
import os
import tomllib
from pathlib import Path

SECRETS_FILE = Path(__file__).parent / ".streamlit" / "secrets.toml"

ENV = {
    ("OANDA", "access_token"): "OANDA_TOKEN",
    ("OANDA", "account_id"): "OANDA_ACCOUNT_ID",
    ("OANDA", "environment"): "OANDA_ENVIRONMENT",
    ("APP", "password"): "APP_PASSWORD",
    ("APP", "account_size_usd"): "ACCOUNT_SIZE_USD",
    ("APP", "db_path"): "FOREX_DB",
    ("TELEGRAM", "bot_token"): "TELEGRAM_BOT_TOKEN",
    ("TELEGRAM", "chat_id"): "TELEGRAM_CHAT_ID",
    ("WEBHOOK", "url"): "ALERT_WEBHOOK_URL",
    ("EMAIL", "sender_email"): "EMAIL_SENDER",
    ("EMAIL", "sender_password"): "EMAIL_PASSWORD",
    ("EMAIL", "receiver_emails"): "EMAIL_RECEIVERS",
    ("EMAIL", "smtp_server"): "SMTP_SERVER",
    ("EMAIL", "smtp_port"): "SMTP_PORT",
}


def get(section: str, key: str, default=None):
    env = os.environ.get(ENV.get((section, key), ""))
    if env:
        return env
    if SECRETS_FILE.exists():
        with SECRETS_FILE.open("rb") as f:
            value = tomllib.load(f).get(section, {}).get(key)
        if value not in (None, ""):
            return value
    return default


def db_path() -> str:
    return str(get("APP", "db_path", Path(__file__).parent / "signals.db"))


def account_size() -> float:
    return float(get("APP", "account_size_usd", 10000))
