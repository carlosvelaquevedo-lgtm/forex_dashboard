"""Telegram, webhook (n8n and similar) and email. Every channel that is set up gets each alert."""
import logging
import smtplib
from email.message import EmailMessage

import requests

import settings

log = logging.getLogger(__name__)


def _telegram(text, _payload):
    token, chat = settings.get("TELEGRAM", "bot_token"), settings.get("TELEGRAM", "chat_id")
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", json={"chat_id": chat, "text": text}, timeout=15)
    return r.ok


def _webhook(text, payload):
    return requests.post(settings.get("WEBHOOK", "url"), json={"text": text} | payload, timeout=15).ok


def _email(text, _payload):
    to = settings.get("EMAIL", "receiver_emails")
    m = EmailMessage()
    m["Subject"], m["From"] = text.splitlines()[0], settings.get("EMAIL", "sender_email")
    m["To"] = to if isinstance(to, str) else ", ".join(to)
    m.set_content(text)
    with smtplib.SMTP(settings.get("EMAIL", "smtp_server", "smtp.gmail.com"),
                      int(settings.get("EMAIL", "smtp_port", 587)), timeout=20) as s:
        s.starttls()
        s.login(settings.get("EMAIL", "sender_email"), settings.get("EMAIL", "sender_password"))
        s.send_message(m)
    return True


CHANNELS = {
    "telegram": (_telegram, [("TELEGRAM", "bot_token"), ("TELEGRAM", "chat_id")]),
    "webhook": (_webhook, [("WEBHOOK", "url")]),
    "email": (_email, [("EMAIL", "sender_email"), ("EMAIL", "sender_password"), ("EMAIL", "receiver_emails")]),
}


def configured() -> list[str]:
    return [n for n, (_, keys) in CHANNELS.items() if all(settings.get(*k) for k in keys)]


def send(text: str, payload: dict | None = None) -> str:
    """'sent' if any channel took it, 'none' if no channel is set up, 'unknown' if one timed out, else 'failed'.

    An 'unknown' alert is not retried, because it may have arrived. Error details are not logged:
    they can contain the bot token or webhook address.
    """
    names, results = configured(), []
    for n in names:
        try:
            results.append("sent" if CHANNELS[n][0](text, payload or {}) else "failed")
        except (requests.Timeout, TimeoutError):
            results.append("unknown")
        except Exception as e:
            log.warning("%s alert failed: %s", n, type(e).__name__)
            results.append("failed")
    if not names:
        return "none"
    return next((r for r in ("sent", "unknown") if r in results), "failed")
