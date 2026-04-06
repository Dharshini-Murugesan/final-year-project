"""
twilio_alert.py
Sends SMS and/or WhatsApp alert to guardian when drowsiness is detected.
Requires: pip install twilio
"""

import threading
import time
from datetime import datetime

try:
    from twilio.rest import Client
    TWILIO_AVAILABLE = True
except ImportError:
    TWILIO_AVAILABLE = False
    print("[WARN] Twilio not installed. Run: pip install twilio")

# ─────────────────────────────────────────────────────────
# CONFIGURE THESE WITH YOUR TWILIO CREDENTIALS
# ─────────────────────────────────────────────────────────
ACCOUNT_SID   = os.getenv("TWILIO_SID")   # From twilio.com/console
AUTH_TOKEN    = os.getenv("TWILIO_AUTH")                # From twilio.com/console
FROM_NUMBER   = os.getenv("TWILIO_FROM")                         # Your Twilio phone number
TO_NUMBER     = os.getenv("TWILIO_TO")                      # Guardian's phone (with country code)

# WhatsApp (optional) — enable Twilio WhatsApp sandbox first
WHATSAPP_FROM = "whatsapp:+14155238886"                # Twilio sandbox number
WHATSAPP_TO   = f"whatsapp:{TO_NUMBER}"                # Guardian's WhatsApp

# Alert settings
ALERT_COOLDOWN_SEC = 60      # Don't resend alert more than once per minute
SEND_SMS       = True        # Set False to disable SMS
SEND_WHATSAPP  = False       # Set True to enable WhatsApp (needs sandbox setup)
DRIVER_NAME    = "Dharshini"    # Personalize the message
# ─────────────────────────────────────────────────────────


class TwilioAlert:
    def __init__(self):
        self.last_sent_time = 0
        self.alert_count = 0
        self._lock = threading.Lock()

        if not TWILIO_AVAILABLE:
            self.client = None
            return

        if "xxxx" in ACCOUNT_SID or "your_auth" in AUTH_TOKEN:
            print("[WARN] Twilio credentials not configured in twilio_alert.py")
            self.client = None
            return

        try:
            self.client = Client(ACCOUNT_SID, AUTH_TOKEN)
            print("[INFO] Twilio alert system ready.")
        except Exception as e:
            print(f"[ERROR] Twilio init failed: {e}")
            self.client = None

    def trigger(self):
        """
        Call this when drowsiness is detected.
        Sends alert in a background thread so it doesn't block the video feed.
        Respects cooldown to avoid spamming.
        """
        with self._lock:
            now = time.time()
            if now - self.last_sent_time < ALERT_COOLDOWN_SEC:
                return   # Still in cooldown window
            self.last_sent_time = now
            self.alert_count += 1

        t = threading.Thread(target=self._send, args=(self.alert_count,), daemon=True)
        t.start()

    def _send(self, count):
        timestamp = datetime.now().strftime("%I:%M %p")
        msg = (
            f"DROWSINESS ALERT #{count}\n"
            f"{DRIVER_NAME} appears to be drowsy!\n"
            f"Time: {timestamp}\n"
            f"Please check on them immediately.\n"
            f"-- Smart Driver Monitor"
        )

        if self.client is None:
            print(f"[ALERT SIMULATION] Would send:\n{msg}")
            return

        # Send SMS
        if SEND_SMS:
            try:
                message = self.client.messages.create(
                    body=msg,
                    from_=FROM_NUMBER,
                    to=TO_NUMBER,
                )
                print(f"[INFO] SMS sent! SID: {message.sid}")
            except Exception as e:
                print(f"[ERROR] SMS failed: {e}")

        # Send WhatsApp
        if SEND_WHATSAPP:
            try:
                message = self.client.messages.create(
                    body=msg,
                    from_=WHATSAPP_FROM,
                    to=WHATSAPP_TO,
                )
                print(f"[INFO] WhatsApp sent! SID: {message.sid}")
            except Exception as e:
                print(f"[ERROR] WhatsApp failed: {e}")
