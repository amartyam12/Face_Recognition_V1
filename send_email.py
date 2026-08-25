import resend
from dotenv import load_dotenv
import os

load_dotenv()  

resend.api_key = os.getenv("EMAIL_KEY")

def email_send(username):  # Accepts the name dynamically
  r = resend.Emails.send({
    "from": os.getenv("SENDER_EMAIL"),
    "to": os.getenv("RECEIVER_EMAIL"),
    "subject": f"Alert: {username} detected!",
    "html": f"<p>Hello, <strong>{username}</strong> was just recognized in front of the camera!</p>"
  })
  return r


