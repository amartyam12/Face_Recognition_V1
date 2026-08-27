import resend
from dotenv import load_dotenv
import os
import traceback

load_dotenv()  

resend.api_key = os.getenv("EMAIL_KEY")

def email_send(username, frame_bytes=None):
    # We put the try block INSIDE the function so the background thread cannot swallow the error
    try:
        params = {
            "from": os.getenv("SENDER_EMAIL"),
            "to": os.getenv("RECEIVER_EMAIL"),
        }
        
        if username == "Unknown":
            params["subject"] = "🚨 Security Alert: Unknown Person Detected!"
            params["html"] = "<p>An unknown person was just detected by your camera. See attached photo:</p>"
            print("⏳ Attempting to upload photo and send Intruder email...")
            
            if frame_bytes:
                # The Resend Python SDK requires raw bytes to be converted to a list
                params["attachments"] = [
                    {
                        "filename": "unknown_intruder.jpg",
                        "content": list(frame_bytes) 
                    }
                ]
        else:
            params["subject"] = f"Alert: {username} detected!"
            params["html"] = f"<p>Hello, <strong>{username}</strong> was just recognized in front of the camera!</p>"
            print(f"⏳ Attempting to send text email for: {username}")

        # Send the email
        r = resend.Emails.send(params)
        print(f"✅ Success! Email delivered securely to {params['to']}")
        return r

    except Exception as e:
        # If the multi-device setup hits a rate limit, or the attachment fails, it will print here!
        print("\n======================================")
        print(f"❌ CRITICAL EMAIL ERROR:")
        print(f"{e}")
        print("======================================\n")