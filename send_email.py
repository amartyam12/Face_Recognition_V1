# import resend
# from dotenv import load_dotenv
# import os

# load_dotenv()  

# resend.api_key = os.getenv("EMAIL_KEY")

# def email_send(username): 
#   r = resend.Emails.send({
#     "from": os.getenv("SENDER_EMAIL"),
#     "to": os.getenv("RECEIVER_EMAIL"),
#     "subject": f"Alert: {username} detected!",
#     "html": f"<p>Hello, <strong>{username}</strong> was just recognized in front of the camera!</p>"
#   })
#   return r


import resend
from dotenv import load_dotenv
import os
import base64

load_dotenv()  

resend.api_key = os.getenv("EMAIL_KEY")

def email_send(username, frame_bytes=None):
    params = {
        "from": os.getenv("SENDER_EMAIL"),
        "to": os.getenv("RECEIVER_EMAIL"),
    }
    
    if username == "Unknown":
        params["subject"] = "🚨 Security Alert: Unknown Person Detected!"
        params["html"] = "<p>An unknown person was just detected by your camera. See attached photo:</p>"
        print("Sending email for unknown intruder detected.")
        
        if frame_bytes:
            # Convert frame bytes to base64 for Resend attachment format
            encoded_image = base64.b64encode(frame_bytes).decode("utf-8")
            params["attachments"] = [
                {
                    "filename": "unknown_intruder.jpg",
                    "content": encoded_image
                }
            ]
    else:
        params["subject"] = f"Alert: {username} detected!"
        params["html"] = f"<p>Hello, <strong>{username}</strong> was just recognized in front of the camera!</p>"
        print(f"Sending email for recognized user: {username}")
        
        # if frame_bytes:
        #     encoded_image = base64.b64encode(frame_bytes).decode("utf-8")
        #     params["attachments"] = [
        #         {
        #             "filename": f"{username}.jpg",
        #             "content": encoded_image
        #         }
        #     ]

    r = resend.Emails.send(params)
    return r