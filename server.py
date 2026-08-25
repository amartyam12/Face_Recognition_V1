import cv2
import numpy as np
import base64
import os
import time
import json
from send_email import email_send
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import uvicorn
from backend import FaceEngine
from pydantic import BaseModel

load_dotenv()  # Load environment variables from .env file

email_cooldowns = {}  # { "Username": timestamp }
unknown_cooldown = 0  # Timestamp tracker for unknown faces
COOLDOWN_SECONDS = 60  # 1 minute rate limit


class LoginRequest(BaseModel):
    password: str


ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD")

app = FastAPI()
engine = FaceEngine()
templates = Jinja2Templates(directory="templates")


@app.post("/api/admin-login")
async def admin_login(req: LoginRequest):
    if req.password == ADMIN_PASSWORD:
        return {"success": True}
    return {"success": False}


def decode_base64_to_cv2(b64_string):
    encoded_data = b64_string.split(",")[1]
    nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


def encode_cv2_to_base64(frame):
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/api/users")
async def get_users():
    return {"users": list(engine.face_db.keys())}


@app.delete("/api/users/{username}")
async def delete_user(username: str):
    success = engine.delete_user(username)
    return {"success": success}


# ==========================================
# WEBSOCKET: LIVE TRACKING (JSON + Email Cooldown)
# ==========================================
@app.websocket("/ws/track")
async def track_endpoint(websocket: WebSocket):
    await websocket.accept()
    global unknown_cooldown
    try:
        while True:
            message = await websocket.receive()
            if "bytes" in message:
                data = message["bytes"]
            elif "text" in message:
                data = base64.b64decode(message["text"].split(",")[1])
            else:
                continue

            nparr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is None:
                continue

            faces = engine.detect_faces(frame)
            current_time = time.time()
            results = []

            for face in faces:
                bbox = face.bbox.astype(int)
                x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]

                name, score = engine.match_face(face.embedding)

                # --- EMAIL TRIGGER & COOLDOWN LOGIC ---
                if name != "Unknown":
                    last_sent_time = email_cooldowns.get(name, 0)
                    if current_time - last_sent_time > COOLDOWN_SECONDS:
                        email_cooldowns[name] = current_time
                        try:
                            # Encode current frame to JPEG bytes for attachment
                            _, buffer = cv2.imencode('.jpg', frame)
                            frame_bytes = buffer.tobytes()
                            
                            email_send(name, frame_bytes)
                            print(f"Email alert sent for recognized user: {name}")
                        except Exception as e:
                            print(f"Failed to send email: {e}")
                            
                else:
                    # Cooldown for Unknown faces (e.g., 60 seconds so it doesn't spam your inbox)
                    if current_time - unknown_cooldown > COOLDOWN_SECONDS:
                        unknown_cooldown = current_time
                        try:
                            _, buffer = cv2.imencode('.jpg', frame)
                            frame_bytes = buffer.tobytes()
                            
                            email_send("Unknown", frame_bytes)
                            print("Email alert sent for Unknown person with photo attachment!")
                        except Exception as e:
                            print(f"Failed to send unknown email: {e}")
                # --------------------------------------

                results.append({
                    "box": [int(x1), int(y1), int(x2), int(y2)],
                    "name": name,
                    "score": float(score)
                })

            await websocket.send_text(json.dumps(results))

    except Exception as e:
        print(f"Client disconnected or error: {e}")


# ==========================================
# WEBSOCKET: 9-ANGLE TRAINING (Admin Page)
# ==========================================
@app.websocket("/ws/train/{username}")
async def train_endpoint(websocket: WebSocket, username: str):
    await websocket.accept()
    embeddings_list = []
    current_face = None

    # instructions = [
    #     "1. Look STRAIGHT at the camera",
    #     "2. Turn head slightly LEFT",
    #     "3. Turn head slightly RIGHT",
    #     "4. Look UP slightly",
    #     "5. Look DOWN slightly",
    #     "6. Turn head further LEFT",
    #     "7. Turn head further RIGHT",
    #     "8. Tilt head sideways",
    #     "9. One more neutral frontal look",
    # ]
    
    instructions = [
            "1. Look STRAIGHT at the camera",
            "2. Turn head LEFT",
            "3. Turn head RIGHT",
        ]

    try:
        # while len(embeddings_list) < 9:
        while len(embeddings_list) < 3:
            message = await websocket.receive()

            # Safely handle text commands (like "CAPTURE") vs binary frame blobs
            if "text" in message:
                data = message["text"]
                if data == "CAPTURE":
                    if current_face is not None:
                        embeddings_list.append(current_face.embedding)
                        # if len(embeddings_list) == 9:
                        if len(embeddings_list) == 3:
                            engine.save_new_user(username, embeddings_list)
                            await websocket.send_text("DONE")
                            break
                    continue
            elif "bytes" in message:
                data = message["bytes"]
                nparr = np.frombuffer(data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            else:
                continue

            if frame is None:
                continue

            faces = engine.detect_faces(frame)
            current_face = faces[0] if len(faces) > 0 else None

            if current_face is not None:
                bbox = current_face.bbox.astype(int)
                cv2.rectangle(
                    frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2
                )

            step = len(embeddings_list)
            cv2.putText(
                frame,
                # f"Step {step+1}/9: {instructions[step]}",
                f"Step {step+1}/3: {instructions[step]}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

            result_b64 = encode_cv2_to_base64(frame)
            await websocket.send_text(result_b64)

    except Exception as e:
        print(f"Training disconnected: {e}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
