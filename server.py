import cv2
import numpy as np
import base64
import os
import time
import json
import asyncio
from send_email import email_send
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import uvicorn
from backend import FaceEngine
from pydantic import BaseModel
from typing import Optional

load_dotenv()  # Load environment variables from .env file

# --- GLOBAL SYSTEM SETTINGS & TRACKERS ---
email_service_enabled = False  # Default OFF
unknown_email_enabled = False  # Default OFF

email_cooldowns = {}
unknown_cooldown = 0
COOLDOWN_SECONDS = 60

# Track movement states: { "Username": { "anchor": "LEFT/RIGHT", "last_transition_time": 0 } }
door_states = {}
latest_movement_log = "System Started. Waiting for movement..."


def log_movement_event(name, direction_str):
    global latest_movement_log
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"[{timestamp}] {name} moved {direction_str}"

    with open("movement.log", "a") as f:
        f.write(log_entry + "\n")

    latest_movement_log = log_entry
    print(f"[MOVEMENT LOG] {log_entry}")


class LoginRequest(BaseModel):
    password: str


class SettingsRequest(BaseModel):
    email_service_enabled: Optional[bool] = None
    unknown_email_enabled: Optional[bool] = None


ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD")

app = FastAPI()
engine = FaceEngine()
templates = Jinja2Templates(directory="templates")


@app.post("/api/admin-login")
async def admin_login(req: LoginRequest):
    if req.password == ADMIN_PASSWORD:
        return {"success": True}
    return {"success": False}


@app.get("/api/settings")
async def get_settings():
    return {
        "email_service_enabled": email_service_enabled,
        "unknown_email_enabled": unknown_email_enabled,
    }


@app.post("/api/settings")
async def update_settings(req: SettingsRequest):
    global email_service_enabled, unknown_email_enabled
    if req.email_service_enabled is not None:
        email_service_enabled = req.email_service_enabled
    if req.unknown_email_enabled is not None:
        unknown_email_enabled = req.unknown_email_enabled
    return {"success": True}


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
# WEBSOCKET: LIVE TRACKING (Wide Dual-Line Logic)
# ==========================================
@app.websocket("/ws/track")
async def track_endpoint(websocket: WebSocket):
    await websocket.accept()
    global unknown_cooldown, latest_movement_log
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

            # Push heavy AI detection to background thread
            faces = await asyncio.to_thread(engine.detect_faces, frame)
            current_time = time.time()
            results = []

            # Define the two virtual lines pushed to the edges (10% and 90% of the frame width)
            frame_height, frame_width = frame.shape[:2]
            line_screen_right = frame_width * 0.10  
            line_screen_left = frame_width * 0.90  

            for face in faces:
                bbox = face.bbox.astype(int)
                x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                
                # Push heavy embedding math to background thread
                name, score = await asyncio.to_thread(engine.match_face, face.embedding)

                # --- BACKGROUND EMAIL LOGIC ---
                if email_service_enabled:
                    if name != "Unknown":
                        last_sent_time = email_cooldowns.get(name, 0)
                        if current_time - last_sent_time > COOLDOWN_SECONDS:
                            email_cooldowns[name] = current_time
                            try:
                                # ONLY send the name, NO image processing for known users
                                asyncio.create_task(asyncio.to_thread(email_send, name))
                                print(f"📧 Triggered text-only recognition email for {name}...")
                            except Exception as e:
                                print(f"❌ Email Error: {e}")
                    else:
                        if unknown_email_enabled:
                            if current_time - unknown_cooldown > COOLDOWN_SECONDS:
                                unknown_cooldown = current_time
                                try:
                                    # Process and attach the photo for unknown intruders
                                    _, buffer = cv2.imencode('.jpg', frame)
                                    asyncio.create_task(asyncio.to_thread(email_send, "Unknown", buffer.tobytes()))
                                    print(f"🚨 Triggered Intruder Alert email with photo...")
                                except Exception as e:
                                    print(f"❌ Email Error: {e}")

                # --- WIDE DUAL-LINE TRIPWIRE LOGIC ---
                center_x = (x1 + x2) / 2

                # Check current zone based on mirrored video screen logic
                if center_x > line_screen_left:
                    current_zone = "LEFT"
                elif center_x < line_screen_right:
                    current_zone = "RIGHT"
                else:
                    current_zone = "CENTER"

                # Initialize user state if they just appeared
                if name not in door_states:
                    door_states[name] = {
                        "anchor": current_zone,
                        "last_transition_time": 0,
                    }

                user_state = door_states[name]

                # If they enter a new outer zone (Left or Right) that is different from their anchor
                if (
                    current_zone in ["LEFT", "RIGHT"]
                    and current_zone != user_state["anchor"]
                ):
                    # Debounce: Ensure they committed to crossing for 0.8 seconds
                    if current_time - user_state["last_transition_time"] > 0.8:

                        # We only log full crossings (LEFT -> RIGHT or RIGHT -> LEFT)
                        if user_state["anchor"] in ["LEFT", "RIGHT"]:
                            log_movement_event(
                                name, f"from {user_state['anchor']} to {current_zone}"
                            )

                        # Lock in their new anchor zone
                        user_state["anchor"] = current_zone
                        user_state["last_transition_time"] = current_time

                action_status = f"Zone: {current_zone}"

                results.append(
                    {
                        "box": [int(x1), int(y1), int(x2), int(y2)],
                        "name": name,
                        "score": float(score),
                        "direction": action_status,
                    }
                )

            payload = {"faces": results, "latest_log": latest_movement_log}
            await websocket.send_text(json.dumps(payload))

    except Exception as e:
        print(f"Client disconnected or error: {e}")


# ==========================================
# WEBSOCKET: 9-ANGLE TRAINING
# ==========================================
@app.websocket("/ws/train/{username}")
async def train_endpoint(websocket: WebSocket, username: str):
    await websocket.accept()
    embeddings_list = []
    current_face = None
    instructions = [
        "1. Look STRAIGHT at the camera",
        "2. Turn head slightly LEFT",
        "3. Turn head slightly RIGHT",
        "4. Look UP slightly",
        "5. Look DOWN slightly",
        "6. Turn head further LEFT",
        "7. Turn head further RIGHT",
        "8. Tilt head sideways",
        "9. One more neutral frontal look",
    ]

    try:
        while len(embeddings_list) < 9:
            message = await websocket.receive()
            if "text" in message:
                data = message["text"]
                if data == "CAPTURE":
                    if current_face is not None:
                        embeddings_list.append(current_face.embedding)
                        if len(embeddings_list) == 9:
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
                
            # Use await to match async execution format
            faces = await asyncio.to_thread(engine.detect_faces, frame)
            current_face = faces[0] if len(faces) > 0 else None

            if current_face is not None:
                bbox = current_face.bbox.astype(int)
                cv2.rectangle(
                    frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2
                )

            step = len(embeddings_list)
            cv2.putText(
                frame,
                f"Step {step+1}/9: {instructions[step]}",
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