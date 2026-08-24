import cv2
import numpy as np
import base64
import os
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import uvicorn
from backend import FaceEngine
from pydantic import BaseModel

# 1. Define the password request format
class LoginRequest(BaseModel):
    password: str

load_dotenv()  # Load environment variables from .env file
# 2. Set your secret admin password here!
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD")

app = FastAPI()
engine = FaceEngine()
templates = Jinja2Templates(directory="templates")


# 3. Add the login route (Put this above your WebSockets)
@app.post("/api/admin-login")
async def admin_login(req: LoginRequest):
    if req.password == ADMIN_PASSWORD:
        return {"success": True}
    return {"success": False}

# Helper: Convert JS Base64 string to OpenCV Frame
def decode_base64_to_cv2(b64_string):
    encoded_data = b64_string.split(',')[1]
    nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)

# Helper: Convert OpenCV Frame to JS Base64 string
def encode_cv2_to_base64(frame):
    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 60]) # Compressed for network speed
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode('utf-8')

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
# WEBSOCKET: LIVE TRACKING (Client Page)
# ==========================================
# @app.websocket("/ws/track")
# async def track_endpoint(websocket: WebSocket):
#     await websocket.accept()
#     try:
#         while True:
#             # data = await websocket.receive_text()
#             # frame = decode_base64_to_cv2(data)
#             # Receive raw binary bytes instead of text
#             data = await websocket.receive_bytes()
            
#             # Decode the raw bytes directly into an OpenCV frame
#             nparr = np.frombuffer(data, np.uint8)
#             frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
#             faces = engine.detect_faces(frame)
#             results = []
            
#             for face in faces:
#                 bbox = face.bbox.astype(int)
#                 x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                
#                 name, score = engine.match_face(face.embedding)
                
#                 results.append({
#                     "box": [int(x1), int(y1), int(x2), int(y2)],
#                     "name": name,
#                     "score": float(score)
#                 })
            
#             # Send just the coordinates back as lightweight text, not an image!
#             await websocket.send_text(json.dumps(results))
            
#     except Exception as e:
#         print("Client disconnected.")

# ==========================================
# WEBSOCKET: LIVE TRACKING (Image Streaming)
# ==========================================
@app.websocket("/ws/track")
async def track_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_bytes()
            nparr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            faces = engine.detect_faces(frame)
            for face in faces:
                bbox = face.bbox.astype(int)
                x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                
                name, score = engine.match_face(face.embedding)
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{name} ({score:.2f})", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Send processed image back
            result_b64 = encode_cv2_to_base64(frame)
            await websocket.send_text(result_b64)
    except Exception as e:
        print("Client disconnected.")

# ==========================================
# WEBSOCKET: 9-ANGLE TRAINING (Admin Page)
# ==========================================
@app.websocket("/ws/train/{username}")
async def train_endpoint(websocket: WebSocket, username: str):
    await websocket.accept()
    embeddings_list = []
    instructions = [
        "1. Look STRAIGHT at the camera", "2. Turn head slightly LEFT",
        "3. Turn head slightly RIGHT", "4. Look UP slightly",
        "5. Look DOWN slightly", "6. Turn head further LEFT",
        "7. Turn head further RIGHT", "8. Tilt head sideways",
        "9. One more neutral frontal look"
    ]
    
    try:
        while len(embeddings_list) < 9:
            data = await websocket.receive_text()
            
            # The client sends a special JSON if the "Capture" button is clicked
            if data == "CAPTURE":
                if current_face is not None:
                    embeddings_list.append(current_face.embedding)
                    if len(embeddings_list) == 9:
                        engine.save_new_user(username, embeddings_list)
                        await websocket.send_text("DONE")
                        break
                continue
            
            # Otherwise, it's just a normal video frame
            frame = decode_base64_to_cv2(data)
            faces = engine.detect_faces(frame)
            current_face = faces[0] if len(faces) > 0 else None
            
            if current_face is not None:
                bbox = current_face.bbox.astype(int)
                cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
            
            # Overlay instruction text
            step = len(embeddings_list)
            cv2.putText(frame, f"Step {step+1}/9: {instructions[step]}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            result_b64 = encode_cv2_to_base64(frame)
            await websocket.send_text(result_b64)
    except Exception as e:
        print("Training disconnected.")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)