import cv2
import pickle
import numpy as np
import os
from insightface.app import FaceAnalysis


def compute_similarity(embedding1, embedding2):
    dot_product = np.dot(embedding1, embedding2)
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)
    return dot_product / (norm1 * norm2)


DATABASE_FILE = "registered_faces/face_database.pkl"

print("Loading face database...")
if not os.path.exists(DATABASE_FILE):
    print(f"[ERROR] Could not find {DATABASE_FILE}. Run register_profile.py first.")
    exit()

# Load the single dictionary containing everyone
with open(DATABASE_FILE, "rb") as f:
    face_db = pickle.load(f)

print(f"Successfully loaded {len(face_db)} profiles from database.\n")

print("Booting InsightFace with Intel OpenVINO acceleration (NPU)...")
providers = ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
provider_options = [{"device_type": "NPU"}, {}]
# provider_options = [{'device_type': 'CPU'}, {}]
# provider_options = [{'device_type': 'CPU'}, {}]

app = FaceAnalysis(
    name="buffalo_l", providers=providers, provider_options=provider_options
)
app.prepare(ctx_id=0, det_size=(640, 640))
print("Model pipeline ready!\n")

cap = cv2.VideoCapture(0)
THRESHOLD = 0.45

print("Starting live tracking... Press 'Q' in the video window to stop.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Camera feed disconnected.")
        break

    live_faces = app.get(frame)

    for face in live_faces:
        bbox = face.bbox.astype(int)
        x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]

        best_match_name = "Unknown"
        best_score = 0.0

        # Loop through the dictionary items (name and mathematical array)
        for name, profile_embedding in face_db.items():
            sim = compute_similarity(face.embedding, profile_embedding)

            if sim > best_score:
                best_score = sim
                best_match_name = name

        if best_score > THRESHOLD:
            label = f"{best_match_name} ({best_score:.2f})"
            color = (0, 255, 0)
        else:
            label = f"Unknown ({best_score:.2f})"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1)
        cv2.putText(
            frame,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

    cv2.imshow("Multi-Person Database Tracker", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
