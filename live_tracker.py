import cv2
import pickle
import numpy as np
import os
from insightface.app import FaceAnalysis

# ==========================================
# 1. HELPER FUNCTION: COSINE SIMILARITY
# ==========================================
def compute_similarity(embedding1, embedding2):
    """
    Computes cosine similarity between two 512-d embeddings.
    Since ArcFace embeddings are normalized, dot product gives the score.
    """
    dot_product = np.dot(embedding1, embedding2)
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)
    return dot_product / (norm1 * norm2)

# ==========================================
# 2. LOAD MASTER PROFILE (.pkl)
# ==========================================
PROFILE_PATH = "registered_faces/my_master_profile.pkl"

if not os.path.exists(PROFILE_PATH):
    print(f"[ERROR] Could not find profile at '{PROFILE_PATH}'")
    print("Please run 'python register_profile.py' first to build your 9-angle profile.")
    exit()

print(f"Loading master profile from {PROFILE_PATH}...")
with open(PROFILE_PATH, "rb") as f:
    user_data = pickle.load(f)

USER_NAME = user_data["name"]
my_embedding = user_data["embedding"]
print(f"Successfully loaded profile for: {USER_NAME}\n")

# ==========================================
# 3. INITIALIZE INTEL OPENVINO INFERENCE
# ==========================================
print("Booting InsightFace with Intel OpenVINO acceleration...")
providers = ['OpenVINOExecutionProvider', 'CPUExecutionProvider']
# provider_options = [{'device_type': 'GPU'}, {}]  # For GPU use
# provider_options = [{'device_type': 'NPU'}, {}]  # For NPU use
provider_options = [{'device_type': 'CPU'}, {}]  # For CPU use
app = FaceAnalysis(name='buffalo_l', providers=providers, provider_options=provider_options)
app.prepare(ctx_id=0, det_size=(640, 640))
print("Model pipeline ready!\n")

# ==========================================
# 4. LIVE WEBCAM TRACKING
# ==========================================
# 0 targets your laptop's integrated camera
cap = cv2.VideoCapture(0)

# 0.40 to 0.45 is optimal for multi-angle averaged ArcFace embeddings
THRESHOLD = 0.45

print("Starting live tracking... Press 'Q' in the video window to stop.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Camera feed disconnected.")
        break

    # Detect all faces present in the live frame
    live_faces = app.get(frame)

    # Process every detected face in the view
    for face in live_faces:
        bbox = face.bbox.astype(int)
        x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]

        # Compare live face embedding against the master embedding
        similarity = compute_similarity(face.embedding, my_embedding)

        if similarity > THRESHOLD:
            label = f"{USER_NAME} ({similarity:.2f})"
            color = (0, 255, 0)  # Green box for match
        else:
            label = f"Unknown ({similarity:.2f})"
            color = (0, 0, 255)  # Red box for unrecognized person

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label background pill for readable text
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        cv2.rectangle(
            frame,
            (x1, y1 - text_height - 10),
            (x1 + text_width, y1),
            color,
            -1
        )
        cv2.putText(
            frame,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

    # Display video stream
    cv2.imshow("Live Face Tracker (Press 'Q' to quit)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("Tracking session ended.")