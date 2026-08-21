import cv2
import pickle
import numpy as np
from insightface.app import FaceAnalysis

USER_NAME = "Amartya"  #give the usr name here, it will be used to save the profile in a .pkl file
SAVE_FILE = "registered_faces/trained_profile.pkl"

print("Booting up InsightFace on Intel OpenVINO...")

# 1. Initialize our OpenVINO Hardware-Accelerated Pipeline
providers = ['OpenVINOExecutionProvider', 'CPUExecutionProvider']
# provider_options = [{'device_type': 'GPU'}, {}]  # For GPU Use
# provider_options = [{'device_type': 'NPU'}, {}]  # For NPU Use
provider_options = [{'device_type': 'CPU'}, {}]  # For CPU Use
app = FaceAnalysis(name='buffalo_l', providers=providers, provider_options=provider_options)
app.prepare(ctx_id=0, det_size=(640, 640))

cap = cv2.VideoCapture(0)
embeddings_list = []

instructions = [
    "1. Look STRAIGHT at the camera (Press 'C')",
    "2. Turn your head slightly LEFT (Press 'C')",
    "3. Turn your head slightly RIGHT (Press 'C')",
    "4. Look UP slightly (Press 'C')",
    "5. Look DOWN slightly (Press 'C')",
    "6. Turn your head further LEFT (Press 'C')",
    "7. Turn your head further RIGHT (Press 'C')",
    "8. Tilt your head sideways (Press 'C')",
    "9. One more neutral frontal look (Press 'C')"
]

print("\n[MULTI-ANGLE TRAINING INSTRUCTIONS]")
print("We need 9 different angles to build a robust profile!\n")

while len(embeddings_list) < len(instructions):
    ret, frame = cap.read()
    if not ret: 
        break
    
    # UI Text
    cv2.putText(frame, f"Progress: {len(embeddings_list)} / 9", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, instructions[len(embeddings_list)], (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # 2. Detect faces using state-of-the-art SCRFD (no Haar Cascade needed!)
    faces = app.get(frame)
    face_found = False
    
    if len(faces) > 0:
        face_found = True
        # Grab the first face
        face = faces[0]
        bbox = face.bbox.astype(int)
        
        # Draw a box around it
        cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)

    cv2.imshow("Multi-Angle Robust Training", frame)
    
    key = cv2.waitKey(1) & 0xFF
    
    # 3. Capture the embedding directly from InsightFace
    if key == ord('c') and face_found:
        print("Calculating embedding...")
        # We don't need to crop the image; InsightFace already extracted the math!
        embedding = face.embedding
        embeddings_list.append(embedding)
        print(f"-> Angle {len(embeddings_list)} captured successfully!")

    if key == ord('q'): 
        break

cap.release()
cv2.destroyAllWindows()

# 4. Average the embeddings and save
if len(embeddings_list) == 9:
    print("\nCalculating multi-angle Master Profile...")
    
    # Averaging ArcFace embeddings creates a highly accurate central representation
    master_embedding = np.mean(embeddings_list, axis=0)
    
    # We must normalize the averaged vector so the math works later
    master_embedding = master_embedding / np.linalg.norm(master_embedding)
    
    import os
    os.makedirs("registered_faces", exist_ok=True)
    
    with open(SAVE_FILE, "wb") as f:
        pickle.dump({"name": USER_NAME, "embedding": master_embedding}, f)
    print(f"[SUCCESS] Multi-angle profile saved to {SAVE_FILE}!")
else:
    print("Training aborted before collecting 9 angles.")