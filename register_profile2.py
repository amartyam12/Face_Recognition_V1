import cv2
import pickle
import numpy as np
import os
from insightface.app import FaceAnalysis

USER_NAME = input("Enter the name of the person being registered: ").strip()

if not USER_NAME:
    print("Name cannot be empty! Exiting.")
    exit()

DATABASE_FILE = "registered_faces/face_database.pkl"

print(f"\nBooting up InsightFace on Intel OpenVINO for {USER_NAME}...")

providers = ['OpenVINOExecutionProvider', 'CPUExecutionProvider']
provider_options = [{'device_type': 'NPU'}, {}]
# provider_options = [{'device_type': 'CPU'}, {}]
# provider_options = [{'device_type': 'GPU'}, {}]
app = FaceAnalysis(name='buffalo_l', providers=providers, provider_options=provider_options)
app.prepare(ctx_id=0, det_size=(640, 640))

cap = cv2.VideoCapture(0)
embeddings_list = []

instructions = [
    "1. Look STRAIGHT at the camera (Press 'C')"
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
    
    cv2.putText(frame, f"Progress: {len(embeddings_list)} / 9", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, instructions[len(embeddings_list)], (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    faces = app.get(frame)
    face_found = False
    
    if len(faces) > 0:
        face_found = True
        face = faces[0]
        bbox = face.bbox.astype(int)
        cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)

    cv2.imshow(f"Training: {USER_NAME}", frame)
    
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('c') and face_found:
        print("Calculating embedding...")
        embeddings_list.append(face.embedding)
        print(f"-> Angle {len(embeddings_list)} captured successfully!")

    if key == ord('q'): 
        break

cap.release()
cv2.destroyAllWindows()

if len(embeddings_list) == 9:
    print("\nCalculating multi-angle Master Profile...")
    master_embedding = np.mean(embeddings_list, axis=0)
    master_embedding = master_embedding / np.linalg.norm(master_embedding)
    
    os.makedirs("registered_faces", exist_ok=True)
    
    # --- NEW DATABASE LOGIC ---
    # Load existing database if it exists, otherwise start an empty dictionary
    face_db = {}
    if os.path.exists(DATABASE_FILE):
        with open(DATABASE_FILE, "rb") as f:
            face_db = pickle.load(f)
            
    # Add or update the user's profile in the dictionary
    face_db[USER_NAME] = master_embedding
    
    # Save the entire dictionary back to the single .pkl file
    with open(DATABASE_FILE, "wb") as f:
        pickle.dump(face_db, f)
        
    print(f"[SUCCESS] {USER_NAME} added to {DATABASE_FILE}!")
    print(f"Database currently holds {len(face_db)} registered users.")
else:
    print("Training aborted before collecting 9 angles.")