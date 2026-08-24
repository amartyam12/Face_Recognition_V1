import cv2
import pickle
import numpy as np
import os
from insightface.app import FaceAnalysis

class FaceEngine:
    def __init__(self, db_path="registered_faces/face_database.pkl"):
        self.db_path = db_path
        self.face_db = self.load_db()
        
        print("Booting InsightFace with Intel OpenVINO (NPU/GPU/CPU)...")
        providers = ['OpenVINOExecutionProvider', 'CPUExecutionProvider']
        provider_options = [{'device_type': 'NPU'}, {}]
        # provider_options = [{'device_type': 'GPU'}, {}]
        # provider_options = [{'device_type': 'CPU'}, {}]


        self.app = FaceAnalysis(name='buffalo_l', providers=providers, provider_options=provider_options)
        self.app.prepare(ctx_id=0, det_size=(320, 320))  # <-- MATCHES THE WEB UPLOAD SIZE
        # self.app = FaceAnalysis(name='buffalo_l', providers=providers, provider_options=provider_options)
        # self.app.prepare(ctx_id=0, det_size=(640, 640))

    def load_db(self):
        if os.path.exists(self.db_path):
            with open(self.db_path, "rb") as f:
                return pickle.load(f)
        return {}

    def save_db(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        with open(self.db_path, "wb") as f:
            pickle.dump(self.face_db, f)

    def delete_user(self, name):
        if name in self.face_db:
            del self.face_db[name]
            self.save_db()
            return True
        return False

    def save_new_user(self, name, embeddings_list):
        master_embedding = np.mean(embeddings_list, axis=0)
        master_embedding = master_embedding / np.linalg.norm(master_embedding)
        self.face_db[name] = master_embedding
        self.save_db()

    def detect_faces(self, frame):
        return self.app.get(frame)

    def match_face(self, face_embedding, threshold=0.45):
        best_match = "Unknown"
        best_score = 0.0

        for name, profile_embedding in self.face_db.items():
            dot_product = np.dot(face_embedding, profile_embedding)
            norm1 = np.linalg.norm(face_embedding)
            norm2 = np.linalg.norm(profile_embedding)
            sim = dot_product / (norm1 * norm2)

            if sim > best_score:
                best_score = sim
                best_match = name

        if best_score > threshold:
            return best_match, best_score
        return "Unknown", best_score