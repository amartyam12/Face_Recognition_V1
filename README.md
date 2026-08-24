# Live Face Tracker

A face recognition demo that registers a user's face from multiple angles and then tracks a matching face from the webcam in real time.

This project uses:
- Python
- OpenCV
- InsightFace
- Intel OpenVINO acceleration

---

## Features

- Create a robust face profile by capturing 9 different angles
- Compare a live webcam face against the saved profile
- Draw a green bounding box when the face matches
- Draw a red bounding box when the face is unknown

---

## Requirements

Before installing, make sure you have:

- Python 3.9 to 3.12
- A working webcam
- A Linux/macOS/Windows machine with camera access
- Internet access to install Python packages
- Optional: Intel hardware for OpenVINO acceleration, though the script also falls back to CPU

---

## Installation

### 1) Open terminal in the project folder

```bash
cd /path/to/live_face_tracker
```

Example:

```bash
cd /home/amartyam12/Desktop/live_face_tracker
```

### 2) Create a virtual environment

```bash
python3 -m venv venv
```

Activate it:

- Linux/macOS:

```bash
source venv/bin/activate
```

- Windows (PowerShell):

```powershell
.\venv\Scripts\Activate.ps1
```

- Windows (Command Prompt):

```cmd
venv\Scripts\activate.bat
```

### 3) Upgrade pip

```bash
python -m pip install --upgrade pip
```

### 4) Install required packages

```bash
pip install -r requirements.txt
```

This project’s dependencies are:

```txt
insightface==0.7.3
onnxruntime-openvino
opencv-python
numpy
customtkinter
Pillow
fastapi
uvicorn[standard]
```

If installation fails or a package is missing, try:

```bash
pip install insightface==0.7.3 onnxruntime-openvino opencv-python numpy
```

---

## Setup and profile creation

### 1) Edit the profile name (optional)

Open `register_profile.py` and update:

```python
USER_NAME = "Amartya"
```

Replace it with your name.

### 2) Register your face profile

Run:

```bash
python register_profile.py
```

This will open your webcam and ask you to capture 9 different angles. Press:

- `c` to capture the current angle
- `q` to quit early

The script will save the profile to:

```txt
registered_faces/my_master_profile.pkl
```

The script expects 9 captured angles for better accuracy.

---

## Run the live tracker

Once the profile is created, run:

```bash
python live_tracker.py
```

This will:

- load the saved face profile
- start the webcam
- detect faces in real time
- compare the face embedding with your saved profile
- show a green box if it matches
- show a red box for unknown faces

To quit the tracker, press:

```txt
q
```

---

## Important notes

- The project expects your profile file to exist before starting the tracker.
- If you see an error saying the profile file is missing, run `python register_profile.py` first.
- If your camera is not detected, check that no other app is using it.
- If OpenVINO is unavailable or fails, the app tries to use CPU execution as a fallback.

---

## Folder structure

```txt
live_face_tracker/
├── live_tracker.py
├── register_profile.py
├── requirements.txt
├── README.md
├── registered_faces/
└── venv/
```

## Project scripts

- **`register_profile.py`**: Single-user training flow. Captures 9 angles, computes a normalized master embedding, and saves to `registered_faces/trained_profile.pkl` (single-profile workflow).
- **`live_tracker.py`**: Single-user live tracking. Loads a single saved profile from `registered_faces/my_master_profile.pkl` (or the saved file) and compares live faces against that profile.
- **`register_profile2.py`**: Multi-user registration. Prompts for a name and captures 9 angles, computes a normalized master embedding, and adds/updates an entry in the shared database at `registered_faces/face_database.pkl`.
- **`live_tracker2.py`**: Multi-user live tracker. Loads `registered_faces/face_database.pkl` and matches each detected face against all stored profiles using cosine similarity.
- **`backend.py`**: Reusable backend `FaceEngine` class used by the GUI and server. Handles model boot, database loading/saving, face detection, matching, and CRUD helpers.
- **`frontend.py`** and **`dashboard.py`**: Desktop GUI clients built with `customtkinter`. `frontend.py` contains the full integrated app (training, live client, deletion UI). `dashboard.py` is a simplified launcher/dashboard that triggers `register_profile2.py`, `live_tracker2.py`, and `delete_user.py`.
- **`server.py`**: FastAPI server exposing a web UI (see `templates/index.html`) and WebSocket endpoints for live streaming and training. Run it with `python server.py` or `uvicorn server:app --host 0.0.0.0 --port 8000` and open `http://localhost:8000`.
- **`delete_user.py`**: CLI utility to list and remove users from the `face_database.pkl` file.

## Web UI & Cloudflare Tunnel (remote access)

The project includes a FastAPI web UI at `templates/index.html`. For remote access you can tunnel the local server with Cloudflare `cloudflared` so the UI (and its WebSocket endpoints) are available from a public URL.

1. Start the web server (local):

```bash
# Option A: run the bundled server script
python server.py

# Option B: run with Uvicorn for production-like performance
uvicorn server:app --host 0.0.0.0 --port 8000
```

2. Start Cloudflare Tunnel to expose port 8000 (example):

```bash
cloudflared tunnel --url http://localhost:8000
```

Cloudflared will print a public HTTPS URL (for example `https://abcd-1234.cloudflareworker.workers.dev`) — open that in a browser to reach the web UI remotely.

Notes & security
- The web UI uses WebSockets for video streaming and training; the frontend automatically switches to `wss://` when served over HTTPS.
- Change the default admin password in `server.py` (`ADMIN_PASSWORD`) before exposing the app publicly, or update the code to read it from an environment variable for safer deployments.
- Keep the `face_database.pkl` file private. Anyone with the web UI and admin password can trigger training or delete users.
- For production, consider deploying behind a VPN or adding IP allowlists, and avoid running the camera-intensive model on an untrusted or resource-limited host.

### Using a `.env` file for `ADMIN_PASSWORD`

You can store the admin password in a local `.env` file so the server loads it automatically. Create a file named `.env` in the project root with the following content:

```
ADMIN_PASSWORD=your_strong_password_here
```

`server.py` uses `python-dotenv` to load this value; if the variable is missing it currently falls back to the insecure default `admin`. Keep `.env` out of version control (add it to `.gitignore`) and never share it publicly.

---

## Troubleshooting

### Camera not opening

Check your webcam permissions and confirm no other program is using it.

### InsightFace installation errors

Try reinstalling in the venv:

```bash
pip uninstall insightface
pip install insightface==0.7.3
```

### Profile not found

Make sure you have run:

```bash
python register_profile.py
```

Then verify the file exists:

```bash
ls registered_faces/
```

---

## Quick start summary

```bash
cd /home/amartyam12/Desktop/live_face_tracker
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python register_profile.py
python live_tracker.py
```

**Multi-Face Mode (register_profile2.py & live_tracker2.py)**

This repository also includes a multi-face workflow that lets you register multiple people and store all profiles together in a single database file. Use the `register_profile2.py` script to add (or update) a person's profile and `live_tracker2.py` to run real-time recognition against the entire database.

- **Database file:** `registered_faces/face_database.pkl` — a single pickle file containing a dictionary that maps `name -> embedding` for every registered user.
- **Registering:** Run `python register_profile2.py`. The script will prompt for a name, then guide you through 9 multi-angle captures (press `c` to capture each angle). When complete, it computes a normalized "master" embedding (average of the 9 angles) and saves or updates the entry in `face_database.pkl`.
- **Realtime tracking:** Run `python live_tracker2.py`. The tracker loads `registered_faces/face_database.pkl`, detects faces in the webcam feed, computes cosine similarity between each detected face embedding and every profile in the database, and labels matched faces.
- **Similarity threshold:** `live_tracker2.py` uses `THRESHOLD = 0.45` by default. Matches above this threshold are considered known (green box). Adjust the value if you need stricter or looser matching.
- **How multi-face matching works:** `register_profile2.py` stores a single normalized embedding per person (mean of 9 captured embeddings). `live_tracker2.py` compares each live face's embedding against all stored embeddings using cosine similarity and selects the best-scoring profile.
- **Adding multiple people:** Re-run `python register_profile2.py` for each person and provide a different name when prompted. Each run will add or update that person's entry in the single `face_database.pkl` file.
- **Inspecting the database:** You can view the registered names programmatically or with a small Python snippet:

```python
import pickle
with open('registered_faces/face_database.pkl','rb') as f:
	db = pickle.load(f)
print('Registered:', list(db.keys()))
```

**Notes & troubleshooting for multi-face mode**
- Both scripts use InsightFace with an OpenVINO execution provider first and CPU as a fallback. If your platform doesn't have OpenVINO or the configured NPU, the scripts will still run on CPU but may be slower.
- Make sure the `registered_faces` folder exists or allow the registration script to create it (the script calls `os.makedirs('registered_faces', exist_ok=True)`).
- If `live_tracker2.py` fails with "Could not find registered_faces/face_database.pkl", run `python register_profile2.py` first to create the database.
- To remove a user, open the `registered_faces/face_database.pkl` file with Python, pop the key, and write the file back using `pickle.dump()`.


---

## License

This project is intended for educational and local personal use.
# Face_Recognition_V1
