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

- Python 3.9 or newer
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
├── registered_face/
├── registered_faces/
└── venv/
```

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

---

## License

This project is intended for educational and local personal use.
# Face_Recognition_V1
