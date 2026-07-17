#  Face Recognition Attendance System

A desktop-based Face Recognition Attendance System built using **Python**, **OpenCV**, **FaceNet (InceptionResnetV1)** and **MTCNN** that automatically registers students, generates facial embeddings, recognizes faces in real time, and marks attendance with high accuracy.

This project eliminates manual attendance by using deep learning–based face recognition while providing a simple registration and recognition workflow.

---

## Features

### Student Registration
- Register new students with Name and Student ID
- Guided image capture with multiple face poses
- Automatic face detection during registration
- Generates facial embeddings automatically
- Stores student information in structured folders
- Prevents accidental overwriting of existing registrations

### Face Recognition
- Real-time face detection using MTCNN
- Face recognition using FaceNet embeddings
- Cosine similarity matching
- Configurable recognition threshold
- Detects:
  - Registered students
  - Unknown people
  - Multiple faces
  - No face

### Attendance Management
- Automatically marks attendance
- Prevents duplicate attendance on the same day
- Stores attendance in CSV format
- Displays student details after successful recognition

### User Interface
- Professional registration dashboard
- Professional recognition dashboard
- Live camera preview
- Status indicators
- Similarity percentage display
- Date and time display
- Audio feedback for:
  - Successful attendance
  - Already marked attendance
  - Unknown person
  - Registration completed

---

# Project Structure

```
FaceRecognitionAttendanceSystem/
│
├── dataset/
│   ├── Student_ID/
│   │   ├── images/
│   │   ├── embeddings/
│   │   │   └── embeddings.pt
│   │   └── info.json
│
├── attendance/
│   └── attendance.csv
│
├── register_student.py
├── recognize_student.py
├── utils.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

# Technologies Used

- Python 3.11
- OpenCV
- PyTorch
- FaceNet (InceptionResnetV1)
- facenet-pytorch
- MTCNN
- NumPy

---

# Installation

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/FaceRecognitionAttendanceSystem.git

cd FaceRecognitionAttendanceSystem
```

Create a virtual environment

```bash
python -m venv .venv
```

Activate the virtual environment

### Windows

```bash
.venv\Scripts\activate
```

### Linux / macOS

```bash
source .venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Usage

## Register a Student

```bash
python register_student.py
```

During registration:

- Enter student name
- Enter student ID
- Follow on-screen pose instructions
- Images are automatically captured
- Face embeddings are generated automatically

---

## Start Attendance System

```bash
python recognize_student.py
```

The system will:

- Detect faces
- Recognize registered students
- Mark attendance automatically
- Ignore duplicate attendance for the same day

---

# Dataset Structure

Each student has an individual folder.

```
dataset/
└── 22071A0501/
    ├── images/
    │   ├── look_straight_1.jpg
    │   ├── smile_1.jpg
    │   └── ...
    │
    ├── embeddings/
    │   └── embeddings.pt
    │
    └── info.json
```

---

# Attendance File

Attendance is stored as

```
attendance/attendance.csv
```

Example

| Student ID | Student Name | Date | Time |
|------------|--------------|------|------|
|22071A0501|John Doe|17-07-2026|10:42:18|

---

# Recognition Pipeline

```
Camera
    │
    ▼
Face Detection (MTCNN)
    │
    ▼
Face Cropping
    │
    ▼
FaceNet Embedding
    │
    ▼
Cosine Similarity Matching
    │
    ▼
Recognized?
    │
 ┌───┴───────────────┐
 │                   │
Yes                 No
 │                   │
 ▼                   ▼
Mark Attendance   Unknown Person
```

---

# Current Features

- Real-time face recognition
- Student registration
- Automatic embedding generation
- Attendance logging
- Dashboard interface
- Duplicate attendance prevention
- Unknown person detection
- Audio notifications

---

# Future Improvements

Some planned enhancements include:

- Multiple camera support
- GUI built with PyQt
- Database integration (SQLite/MySQL)
- Anti-spoofing (photo detection)
- Live attendance statistics
- Attendance export to Excel/PDF
- Admin dashboard
- Cloud deployment

---

# Requirements

Main dependencies

- facenet-pytorch
- torch
- numpy
- opencv-python

Install using

```bash
pip install -r requirements.txt
```


