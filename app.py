import os, re, shutil, base64, threading
import numpy as np
import pandas as pd
import cv2
from datetime import datetime
from collections import defaultdict
from flask import Flask, render_template, request, jsonify
from deepface import DeepFace

app = Flask(__name__)

DATASET = "dataset"
STUDENTS_FILE = "students.csv"
ATTENDANCE_DIR = "attendance_records"
MODEL = "Facenet"
DETECTOR = "opencv"
THRESHOLD = 0.40
CONFIRM_NEEDED = 3
IMG_EXT = (".jpg", ".jpeg", ".png")

os.makedirs(ATTENDANCE_DIR, exist_ok=True)
os.makedirs(DATASET, exist_ok=True)
lock = threading.Lock()

# ---------- students ----------
if not os.path.exists(STUDENTS_FILE):
    pd.DataFrame(columns=["Student ID", "Student Name"]).to_csv(STUDENTS_FILE, index=False)

def load_students():
    df = pd.read_csv(STUDENTS_FILE, dtype=str).fillna("")
    df.columns = df.columns.str.strip()
    df["Student ID"] = df["Student ID"].str.strip()
    df["Student Name"] = df["Student Name"].str.strip()
    return df

students = load_students()
lookup = {}

def build_lookup():
    lookup.clear()
    for _, row in students.iterrows():
        person = (row["Student ID"], row["Student Name"])
        lookup[person[0].lower()] = person
        lookup[person[1].lower()] = person

build_lookup()

# ---------- registered faces ----------
known_people, known_embs = [], []

def get_embedding(img):
    rep = DeepFace.represent(img_path=img, model_name=MODEL,
                             detector_backend=DETECTOR, enforce_detection=True)
    return np.array(rep[0]["embedding"])

def add_face(path, key):
    person = lookup.get(key.lower())
    if person is None:
        print(f"Skipped '{key}': not in students.csv")
        return
    try:
        known_embs.append(get_embedding(path))
        known_people.append(person)
    except Exception:
        print(f"Skipped {path}: no face found")

for item in os.listdir(DATASET):
    full = os.path.join(DATASET, item)
    if os.path.isdir(full):
        for f in os.listdir(full):
            if f.lower().endswith(IMG_EXT):
                add_face(os.path.join(full, f), item)
    elif item.lower().endswith(IMG_EXT):
        add_face(full, os.path.splitext(item)[0])

print(f"Loaded {len(known_people)} face(s)")

# ---------- attendance ----------
confirm_count = defaultdict(int)

def today_file():
    return os.path.join(ATTENDANCE_DIR,
                        f"attendance_{datetime.now().strftime('%Y-%m-%d')}.csv")

def mark_attendance(person):
    sid, name = person
    path = today_file()
    if os.path.exists(path):
        df = pd.read_csv(path, dtype=str)
    else:
        df = pd.DataFrame(columns=["Student ID", "Student Name", "Date", "Time"])
    if not (df["Student ID"] == sid).any():
        df.loc[len(df)] = [sid, name,
                           datetime.now().strftime("%Y-%m-%d"),
                           datetime.now().strftime("%H:%M:%S")]
        df.to_csv(path, index=False)

def cosine_dist(a, b):
    return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def decode_image(data_url):
    data = data_url.split(",")[1]
    return cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8),
                        cv2.IMREAD_COLOR)

# ---------- pages ----------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/students")
def students_page():
    return render_template("students.html")

# ---------- recognition ----------
@app.route("/recognize", methods=["POST"])
def recognize():
    frame = decode_image(request.get_json()["image"])
    with lock:
        people, embs = list(known_people), list(known_embs)
    out = []
    try:
        faces = DeepFace.represent(img_path=frame, model_name=MODEL,
                                   detector_backend=DETECTOR,
                                   enforce_detection=True)
        for f in faces:
            emb = np.array(f["embedding"])
            a = f["facial_area"]
            label = "Unknown"
            if embs:
                dists = [cosine_dist(emb, k) for k in embs]
                best = int(np.argmin(dists))
                if dists[best] < THRESHOLD:
                    person = people[best]
                    confirm_count[person[0]] += 1
                    if confirm_count[person[0]] >= CONFIRM_NEEDED:
                        mark_attendance(person)
                    label = f"{person[1]} ({person[0]})"
            out.append({"x": a["x"], "y": a["y"], "w": a["w"], "h": a["h"],
                        "label": label})
    except ValueError:
        pass
    return jsonify(out)

@app.route("/attendance")
def attendance():
    path = today_file()
    if os.path.exists(path):
        return jsonify(pd.read_csv(path, dtype=str).to_dict(orient="records"))
    return jsonify([])

# ---------- student management ----------
@app.route("/api/students")
def list_students():
    with lock:
        rows = []
        for _, r in students.iterrows():
            sid = r["Student ID"]
            rows.append({"id": sid, "name": r["Student Name"],
                         "faces": sum(1 for p in known_people if p[0] == sid)})
    return jsonify(rows)

@app.route("/api/students/add", methods=["POST"])
def add_student():
    global students
    d = request.get_json()
    name = re.sub(r"[^A-Za-z0-9 _-]", "", d.get("name", "")).strip()
    sid = re.sub(r"[^A-Za-z0-9_-]", "", str(d.get("id", "")).strip())
    images = d.get("images", [])

    if not name:
        return jsonify(error="Enter a valid name"), 400
    if not images:
        return jsonify(error="Capture at least one photo"), 400

    with lock:
        if not sid:
            nums = pd.to_numeric(students["Student ID"], errors="coerce").dropna()
            sid = str(int(nums.max()) + 1) if len(nums) else "1"
        if sid.lower() in lookup or name.lower() in lookup:
            return jsonify(error="That name or ID is already registered"), 400

        good = []
        for url in images:
            img = decode_image(url)
            try:
                good.append((img, get_embedding(img)))
            except Exception:
                pass
        if not good:
            return jsonify(error="No face detected. Face the camera in good light and try again."), 400

        folder = os.path.join(DATASET, name)
        os.makedirs(folder, exist_ok=True)
        for i, (img, emb) in enumerate(good, start=1):
            cv2.imwrite(os.path.join(folder, f"{i}.jpg"), img)
            known_people.append((sid, name))
            known_embs.append(emb)

        students = pd.concat([students, pd.DataFrame(
            [{"Student ID": sid, "Student Name": name}])], ignore_index=True)
        students.to_csv(STUDENTS_FILE, index=False)
        build_lookup()

    return jsonify(ok=True, message=f"{name} registered with {len(good)} photo(s)")

@app.route("/api/students/remove", methods=["POST"])
def remove_student():
    global students, known_people, known_embs
    sid = str(request.get_json().get("id", "")).strip()

    with lock:
        row = students[students["Student ID"] == sid]
        if row.empty:
            return jsonify(error="Student not found"), 404
        name = row.iloc[0]["Student Name"]

        keep = [i for i, p in enumerate(known_people) if p[0] != sid]
        known_people = [known_people[i] for i in keep]
        known_embs = [known_embs[i] for i in keep]

        students = students[students["Student ID"] != sid].reset_index(drop=True)
        students.to_csv(STUDENTS_FILE, index=False)
        build_lookup()
        confirm_count.pop(sid, None)

        keys = {sid.lower(), name.lower()}
        for item in os.listdir(DATASET):
            full = os.path.join(DATASET, item)
            stem = item if os.path.isdir(full) else os.path.splitext(item)[0]
            if stem.lower() in keys:
                if os.path.isdir(full):
                    shutil.rmtree(full)
                else:
                    os.remove(full)

    return jsonify(ok=True, message=f"{name} removed")

if __name__ == "__main__":
    app.run(debug=False, port=5001)