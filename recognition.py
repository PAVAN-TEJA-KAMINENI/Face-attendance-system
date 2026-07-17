import cv2
import os
import csv
import json
import torch
import torch.nn.functional as F
import numpy as np
from utils import (success_sound,already_marked_sound,unknown_sound)
from facenet_pytorch import MTCNN, InceptionResnetV1
from datetime import datetime

THRESHOLD = 0.70

ATTENDANCE_FOLDER = "attendance"
ATTENDANCE_FILE = os.path.join(ATTENDANCE_FOLDER, "attendance.csv")


def load_database():
    database = {}
    students = os.listdir("dataset")
    for student in students:
        embedding_path = os.path.join("dataset",student,"embeddings","embeddings.pt")
        info_path = os.path.join("dataset",student,"info.json")
        embeddings = torch.load(embedding_path,weights_only=True)

        with open(info_path, "r") as file:
            info = json.load(file)

        database[student] = {"info": info,"embeddings": embeddings}

    print(f"{len(database)} students loaded successfully.")
    return database


def create_attendance_file():

    if not os.path.exists(ATTENDANCE_FOLDER):
        os.makedirs(ATTENDANCE_FOLDER)

    if not os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE,"w",newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Student_ID","Student_Name","Date","Time"])


def generate_live_embedding(frame, mtcnn, resnet):

    boxes, probabilities = mtcnn.detect(frame)

    if boxes is None:
        cv2.putText(frame,"No Face Detected",(30, 40),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0, 0, 255),2)
        return None, frame,None
    elif len(boxes) > 1:
        cv2.putText(frame,"Multiple Faces Detected",(30, 40),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0, 0, 255),2)
        return None, frame,None

    else:

        x1, y1 = map(int, boxes[0][:2])
        x2, y2 = map(int, boxes[0][2:4])

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], y2)

        cv2.rectangle(frame,(x1, y1),(x2, y2),(255, 255, 0),2)

        if y2 <= y1 or x2 <= x1:
            return None, frame, None
        face = frame[y1:y2, x1:x2]
        face = cv2.cvtColor(face,cv2.COLOR_BGR2RGB)
        face = cv2.resize(face,(160, 160))
        face = torch.from_numpy(face)
        face = face.permute(2, 0, 1)
        face = face.float() / 255.0
        face = face.unsqueeze(0)

        with torch.no_grad():
            live_embedding = resnet(face)

        return live_embedding, frame,(x1, y1, x2, y2)


def find_best_match(live_embedding,database):

    best_similarity = -1
    best_student = None

    for student in database:

        student_embeddings = database[student]["embeddings"]

        for image_name, stored_embedding in student_embeddings.items():
            similarity = F.cosine_similarity(live_embedding,stored_embedding,dim=1)
            similarity = similarity.item()
            if similarity > best_similarity:
                best_similarity = similarity
                best_student = student

    if best_similarity >= THRESHOLD:
        return best_student, best_similarity
    else:
        return None, best_similarity


def attendance_already_marked(student_id):

    today = datetime.now().strftime("%d-%m-%Y")

    with open(ATTENDANCE_FILE,"r",newline="") as file:
        reader = csv.reader(file)
        next(reader, None)
        for row in reader:
            if row[0] == student_id and row[2] == today:
                return True
    return False


def mark_attendance(student_info):

    now = datetime.now()

    date = now.strftime("%d-%m-%Y")
    time = now.strftime("%H:%M:%S")

    student_name = student_info["Student_name"]
    student_id = student_info["Student_id"]

    with open(ATTENDANCE_FILE,"a",newline="") as file:
        writer = csv.writer(file)
        writer.writerow([student_id,student_name,date,time])

COOLDOWN_SECONDS = 1.5
last_recognized_id = None
last_recognized_time = None

def main():
    global last_recognized_id, last_recognized_time

    database = load_database()
    
    create_attendance_file()

    mtcnn = MTCNN()

    resnet = InceptionResnetV1(pretrained="vggface2").eval()

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Unable to access camera")
        return
    
    status = "Waiting for Face..."
    status_color = (180, 180, 180)
    display_name = "-"
    display_id = "-"
    display_similarity = "-"
    message_start = None
    MESSAGE_DURATION = 2

    while True:
        if message_start is not None:
            if datetime.now().timestamp() - message_start > MESSAGE_DURATION:
                status = "Waiting for Face..."
                status_color = (180,180,180)
                display_name = "-"
                display_id = "-"
                display_similarity = "-"
                message_start = None

        success, frame = camera.read()
        if not success:
            print("Camera Error")
            break

        camera_frame = frame.copy()

        camera_frame = cv2.resize(camera_frame, (700, 680))

        dashboard = np.zeros((720, 1280, 3), dtype=np.uint8)

        dashboard[:] = (35, 35, 35)

        dashboard[20:700, 20:720] = camera_frame

        cv2.line(dashboard, (740, 20), (740, 700), (90, 90, 90), 2)

        live_embedding, camera_frame, box = generate_live_embedding(camera_frame,mtcnn,resnet)

        dashboard[20:700, 20:720] = camera_frame


        cv2.putText(dashboard,"Face Recognition Attendance System",(770, 40),cv2.FONT_HERSHEY_SIMPLEX,0.7,status_color,2)

        cv2.putText(dashboard,"Status",(770,90),cv2.FONT_HERSHEY_SIMPLEX,0.8,status_color,2)

        cv2.line(dashboard,(770,100),(1180,100),(100,100,100),1)

        cv2.putText(dashboard,status,(770,150),cv2.FONT_HERSHEY_SIMPLEX,0.7,status_color,2)

        cv2.putText(dashboard,"Name :",(770,220),cv2.FONT_HERSHEY_SIMPLEX,0.7,status_color,2)

        cv2.putText(dashboard,"Student ID :",(770,270),cv2.FONT_HERSHEY_SIMPLEX,0.7,status_color,2)

        cv2.putText(dashboard,"Similarity :",(770,320),cv2.FONT_HERSHEY_SIMPLEX,0.7,status_color,2)

        cv2.putText(dashboard,"Date :",(770,420),cv2.FONT_HERSHEY_SIMPLEX,0.7,status_color,2)

        cv2.putText(dashboard,"Time :",(770,470),cv2.FONT_HERSHEY_SIMPLEX,0.7,status_color,2)

        now = datetime.now()

        cv2.putText(dashboard,now.strftime("%d-%m-%Y"),(900,420),cv2.FONT_HERSHEY_SIMPLEX,0.7,status_color,2)

        cv2.putText(dashboard,now.strftime("%H:%M:%S"),(900,470),cv2.FONT_HERSHEY_SIMPLEX,0.7,status_color,2)

        cv2.putText(dashboard,display_name,(930,220),cv2.FONT_HERSHEY_SIMPLEX,0.7,status_color,2)

        cv2.putText(dashboard,display_id,(930,270),cv2.FONT_HERSHEY_SIMPLEX,0.7,status_color,2)

        cv2.putText(dashboard,display_similarity,(930,320),cv2.FONT_HERSHEY_SIMPLEX,0.7,status_color,2)

        cv2.putText(dashboard,"Press Q to Exit",(770,680),cv2.FONT_HERSHEY_SIMPLEX,0.6,status_color,2)

        if live_embedding is None:

            cv2.imshow("Face Recognition Attendance System",dashboard)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            continue
        best_student, best_similarity = find_best_match(live_embedding,database)
        if best_student is not None:
            recognized_info = database[best_student]["info"]

            display_name = recognized_info["Student_name"]
            display_id = recognized_info["Student_id"]
            display_similarity = f"{best_similarity*100:.2f}%"

            x1, y1, x2, y2 = box
            cv2.rectangle(camera_frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(camera_frame,recognized_info["Student_name"],(x1, y1 - 10),cv2.FONT_HERSHEY_SIMPLEX,0.7,status_color,2)
            dashboard[20:700, 20:720] = camera_frame
            current_time = datetime.now()

            if (last_recognized_id == recognized_info["Student_id"]and last_recognized_time is not None and (current_time - last_recognized_time).total_seconds() < COOLDOWN_SECONDS):
                cv2.imshow("Face Recognition Attendance System", dashboard)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            if attendance_already_marked(recognized_info["Student_id"]):
                already_marked_sound()
                status = "Already Marked Today"
                status_color = (0, 255, 255)
                message_start = datetime.now().timestamp()
                display_name = recognized_info["Student_name"]
                display_id = recognized_info["Student_id"]
                display_similarity = f"{best_similarity*100:.2f}%"
                cv2.imshow("Face Recognition Attendance System", dashboard)
                cv2.waitKey(50)
                last_recognized_id = recognized_info["Student_id"]
                last_recognized_time = datetime.now()
                continue
            else:
                mark_attendance(recognized_info)
                status = "Attendance Marked"
                status_color = (0, 255, 0)
                message_start = datetime.now().timestamp()
                success_sound()
                last_recognized_id = recognized_info["Student_id"]
                last_recognized_time = datetime.now()
                display_name = recognized_info["Student_name"]
                display_id = recognized_info["Student_id"]
                display_similarity = f"{best_similarity*100:.2f}%"
                cv2.imshow("Face Recognition Attendance System", dashboard)
                cv2.waitKey(50)
                continue
        else:
            if box is not None:
                x1, y1, x2, y2 = box
                cv2.rectangle(camera_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                unknown_sound()
                status = "Unknown Person"
                status_color = (0,0,255)
                message_start = datetime.now().timestamp()
                display_name = "-"
                display_id = "-"
                display_similarity = f"{best_similarity*100:.2f}%"
                cv2.putText(camera_frame,"Unknown",(x1, y1 - 10),cv2.FONT_HERSHEY_SIMPLEX,0.7,status_color,2)
                
                cv2.imshow("Face Recognition Attendance System",dashboard)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        dashboard[20:700, 20:720] = camera_frame
        cv2.imshow("Face Recognition Attendance System",dashboard)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    camera.release()
    cv2.destroyAllWindows()
if __name__ == "__main__":
    main()