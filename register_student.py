import ctypes
import cv2
import os
import json
import time
import math
import torch
import shutil
import re
from facenet_pytorch import MTCNN, InceptionResnetV1
import numpy as np
from datetime import datetime
from utils import registration_complete_sound

IMAGE_SIZE = (160, 160)

INSTRUCTIONS = [
    ("Look Straight", 4),
    ("Smile", 3),
    ("Look Left", 3),
    ("Look Right", 3),
    ("Look Up", 2),
    ("Look Down", 2),
    ("Move Closer", 2),
    ("Move Back", 1),
]

# Window Settings
CAMERA_WIDTH = 700
CAMERA_HEIGHT = 680

DASHBOARD_WIDTH = 1280
DASHBOARD_HEIGHT = 720

# Registration Settings
COUNTDOWN_SECONDS = 3
COMPLETION_SCREEN_TIME = 1      # seconds

# Automatically calculate total images
TOTAL_IMAGES = sum(count for _, count in INSTRUCTIONS)


def load_models():
    """
    Load Face Detection and Face Recognition models.
    """

    mtcnn = MTCNN()
    resnet = InceptionResnetV1(pretrained="vggface2").eval()

    return mtcnn, resnet

def create_student_folders():

    while True:

        student_name = input("Enter Student Name : ").strip()

        if student_name:
            break

        print("Student name cannot be empty.\n")

    while True:

        student_id = input("Enter Student ID : ").strip().upper()

        if not student_id:
            print("Student ID cannot be empty.\n")
            continue

        if not student_id.replace("_", "").replace("-", "").isalnum():
            print("Student ID can contain only letters, numbers, '-' and '_'.\n")
            continue

        break

    image_path = os.path.join("dataset", student_id, "images")
    embedding_path = os.path.join("dataset", student_id, "embeddings")
    info_path = os.path.join("dataset", student_id, "info.json")

    if os.path.exists(os.path.join("dataset", student_id)):

        choice = input(
            f"\nStudent ID '{student_id}' already exists.\n"
            "Overwrite existing registration? (Y/N): "
        ).strip().upper()

        if choice != "Y":
            print("\nRegistration cancelled.")
            return None

        import shutil
        shutil.rmtree(os.path.join("dataset", student_id))

    os.makedirs(image_path, exist_ok=True)
    os.makedirs(embedding_path, exist_ok=True)

    return (student_name,student_id,image_path,embedding_path,info_path,)

def focus_window():
    """
    Focus the OpenCV window to ensure it receives keyboard input.
    """
    try:
        hwnd = ctypes.windll.user32.FindWindowW(None, "Registration")
        if hwnd:
            ctypes.windll.user32.SetForegroundWindow(hwnd)
    except:
        pass

def is_blurry(face, threshold=5):
    """
    Returns True if the face image is blurry.
    """
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

    variance = cv2.Laplacian(gray, cv2.CV_64F).var()

    return variance < threshold
    

def capture_images(camera, mtcnn,image_path, student_name, student_id):

    total_images = 0

    for instruction, count in INSTRUCTIONS:

        countdown_started = False
        start_time = None
        captured_images = 0

        while True:

            success, frame = camera.read()
            if not success:
                print('\n Camera Disconnected')
                return total_images
            
            camera_frame = frame.copy()
            camera_frame = cv2.resize(camera_frame, (CAMERA_WIDTH, CAMERA_HEIGHT))

            dashboard = np.zeros((DASHBOARD_HEIGHT, DASHBOARD_WIDTH, 3), dtype=np.uint8)
            dashboard[:] = (35, 35, 35)

            dashboard[20:700, 20:720] = camera_frame

            cv2.line(dashboard, (740, 20), (740, 700), (90, 90, 90), 2)


            boxes, probabilities = mtcnn.detect(camera_frame)



            cv2.putText(dashboard,"Face Recognition Attendance System",(770,40),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)

            cv2.putText(dashboard,f"Student : {student_name}",(770,90),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)

            cv2.putText(dashboard,f"Student ID : {student_id}",(770,130),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)

            cv2.putText(dashboard,"Press Q to Exit",(770,680),cv2.FONT_HERSHEY_SIMPLEX,0.6,(180,180,180),2)

            cv2.putText(dashboard,f"Instruction : {instruction}",(770, 190),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0, 255, 0),2)

            cv2.putText(dashboard,f"Instruction Progress : {captured_images}/{count}",(770, 240),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255, 255, 0),2)

            cv2.putText(dashboard,f"Overall Progress : {total_images}/TOTAL_IMAGES",(770, 290),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255, 255, 255),2)
            # Progress Bar
            bar_x = 770
            bar_y = 340
            bar_width = 350
            bar_height = 25
            progress = total_images / TOTAL_IMAGES
            filled_width = int(bar_width * progress)
            # Border
            cv2.rectangle(dashboard,(bar_x, bar_y),(bar_x + bar_width, bar_y + bar_height),(255,255,255),2)
            # Filled part
            cv2.rectangle(dashboard,(bar_x, bar_y),(bar_x + filled_width, bar_y + bar_height),(0,255,0),-1)
            # Percentage
            cv2.putText(dashboard,f"{int(progress*100)}%",(bar_x + bar_width + 15, bar_y + 18),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

            if boxes is None:
                countdown_started = False
                start_time = None

                cv2.putText(dashboard,"No Face Detected",(50, 170),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0, 0, 255),2)

            elif len(boxes) > 1:

                countdown_started = False
                start_time = None

                cv2.putText(dashboard,"Multiple Faces Detected",(50, 170),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0, 0, 255),2)

            else:

                x1, y1 = map(int, boxes[0][:2])
                x2, y2 = map(int, boxes[0][2:4])

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(camera_frame.shape[1], x2)
                y2 = min(camera_frame.shape[0], y2)
                face_width = x2 - x1
                face_height = y2 - y1
                MIN_FACE_SIZE = 120  # Minimum face size in pixels
                if face_width < MIN_FACE_SIZE or face_height < MIN_FACE_SIZE:
                    countdown_started = False
                    start_time = None
                    cv2.putText(dashboard,"Move Closer",(50,170),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,255),2)
                    cv2.imshow("Registration", dashboard)
                    focus_window()
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q")):
                        camera.release()
                        cv2.destroyAllWindows()
                        return total_images
                    continue
                display_x1 = x1+20
                display_x2 = x2+20
                display_y1 = y1+20
                display_y2 = y2+20
                cv2.rectangle(dashboard, (display_x1, display_y1), (display_x2, display_y2), (0, 255, 255), 2)

                if not countdown_started:
                    start_time = time.time()
                    countdown_started = True

                elapsed = time.time() - start_time

                if elapsed < COUNTDOWN_SECONDS:

                    remaining = math.ceil(COUNTDOWN_SECONDS - elapsed)

                    cv2.putText(dashboard,f"Capture In : {remaining}",(770, 410),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0, 255, 255),2)

                else:

                    face = camera_frame[y1:y2, x1:x2]

                    if is_blurry(face):
                         cv2.putText(dashboard,"Image Blurry - Hold Still",(770, 450),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0, 0, 255),2,)
                         countdown_started = False
                         start_time = None
                         cv2.imshow("Registration", dashboard)
                         focus_window()
                         continue
                

                    filename = instruction.lower().replace(" ", "_")
                    image_name = f"{filename}_{captured_images + 1}.jpg"

                    save_path = os.path.join(image_path, image_name)

                    if cv2.imwrite(save_path, face):

                        captured_images += 1
                        total_images += 1

                    countdown_started = False
                    start_time = None

            if captured_images == count:

                dashboard[:] = (0, 0, 0)

                cv2.putText(dashboard,f" Instruction: {instruction} Completed",(60, 240),cv2.FONT_HERSHEY_SIMPLEX,1,(0, 255, 0),2)

                cv2.imshow("Registration", dashboard)
                focus_window()
                start = time.time()
                while time.time() - start < COMPLETION_SCREEN_TIME:
                    cv2.imshow("Registration", dashboard)
                    focus_window()
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"),ord("Q")):
                        camera.release()
                        cv2.destroyAllWindows()
                        return total_images
                break
                    

            cv2.imshow("Registration", dashboard)
            focus_window()
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"),ord("Q")):
                camera.release()
                cv2.destroyAllWindows()
                return total_images


    return total_images
            
    
def save_student_info(student_name, student_id, total_images, info_path):

    student_info = {
        "Student_name": student_name,
        "Student_id": student_id,
        "Images_Captured": total_images,
        "Registered_On": datetime.now().strftime("%d-%m-%Y %H:%M:%S")
    }

    with open(info_path, "w") as file:

        json.dump(student_info, file, indent=4)

    return student_info

def generate_embeddings(image_path, embedding_path, resnet):

    print("\nGenerating Embeddings...")

    embeddings = {}

    for image_name in os.listdir(image_path):

        full_path = os.path.join(image_path, image_name)

        face = cv2.imread(full_path)

        if face is None:
            continue

        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, IMAGE_SIZE)

        face = torch.from_numpy(face)
        face = face.permute(2, 0, 1)
        face = face.float() / 255.0
        face = face.unsqueeze(0)

        with torch.no_grad():

            embedding = resnet(face).squeeze(0)

        embeddings[image_name] = embedding

    save_path = os.path.join(embedding_path, "embeddings.pt")

    torch.save(embeddings, save_path)

    print(f"{len(embeddings)} embeddings generated successfully.")

    return embeddings
def show_completion_screen(camera, total_images):

    success, frame = camera.read()

    if not success:
        return

    dashboard = frame.copy()
    dashboard[:] = (0, 0, 0)

    cv2.putText(dashboard,"Registration Completed Successfully",(25, 180),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0, 255, 0),2)

    cv2.putText(dashboard,f"Total Images Captured : {total_images}",(70, 240),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255, 255, 0),2)

    cv2.imshow("Registration", dashboard)

    cv2.waitKey(2500)


def main():

    result = create_student_folders()

    if result is None:
        return 
    
    (student_name,student_id,image_path,embedding_path,info_path) = result


    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        print("Unable to access camera.")
        return

    mtcnn, resnet = load_models()

    cv2.namedWindow("Registration", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Registration", DASHBOARD_WIDTH, DASHBOARD_HEIGHT)


    total_images = capture_images(camera,mtcnn,image_path,student_name,student_id)

    if total_images < 20:
        camera.release()
        cv2.destroyAllWindows()
        student_folder = os.path.join("dataset", student_id)
        if os.path.exists(student_folder):
            shutil.rmtree(student_folder)
        print("\nRegistration cancelled.")
        print("Incomplete data has been removed.")
        return

    save_student_info(student_name,student_id,total_images,info_path)

    generate_embeddings(image_path,embedding_path,resnet)

    registration_complete_sound()

    show_completion_screen(camera,total_images)

    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()