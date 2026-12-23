import cv2
import numpy as np
import face_recognition
import os
import csv
from datetime import datetime

# Project folders and files
project_path = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(project_path, "Images_Attendance")
attendance_file = os.path.join(project_path, "Attendance.csv")

images = []
class_names = []

# Load student images
my_list = os.listdir(image_path)

for file_name in my_list:
    file_path = os.path.join(image_path, file_name)

    if file_name.lower().endswith((".jpg", ".jpeg", ".png")):
        img = cv2.imread(file_path)

        if img is not None:
            images.append(img)
            class_names.append(os.path.splitext(file_name)[0])

print("Students:", class_names)


# Generate face encodings
def find_encodings(images, names):
    encode_list = []
    valid_names = []

    for img, name in zip(images, names):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        face_encodings = face_recognition.face_encodings(img_rgb)

        if len(face_encodings) > 0:
            encode_list.append(face_encodings[0])
            valid_names.append(name)
        else:
            print("No face found in:", name)

    return encode_list, valid_names


# Mark attendance in CSV file
def mark_attendance(name):
    current_time = datetime.now()
    date_string = current_time.strftime("%d/%m/%Y")
    time_string = current_time.strftime("%H:%M:%S")

    recorded_entries = []

    if os.path.exists(attendance_file):
        with open(attendance_file, "r", newline="") as file:
            reader = csv.reader(file)
            recorded_entries = list(reader)

    already_marked = False

    for entry in recorded_entries[1:]:
        if len(entry) >= 3:
            if entry[0] == name and entry[2] == date_string:
                already_marked = True
                break

    if not already_marked:
        file_exists = os.path.exists(attendance_file)

        with open(attendance_file, "a", newline="") as file:
            writer = csv.writer(file)

            if not file_exists or os.path.getsize(attendance_file) == 0:
                writer.writerow(["Name", "Time", "Date"])

            writer.writerow([name, time_string, date_string])

        print(name, ":Attendance Marked :-) at", time_string, "on", date_string )


# Generate known encodings
encode_list_known, class_names = find_encodings(images, class_names)

print("Encoding Complete")


# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Unable to access webcam")
    exit()

while True:
    success, img = cap.read()

    if not success:
        print("Unable to capture frame")
        break

    # Resize frame for faster processing
    small_img = cv2.resize(img, (0, 0), fx=0.25, fy=0.25)

    # Convert image to RGB
    rgb_img = cv2.cvtColor(small_img, cv2.COLOR_BGR2RGB)

    # Detect faces
    faces_current_frame = face_recognition.face_locations(rgb_img)
    encodings_current_frame = face_recognition.face_encodings(
        rgb_img, faces_current_frame
    )

    for encode_face, face_location in zip(
        encodings_current_frame, faces_current_frame
    ):

        name = "Unknown"

        if len(encode_list_known) > 0:
            face_distances = face_recognition.face_distance(
                encode_list_known, encode_face
            )

            best_match = np.argmin(face_distances)

            if face_distances[best_match] < 0.50:
                name = class_names[best_match]

        # Get face coordinates
        y1, x2, y2, x1 = face_location

        # Scale coordinates to original image size
        y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4

        # Draw rectangle around face
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Display student name
        cv2.rectangle(
            img, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED
        )

        cv2.putText(
            img,
            name.upper(),
            (x1 + 6, y2 - 6),
            cv2.FONT_HERSHEY_COMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        # Mark attendance only for recognized students
        if name != "Unknown":
            mark_attendance(name)

    cv2.imshow("Face Recognition Attendance System", img)

    # Press Q to close the webcam
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# Release webcam and close windows
cap.release()
cv2.destroyAllWindows()