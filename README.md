# Face-recognition-Attendance-System-Project
Final Year Face recognition Attendance System Project 



### Abstract 

The management of the attendance can be a great burden on the teachers if it is done by hand. To resolve this problem, smart and auto attendance management system is being utilized. By utilizing this framework, the problem of proxies and students being marked present even though they are not physically present can easily be solved. This system marks the attendance using live video stream. The frames are extracted from video using OpenCV. The main implementation steps used in this type of system are face detection and recognizing the detected face, for which dlib is used. After these, the connection of recognized faces ought to be conceivable by comparing with the database containing student's faces. This model will be a successful technique to manage the attendance of students.



## Technologies/Libraries used:

- Python
- OpenCV
- NumPy
- face_recognition
- Computer Vision
- Facial Encoding and Matching



## How It Works :

1. Loads registered images from the `Images_Attendance` folder.
2. Processes the images and generates face encodings.
3. Accesses the webcam to capture live video.
4. Detects faces in the captured frames.
5. Compares detected faces with the stored encodings.
6. Displays the recognized person's name.



## Applications :

- Automated attendance management in schools and colleges.
- Employee attendance tracking in offices and organizations.
- Access and identity verification systems.
- Attendance monitoring in laboratories and other institutions.



## Achievements :

- Implemented face detection and recognition using facial encodings.
- Integrated webcam-based real-time face recognition.
- Enabled identification of registered individuals from stored images.
- Explored practical applications of computer vision and image processing.



## Run the Project :

Make sure the registered images are available in the `Images_Attendance` folder.



## Conclusion :

This project provided practical experience in implementing computer vision techniques using Python. It demonstrates how facial recognition can be used to reduce manual effort and make attendance management more convenient and efficient.



### Reference Base Research Paper : 

https://ieeexplore.ieee.org/document/9215441


