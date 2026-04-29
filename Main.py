from tkinter import messagebox
from tkinter import *
from tkinter.filedialog import askopenfilename
from tkinter import simpledialog
import tkinter
import numpy as np
from tkinter import filedialog
import cv2
import face_recognition
from scipy.spatial import distance as dist
from imutils import face_utils
import imutils
import dlib
import os
import socket
import pickle

# Global variables for client-specific data
client_id = None
camera_id = 0
encodings = []
names = []
eyeblinks = []
faceCascade = None
user = None
eye_cam = None
counter = 0
total = 0
success = False

def initialize_client():
    """Initialize client with client ID and camera ID"""
    global client_id, camera_id
    
    root = Tk()
    root.title("Client Configuration")
    root.geometry("400x200")
    
    Label(root, text="Enter Client ID:", font=("Arial", 12)).pack(pady=10)
    client_entry = Entry(root, font=("Arial", 12), width=30)
    client_entry.pack(pady=5)
    
    Label(root, text="Enter Camera ID (0 for default):", font=("Arial", 12)).pack(pady=10)
    camera_entry = Entry(root, font=("Arial", 12), width=30)
    camera_entry.insert(0, "0")
    camera_entry.pack(pady=5)
    
    def confirm():
        global client_id, camera_id
        client_id = client_entry.get().strip()
        try:
            camera_id = int(camera_entry.get().strip())
        except:
            camera_id = 0
        
        if not client_id:
            messagebox.showerror("Error", "Client ID cannot be empty!")
            return
        
        root.destroy()
    
    confirm_btn = Button(root, text="Confirm", command=confirm, font=("Arial", 12))
    confirm_btn.pack(pady=20)
    
    root.mainloop()

def get_client_data_dir():
    """Get client-specific data directory"""
    global client_id
    client_dir = f"client_data/{client_id}"
    if not os.path.exists(client_dir):
        os.makedirs(client_dir)
    return client_dir

def loadModel():
    """Load client-specific model"""
    global names, encodings, faceCascade, eyeblinks, client_id
    
    client_dir = get_client_data_dir()
    
    if os.path.exists(f"{client_dir}/encoding.npy"):
        encodings = np.load(f"{client_dir}/encoding.npy")
        names = np.load(f"{client_dir}/names.npy")        
    else:
        encodings = np.array([])
        names = np.array([])        
    
    if os.path.exists(f"{client_dir}/blinks.npy"):
        eyeblinks = np.load(f"{client_dir}/blinks.npy")
    else:
        eyeblinks = np.array([])
    
    cascPath = "model/haarcascade_frontalface_default.xml"
    faceCascade = cv2.CascadeClassifier(cascPath)
    
    print(f"Client {client_id} - Loaded eyeblinks: {eyeblinks}")
    print(f"Client {client_id} - Loaded names: {names}")

def saveFace():
    """Save face data for client"""
    global names, encodings, client_id
    
    client_dir = get_client_data_dir()
    encodings_array = np.asarray(encodings)
    names_array = np.asarray(names)
    np.save(f"{client_dir}/encoding", encodings_array)
    np.save(f"{client_dir}/names", names_array)

def faceDetection():
    """Face detection and registration for client"""
    global user, names, encodings, faceCascade, eyeblinks, camera_id, client_id
    
    text.delete('1.0', END)
    text.insert(END, f'[Client {client_id}] Dataset Path Loaded\n\n')
    
    user = tf1.get()
    tf1.delete(0, END)
    
    if not user.strip():
        text.insert(END, "Error: Username cannot be empty!\n")
        text.update_idletasks()
        return
    
    text.insert(END, f"Username entered as {user}\n")
    text.update_idletasks()
    
    done = False
    cap = cv2.VideoCapture(camera_id)
    
    while True:
        ret, frame = cap.read()
        if ret:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = faceCascade.detectMultiScale(gray, 1.3, 5)
            print(f"[Client {client_id}] Found {len(faces)} faces!")
            
            if len(faces) > 0:
                for (x, y, w, h) in faces:
                    frame_resized = cv2.resize(frame, (600, 600))
                    test_img_path = f"{get_client_data_dir()}/test_registration.png"
                    cv2.imwrite(test_img_path, frame_resized)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            
            cv2.imshow(f"[Client {client_id}] Face Detection", frame)
            
            if cv2.waitKey(15) & 0xFF == ord('q'):
                test_img_path = f"{get_client_data_dir()}/test_registration.png"
                try:
                    image = face_recognition.load_image_file(test_img_path)
                    encoding = face_recognition.face_encodings(image)
                    print(f"[Client {client_id}] Face encoding: {encoding}")
                    
                    if len(encoding) > 0:
                        # Check if face is already registered for THIS CLIENT ONLY
                        if user in names:
                            text.insert(END, f"Error: User '{user}' is already registered in this client!\n")
                            text.update_idletasks()
                            break
                        else:
                            encoding = encoding[0]
                            if len(encodings) == 0:
                                encodings.append(encoding)
                                names.append(user)
                            else:
                                encodings = encodings.tolist()
                                names = names.tolist()
                                encodings.append(encoding)
                                names.append(user)
                            
                            saveFace()
                            done = True
                            text.insert(END, "Face Registration Completed Successfully!\n")
                            text.update_idletasks()
                            break
                    else:
                        text.insert(END, "Error: Face not detected, please retry!\n")
                        text.update_idletasks()
                except Exception as e:
                    text.insert(END, f"Error: {str(e)}\n")
                    text.update_idletasks()
                    break
            
            if done:
                break
        else:
            break
    
    cap.release()
    cv2.destroyAllWindows()

def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

def saveBlink(total, user):
    """Save eye blink data for client"""
    global eyeblinks, client_id
    
    client_dir = get_client_data_dir()
    
    if len(eyeblinks) == 0:
        eyeblinks = np.array([[user, total]])
    else:
        eyeblinks_list = eyeblinks.tolist() if isinstance(eyeblinks, np.ndarray) else eyeblinks
        eyeblinks_list.append([user, total])
        eyeblinks = np.asarray(eyeblinks_list)
    
    np.save(f"{client_dir}/blinks", eyeblinks)

def eyeBlink():
    """Eye blink detection and registration for client"""
    global eyeblinks, eye_cam, counter, total, user, client_id, camera_id
    
    EYE_AR_THRESH = 0.3
    EYE_AR_CONSEC_FRAMES = 3
    counter = 0
    total = 0
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor('model/shape_predictor_68_face_landmarks.dat')
    (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
    cap = cv2.VideoCapture(camera_id)
    
    while True:
        ret, frame = cap.read()
        if ret:
            frame = imutils.resize(frame, width=450)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rects = detector(gray, 0)
            
            for rect in rects:
                shape = predictor(gray, rect)
                shape = face_utils.shape_to_np(shape)
                leftEye = shape[lStart:lEnd]
                rightEye = shape[rStart:rEnd]
                leftEAR = eye_aspect_ratio(leftEye)
                rightEAR = eye_aspect_ratio(rightEye)
                ear = (leftEAR + rightEAR) / 2.0
                leftEyeHull = cv2.convexHull(leftEye)
                rightEyeHull = cv2.convexHull(rightEye)
                cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
                cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)
                
                if ear < EYE_AR_THRESH:
                    counter += 1
                else:
                    if counter >= EYE_AR_CONSEC_FRAMES:
                        total += 1
                    counter = 0
                
                cv2.putText(frame, "Blinks: {}".format(total), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, "EAR: {:.2f}".format(ear), (300, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow(f"[Client {client_id}] Eye Blink Detection", frame)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord("q"):
                saveBlink(total, user)
                text.insert(END, "Eye Blinks Registration Completed\n")
                text.update_idletasks()
                break
    
    cap.release()        
    cv2.destroyAllWindows()

def updateModel():
    """Update server with client's local model"""
    text.delete('1.0', END)
    global names, encodings, eyeblinks, client_id
    
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.connect(('localhost', 2222))
        
        # Send client ID first
        s.sendall(client_id.encode('utf-8'))
        
        # Send model data
        data = []
        data.append(encodings)
        data.append(names)
        data.append(eyeblinks)
        data = pickle.dumps(data)
        s.sendall(data)
        
        # Receive response
        response = s.recv(100)
        response = response.decode()
        text.insert(END, f"[Client {client_id}] Server Response: {response}\n\n")
        s.close()
    except Exception as e:
        text.insert(END, f"[Client {client_id}] Error connecting to server: {str(e)}\n\n")
    
    text.update_idletasks()

def blinkAuth():
    """Eye blink authentication for client"""
    global eyeblinks, eye_cam, counter, total, success, user, client_id, camera_id
    
    success = False
    EYE_AR_THRESH = 0.3
    EYE_AR_CONSEC_FRAMES = 3
    counter = 0
    total = 0
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor('model/shape_predictor_68_face_landmarks.dat')
    (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
    cap = cv2.VideoCapture(camera_id)
    
    while True:
        ret, frame = cap.read()
        if ret:
            frame = imutils.resize(frame, width=450)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rects = detector(gray, 0)
            
            for rect in rects:
                shape = predictor(gray, rect)
                shape = face_utils.shape_to_np(shape)
                leftEye = shape[lStart:lEnd]
                rightEye = shape[rStart:rEnd]
                leftEAR = eye_aspect_ratio(leftEye)
                rightEAR = eye_aspect_ratio(rightEye)
                ear = (leftEAR + rightEAR) / 2.0
                leftEyeHull = cv2.convexHull(leftEye)
                rightEyeHull = cv2.convexHull(rightEye)
                cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
                cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)
                
                if ear < EYE_AR_THRESH:
                    counter += 1
                else:
                    if counter >= EYE_AR_CONSEC_FRAMES:
                        total += 1
                        for k in range(len(eyeblinks)):
                            eb = eyeblinks[k]
                            if eb[0] == user and eb[1] == str(total):
                                success = True
                                text.insert(END, f"[Client {client_id}] Eye Blinks Pattern Authenticated as: {eb[0]}\n")
                                text.update_idletasks()
                    counter = 0
                
                cv2.putText(frame, "Blinks: {}".format(total), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, "EAR: {:.2f}".format(ear), (300, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow(f"[Client {client_id}] Eye Blink Authentication", frame)
            key = cv2.waitKey(1) & 0xFF
            
            if success == True:
                break
    
    cap.release()        
    cv2.destroyAllWindows()

def authentication():
    """Face authentication for client"""
    global names, encodings, faceCascade, eyeblinks, user, client_id, camera_id
    
    text.delete('1.0', END)
    done = False
    cap = cv2.VideoCapture(camera_id)
    
    while True:
        ret, frame = cap.read()
        if ret:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = faceCascade.detectMultiScale(gray, 1.3, 5)
            print(f"[Client {client_id}] Found {len(faces)} faces!")
            
            if len(faces) > 0:
                for (x, y, w, h) in faces:
                    small_frame = cv2.resize(frame, (600, 600))
                    test_img_path = f"{get_client_data_dir()}/test_auth.png"
                    cv2.imwrite(test_img_path, small_frame)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            
            cv2.imshow(f"[Client {client_id}] Face Authentication", frame)
            
            if cv2.waitKey(5) & 0xFF == ord('q'):
                try:
                    test_img_path = f"{get_client_data_dir()}/test_auth.png"
                    img = cv2.imread(test_img_path)
                    small_frame = cv2.resize(img, (600, 600))
                    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                    face_locations = face_recognition.face_locations(rgb_small_frame)
                    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
                    
                    for face_encoding in face_encodings:
                        matches = face_recognition.compare_faces(encodings, face_encoding)
                        face_distance = face_recognition.face_distance(encodings, face_encoding)
                        best_match_index = np.argmin(face_distance)
                        print(f"[Client {client_id}] Best match index: {best_match_index}")
                        
                        if best_match_index < len(matches) and matches[best_match_index]:
                            name = names[best_match_index]
                            user = name
                            text.insert(END, f"[Client {client_id}] Face Recognized As: {name}\n")
                            text.update_idletasks()
                            done = True
                            break
                    
                    if not done:
                        text.insert(END, f"[Client {client_id}] Face not recognized\n")
                        text.update_idletasks()
                        break
                    
                    if done:
                        break
                except Exception as e:
                    text.insert(END, f"[Client {client_id}] Error: {str(e)}\n")
                    text.update_idletasks()
    
    cap.release()        
    cv2.destroyAllWindows()

# Initialize client before creating GUI
initialize_client()
loadModel()

# Create GUI
main = tkinter.Tk()
main.title(f"Federated Learning - Client: {client_id} (Camera: {camera_id})")
main.geometry("1300x1200")

font = ('times', 16, 'bold')
title = Label(main, text=f'Federated Learning Based Face and Eye Blink Recognition\n[Client: {client_id} | Camera: {camera_id}]')
title.config(bg='chocolate', fg='white')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=0, y=5)

l1 = Label(main, text='Username')
l1.config(font=font)
l1.place(x=700, y=100)

tf1 = Entry(main, width=25)
tf1.config(font=font)
tf1.place(x=850, y=100)

font1 = ('times', 13, 'bold')
faceDetectionBtn = Button(main, text="Face Detection & Registration", command=faceDetection)
faceDetectionBtn.place(x=700, y=150)
faceDetectionBtn.config(font=font1)  

eyeblinkButton = Button(main, text="Eyeblink & Local Training", command=eyeBlink)
eyeblinkButton.place(x=700, y=200)
eyeblinkButton.config(font=font1)

updateButton = Button(main, text="Federated Update Model to Server", command=updateModel)
updateButton.place(x=700, y=250)
updateButton.config(font=font1) 

authButton = Button(main, text="Face Authentication", command=authentication)
authButton.place(x=700, y=300)
authButton.config(font=font1)

eyeauthButton = Button(main, text="Eye Blink Authentication", command=blinkAuth)
eyeauthButton.place(x=700, y=350)
eyeauthButton.config(font=font1)

font1 = ('times', 12, 'bold')
text = Text(main, height=30, width=80)
scroll = Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=10, y=100)
text.config(font=font1)

main.config(bg='light salmon')
main.mainloop()

