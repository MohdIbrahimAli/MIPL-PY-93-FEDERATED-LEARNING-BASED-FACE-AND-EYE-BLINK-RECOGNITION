"""
Automated Test Script for Federated Learning Face & Eye Blink Recognition
Tests all core functions without requiring camera/GUI interaction.
"""

import numpy as np
import cv2
import os
import sys
import socket
import struct
import pickle
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from federated_model import FaceBlinkModel, serialize_weights, deserialize_weights, federated_average

PASS = 0
FAIL = 0

def test(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        print(f"  [PASS] {name}")
        PASS += 1
    else:
        print(f"  [FAIL] {name} - {detail}")
        FAIL += 1

print("=" * 60)
print("AUTOMATED TEST SUITE")
print("=" * 60)

# ============================
# TEST 1: Model Files Exist
# ============================
print("\n--- Test 1: Model Files ---")
test("Haar Cascade exists", os.path.exists("model/haarcascade_frontalface_default.xml"))
test("Shape Predictor exists", os.path.exists("model/shape_predictor_68_face_landmarks.dat"))

# ============================
# TEST 2: OpenCV Haar Cascade
# ============================
print("\n--- Test 2: OpenCV Haar Cascade ---")
cascPath = "model/haarcascade_frontalface_default.xml"
faceCascade = cv2.CascadeClassifier(cascPath)
test("Cascade loaded", not faceCascade.empty())

# Create a test image with a simple shape (circle) to verify cascade doesn't crash
test_img = np.zeros((300, 300, 3), dtype=np.uint8)
gray = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
faces = faceCascade.detectMultiScale(gray, 1.3, 5)
test("Face detection runs on blank image", True)  # No crash = pass

# ============================
# TEST 3: dlib Shape Predictor
# ============================
print("\n--- Test 3: dlib Shape Predictor ---")
import dlib
from imutils import face_utils

detector = dlib.get_frontal_face_detector()
predictor_path = 'model/shape_predictor_68_face_landmarks.dat'
predictor = dlib.shape_predictor(predictor_path)
test("dlib detector created", detector is not None)
test("dlib predictor loaded", predictor is not None)

# ============================
# TEST 4: Eye Aspect Ratio
# ============================
print("\n--- Test 4: Eye Aspect Ratio (EAR) ---")
from scipy.spatial import distance as dist

def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

# Simulated open eye landmarks
open_eye = np.array([
    [0, 0], [1, 2], [3, 2], [4, 0], [3, -1], [1, -1]
], dtype=float)
ear_open = eye_aspect_ratio(open_eye)
test("EAR for open eye > 0.25", ear_open > 0.25, f"got {ear_open:.3f}")

# Simulated closed eye landmarks  
closed_eye = np.array([
    [0, 0], [1, 0.2], [3, 0.2], [4, 0], [3, -0.1], [1, -0.1]
], dtype=float)
ear_closed = eye_aspect_ratio(closed_eye)
test("EAR for closed eye < 0.25", ear_closed < 0.25, f"got {ear_closed:.3f}")

# ============================
# TEST 5: Federated Model
# ============================
print("\n--- Test 5: Federated Learning Model ---")
model = FaceBlinkModel(num_classes=3, learning_rate=0.001)
test("Model created", model is not None)
test("Model has weights", len(model.get_weights()) == 8)

# Test training with synthetic data
fake_encodings = np.random.randn(6, 128)  # 6 faces, 128-dim each
fake_labels = np.eye(3)[[0, 0, 1, 1, 2, 2]]  # 3 classes, 2 samples each

history = model.train_local(fake_encodings, fake_labels, epochs=5, batch_size=2, validation_split=0.0)
test("Local training completes", history is not None)

predictions = model.predict(fake_encodings[0])
test("Prediction shape correct", predictions.shape == (3,), f"got {predictions.shape}")
test("Predictions sum to ~1.0", abs(sum(predictions) - 1.0) < 0.01, f"got {sum(predictions):.4f}")

# ============================
# TEST 6: Weight Serialization
# ============================
print("\n--- Test 6: Weight Serialization ---")
weights = model.get_weights()
serialized = serialize_weights(weights)
test("Serialize has 'shapes' key", 'shapes' in serialized)
test("Serialize has 'weights' key", 'weights' in serialized)

deserialized = deserialize_weights(serialized)
test("Deserialize returns list", isinstance(deserialized, list))
test("Deserialize preserves count", len(deserialized) == len(weights))

# ============================
# TEST 7: Federated Averaging
# ============================
print("\n--- Test 7: Federated Averaging ---")
model2 = FaceBlinkModel(num_classes=3, learning_rate=0.001)
model2.train_local(np.random.randn(4, 128), np.eye(3)[[0, 1, 2, 0]], epochs=3, batch_size=2, validation_split=0.0)

weights1 = model.get_weights()
weights2 = model2.get_weights()

global_weights = federated_average([weights1, weights2], [6, 4])
test("FedAvg returns weights", global_weights is not None)
test("FedAvg correct layer count", len(global_weights) == 8)
test("FedAvg shapes match", all(g.shape == w.shape for g, w in zip(global_weights, weights1)))

# ============================
# TEST 8: Save/Load Weights
# ============================
print("\n--- Test 8: Save/Load Weights ---")
test_dir = "client_data/test_auto"
os.makedirs(test_dir, exist_ok=True)

model.save_weights(f"{test_dir}/test_weights.npy")
test("Weights saved", os.path.exists(f"{test_dir}/test_weights.npy"))

model3 = FaceBlinkModel(num_classes=3, learning_rate=0.001)
loaded = model3.load_weights(f"{test_dir}/test_weights.npy")
test("Weights loaded", loaded)

# Compare predictions after loading
pred_orig = model.predict(fake_encodings[0])
pred_loaded = model3.predict(fake_encodings[0])
test("Loaded weights produce same prediction", np.allclose(pred_orig, pred_loaded, atol=1e-5))

# ============================
# TEST 9: Client Data Dirs
# ============================
print("\n--- Test 9: Client Data Storage ---")
# Simulate saving face data
test_encodings = [np.random.randn(128) for _ in range(3)]
test_names = ["Alice", "Bob", "Charlie"]
np.save(f"{test_dir}/encoding", np.asarray(test_encodings))
np.save(f"{test_dir}/names", np.asarray(test_names))
test("Encodings saved", os.path.exists(f"{test_dir}/encoding.npy"))
test("Names saved", os.path.exists(f"{test_dir}/names.npy"))

loaded_enc = np.load(f"{test_dir}/encoding.npy")
loaded_names = np.load(f"{test_dir}/names.npy")
test("Encodings shape correct", loaded_enc.shape == (3, 128))
test("Names loaded correctly", list(loaded_names) == test_names)

# Blinks
test_blinks = [["Alice", 3], ["Bob", 5]]
np.save(f"{test_dir}/blinks", np.asarray(test_blinks))
loaded_blinks = np.load(f"{test_dir}/blinks.npy").tolist()
test("Blinks saved and loaded", loaded_blinks[0][0] == "Alice" and loaded_blinks[0][1] == "3")

# ============================
# TEST 10: Server Communication
# ============================
print("\n--- Test 10: Server Communication ---")

def send_pickle(sock, data):
    payload = pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack('>Q', len(payload)))
    sock.sendall(payload)

def recvall(sock, size):
    data = b''
    while len(data) < size:
        packet = sock.recv(size - len(data))
        if not packet:
            return None
        data += packet
    return data

def recv_pickle(sock):
    header = recvall(sock, 8)
    if not header:
        return None
    length = struct.unpack('>Q', header)[0]
    payload = recvall(sock, length)
    if not payload:
        return None
    return pickle.loads(payload)

try:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(10)
    s.connect(('localhost', 2222))
    test("Connected to server", True)
    
    weights = model.get_weights()
    send_data = {
        'client_id': 'test_auto',
        'weights': serialize_weights(weights),
        'data_size': 3,
        'names': test_names,
        'eyeblinks': test_blinks
    }
    
    send_pickle(s, send_data)
    test("Data sent to server", True)
    
    response = recv_pickle(s)
    test("Received response from server", response is not None)
    
    if response and not isinstance(response, dict) or (isinstance(response, dict) and 'error' not in response):
        global_w = deserialize_weights(response)
        test("Global weights received", len(global_w) == 8)
        
        model.set_weights(global_w)
        test("Global weights applied to model", True)
    else:
        test("Global weights received", False, f"Error: {response}")
    
    s.close()
except Exception as e:
    test("Server communication", False, str(e))

# ============================
# CLEANUP
# ============================
print("\n--- Cleanup ---")
import shutil
if os.path.exists(test_dir):
    shutil.rmtree(test_dir)
    test("Test data cleaned up", True)
if os.path.exists("global/test_auto"):
    shutil.rmtree("global/test_auto")
    test("Server test data cleaned up", True)

# ============================
# SUMMARY
# ============================
print("\n" + "=" * 60)
print(f"RESULTS: {PASS} passed, {FAIL} failed out of {PASS + FAIL} tests")
print("=" * 60)

if FAIL == 0:
    print("\nALL TESTS PASSED! Project is fully functional.")
else:
    print(f"\n{FAIL} test(s) FAILED. Please check the issues above.")
