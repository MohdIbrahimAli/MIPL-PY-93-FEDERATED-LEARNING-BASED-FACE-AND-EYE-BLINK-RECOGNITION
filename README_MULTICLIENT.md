# Federated Learning - Multi-Client System

## Overview
This system has been upgraded to support multiple concurrent clients, each with:
- **Independent Camera Feed**: Each client can use a different camera (camera ID 0, 1, 2, etc.)
- **Complete Data Privacy**: Client 1's data is completely isolated from Client 2, etc.
- **Federated Learning**: Each client trains locally and can update the global server model
- **Error Handling**: Registration errors are handled gracefully with user messages instead of crashes

## Key Features

### 1. Multi-Client Support
- Run multiple client instances simultaneously
- Each client has a unique Client ID
- Each client uses its own camera device
- Complete data isolation per client

### 2. Data Privacy
- Each client's data is stored in `client_data/[CLIENT_ID]/` directory
- Face encodings, names, and blink data are stored separately
- No data leakage between clients
- Server maintains separate model for each client in `global/client_[CLIENT_ID]/`

### 3. Error Handling
- **Already Registered Face**: Shows message "User '[username]' is already registered in this client!" instead of crashing
- **Face Detection Errors**: User-friendly error messages for all operations
- **Server Connection Errors**: Connection failures are caught and reported

### 4. Camera Support
- Each client can use a different camera (0, 1, 2, etc.)
- Camera ID is selectable when the client starts
- Multiple physical cameras can be connected simultaneously

## Running the System

### Step 1: Start the Server
```bash
python Server.py
```
The server will start and wait for client connections. It prints:
```
Centralized Server Started & waiting for incoming connections

Server supports multiple concurrent clients with complete data isolation
```

### Step 2: Run Multiple Clients

You can run clients in any of these ways:

#### Option A: Using Batch Files
Open separate command prompts for each client:
```bash
# Terminal 1: Run Client 1
runClient1.bat

# Terminal 2: Run Client 2
runClient2.bat

# Terminal 3: Run Client 3
runClient3.bat
```

#### Option B: Generic Client Launcher
```bash
runClientGeneric.bat
```
This will prompt you to enter:
- **Client ID**: e.g., "Client_A", "Client_1", "Alice", etc.
- **Camera ID**: e.g., 0 (default), 1, 2, etc.

#### Option C: Python Direct
```bash
python Main.py
```
This will also prompt for Client ID and Camera ID.

## Directory Structure

### Client Data (Per Client)
```
client_data/
├── Client_1/
│   ├── encoding.npy
│   ├── names.npy
│   ├── blinks.npy
│   └── test_*.png (temporary test images)
├── Client_2/
│   ├── encoding.npy
│   ├── names.npy
│   ├── blinks.npy
│   └── test_*.png
└── ...
```

### Server Global Model (Per Client)
```
global/
├── client_Client_1/
│   ├── encoding.npy
│   ├── names.npy
│   └── blinks.npy
├── client_Client_2/
│   ├── encoding.npy
│   ├── names.npy
│   └── blinks.npy
└── ...
```

## Usage Workflow

### For Each Client:

1. **Face Registration**
   - Enter username
   - Click "Face Detection & Registration"
   - Position face in front of camera
   - Press 'q' to capture and register
   - System shows: "User already registered!" if user exists in THIS CLIENT ONLY
   - Or: "Face Registration Completed Successfully!"

2. **Eye Blink Training**
   - Click "Eyeblink & Local Training"
   - Perform eye blinks in front of camera
   - Press 'q' when done
   - System saves blink pattern for this client

3. **Update Server**
   - Click "Federated Update Model to Server"
   - Client's local model is sent to server
   - Server confirms: "Model updated to server successfully"
   - Each client's data remains isolated on server

4. **Face Authentication**
   - Click "Face Authentication"
   - Position registered face in front of camera
   - Press 'q' when face is visible
   - System recognizes: "Face Recognized As: [username]"

5. **Eye Blink Authentication**
   - Click "Eye Blink Authentication"
   - Perform registered blink pattern
   - System authenticates when pattern matches

## Important Notes

### Data Isolation
- **Client 1** can only register users that belong to Client 1
- **Client 2** can register a user with the same name as Client 1 - they are different users!
- Each client has its own face encodings and blink patterns
- Server maintains separate models for each client

### Multi-Camera Setup
- To use multiple cameras, ensure they are connected to the system
- Use camera IDs: 0 (primary), 1 (secondary), 2 (tertiary), etc.
- You can test camera availability by running a simple Python script:
  ```python
  import cv2
  for i in range(5):
      cap = cv2.VideoCapture(i)
      if cap.isOpened():
          print(f"Camera {i} is available")
          cap.release()
  ```

### Error Recovery
- If a client crashes, simply restart it
- All previous data is preserved in `client_data/[CLIENT_ID]/`
- Other clients are not affected
- Server continues running

### Common Issues

**Issue**: "Face not detected" error
- **Solution**: Ensure good lighting and face is clearly visible

**Issue**: Camera not working
- **Solution**: Check camera ID (try 0, 1, 2, etc.)
- **Solution**: Check camera permissions on your system

**Issue**: "Already registered" message
- **Expected Behavior**: This means the user already exists in this client
- **Solution**: Use a different username or delete the user from client data

**Issue**: Server not responding
- **Solution**: Ensure Server.py is running on the same machine
- **Solution**: Check firewall settings for port 2222

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Central Server (Port 2222)                │
│  - Receives model updates from all clients                  │
│  - Maintains separate model per client in global/client_*/ │
│  - Handles concurrent connections from multiple clients     │
└──────────────────────────┬──────────────────────────────────┘
       │                    │                    │
       ▼                    ▼                    ▼
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│   Client 1      │  │   Client 2      │  │   Client 3      │
│  (Camera 0)     │  │  (Camera 1)     │  │  (Camera 2)     │
│                 │  │                 │  │                 │
│ Local Data:     │  │ Local Data:     │  │ Local Data:     │
│ - faces.npy     │  │ - faces.npy     │  │ - faces.npy     │
│ - names.npy     │  │ - names.npy     │  │ - names.npy     │
│ - blinks.npy    │  │ - blinks.npy    │  │ - blinks.npy    │
│                 │  │                 │  │                 │
│ GUI Window 1    │  │ GUI Window 2    │  │ GUI Window 3    │
└─────────────────┘  └─────────────────┘  └─────────────────┘
```

## Security & Privacy
- Each client's data is isolated and never mixed with other clients
- Server stores data separately per client
- No client can access another client's face encodings or blink patterns
- All data is stored locally on each machine

## Support
For issues or questions, ensure:
1. Server is running
2. Each client uses a unique Client ID
3. Camera devices are properly connected
4. Python virtual environment is activated

Enjoy the secure, multi-client federated learning system!
