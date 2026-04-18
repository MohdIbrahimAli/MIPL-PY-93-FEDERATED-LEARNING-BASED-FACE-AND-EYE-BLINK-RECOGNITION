import socket 
from threading import Thread 
from socketserver import ThreadingMixIn
import pickle
import numpy as np
import os

# Store client data separately for each client
client_models = {}
running = True

def ensure_client_dir(client_id):
    """Ensure directory exists for client data"""
    client_dir = f"global/client_{client_id}"
    if not os.path.exists(client_dir):
        os.makedirs(client_dir)
    return client_dir

def startCentralizedServer():
    class UpdateModel(Thread): 
 
        def __init__(self, ip, port, conn): 
            Thread.__init__(self) 
            self.ip = ip 
            self.port = port 
            self.conn = conn
            print('Request received from Client IP : ' + ip + ' with port no : ' + str(port) + "\n") 
 
        def run(self): 
            try:
                # Receive client_id first
                client_id_data = self.conn.recv(1024)
                client_id = client_id_data.decode('utf-8')
                print(f"Client ID: {client_id}")
                
                # Ensure client directory exists
                client_dir = ensure_client_dir(client_id)
                
                # Receive model data
                data = self.conn.recv(1000000)
                data = pickle.loads(data)
                encodings = data[0]
                names = data[1]
                blinks = data[2]
                
                # Save client-specific data
                np.save(f"{client_dir}/encoding", encodings)
                np.save(f"{client_dir}/names", names)
                np.save(f"{client_dir}/blinks", blinks)
                
                # Store in memory for this session
                client_models[client_id] = {
                    'encodings': encodings,
                    'names': names,
                    'blinks': blinks
                }
                
                print(f"Global model successfully updated for client: {client_id}")
                self.conn.send(str('Model updated to server successfully').encode())
            except Exception as e:
                print(f"Error handling client {self.ip}: {str(e)}")
                self.conn.send(str(f'Error: {str(e)}').encode())
            finally:
                self.conn.close()
        
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM) 
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1) 
    server.bind(('localhost', 2222))
    print("Centralized Server Started & waiting for incoming connections\n")
    print("Server supports multiple concurrent clients with complete data isolation\n\n")
    
    try:
        while running:
            server.listen(4)
            (conn, (ip, port)) = server.accept()
            newthread = UpdateModel(ip, port, conn) 
            newthread.start() 
    except KeyboardInterrupt:
        print("Server shutting down...")
        server.close()
    
def startServer():
    Thread(target=startCentralizedServer, daemon=True).start()

if __name__ == "__main__":
    startServer()
    # Keep server running
    try:
        while True:
            pass
    except KeyboardInterrupt:
        print("Server stopped")
        running = False

