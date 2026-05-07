import socket 
from threading import Thread 
from socketserver import ThreadingMixIn
import struct
import pickle
import numpy as np
import os
from federated_model import federated_average, serialize_weights, deserialize_weights

# Store client data separately for each client
client_models = {}
running = True


def send_pickle(sock, data):
    payload = pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack('>Q', len(payload)))
    sock.sendall(payload)


def recv_pickle(sock):
    header = recvall(sock, 8)
    if not header:
        return None
    length = struct.unpack('>Q', header)[0]
    payload = recvall(sock, length)
    if not payload:
        return None
    return pickle.loads(payload)


def recvall(sock, size):
    data = b''
    while len(data) < size:
        packet = sock.recv(size - len(data))
        if not packet:
            return None
        data += packet
    return data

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
                payload = recv_pickle(self.conn)
                if payload is None:
                    raise RuntimeError('No data received from client')
                
                client_id = payload.get('client_id')
                if not client_id:
                    raise ValueError('Missing client_id')
                
                print(f"Client ID: {client_id}")
                client_dir = ensure_client_dir(client_id)
                
                client_weights = deserialize_weights(payload.get('weights'))
                data_size = payload.get('data_size', 0)
                names = payload.get('names', [])
                blinks = payload.get('eyeblinks', [])
                
                np.save(f"{client_dir}/names", np.asarray(names))
                np.save(f"{client_dir}/blinks", np.asarray(blinks))
                
                client_models[client_id] = {
                    'weights': client_weights,
                    'data_size': data_size,
                    'names': names,
                    'blinks': blinks
                }
                
                client_weights_list = [entry['weights'] for entry in client_models.values()]
                client_sizes = [entry['data_size'] for entry in client_models.values()]
                global_weights = federated_average(client_weights_list, client_sizes)
                
                if global_weights is None:
                    global_weights = client_weights
                
                send_pickle(self.conn, serialize_weights(global_weights))
                
                print(f"Global model successfully updated for client: {client_id}")
            except Exception as e:
                print(f"Error handling client {self.ip}: {str(e)}")
                try:
                    send_pickle(self.conn, {'error': str(e)})
                except Exception:
                    pass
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

