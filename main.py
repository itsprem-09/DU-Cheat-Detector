import base64
import cv2
import numpy as np
import uvicorn
import json
import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

# Import your Logic Class
from proctoring_system import ProctoringSystem


# 1. Initialize FastAPI App
app = FastAPI()

# 2. CORS Setup
# This allows your Frontend to talk to this Backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://darshanums.in", 
        "http://darshanums.in",
        "*" # Fallback
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Helper Function: Base64 -> OpenCV Image (Video Decoder)
def base64_to_image(base64_string):
    """
    Converts the raw base64 string received from Frontend into a NumPy array (Image).
    """
    # Remove the metadata header if present (e.g., "data:image/jpeg;base64,")
    if "," in base64_string:
        base64_string = base64_string.split(",")[1]
        
    # Decode the string into bytes
    image_bytes = base64.b64decode(base64_string)
    
    # Convert bytes to numpy array
    np_arr = np.frombuffer(image_bytes, np.uint8) # np.uint8 says that the data is in 8-bit unsigned integer format (0-255)
    
    # Decode numpy array to OpenCV image (BGR format)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return img   

# dictionary to hold active users
active_sessions = {} 

# The Specific Route to Clean a Session
@app.get("/api/session/reset/{session_id}")
async def reset_session(session_id: str):
    """
    Hits this route to delete a specific user's session and cheat history.
    """
    if session_id in active_sessions:
        del active_sessions[session_id]
        print(f"SUCCESS: Session {session_id} wiped from memory.")
        return {"status": "success", "message": "Cheat count reset to 0."}
    
    return {"status": "ignored", "message": "Session already empty."}

# 4. The WebSocket Endpoint
@app.websocket("/ws/exam/{session_id}")
async def exam_endpoint(websocket: WebSocket, session_id: str):
    """
    Handles the real-time video stream for a single user.
    """
    
    # A. Accept the Connection
    await websocket.accept()
    print("Client Connected to Exam Session ID:", session_id)
    
    # Check if we already have a proctor system for this student
    if session_id not in active_sessions:
        print("Starting NEW session.")
        active_sessions[session_id] = ProctoringSystem(
            violation_threshold=1.5,
            threshold_violation_count=5,
            max_absence_time=3.0
        )
    else:
        print("Resuming EXISTING session.")
    
    # B. Initialize a NEW Proctoring System for THIS user
    # Each student gets their own "Proctor" instance.
    proctor = active_sessions[session_id]
    
    try:
        while True:
            # C. Receive Data(Packet) from Frontend
            # Expected JSON: { type: "video", payload: "..." }
            raw_data = await websocket.receive_text() # it will return the raw JSON string sent by the frontend.
            data_json = json.loads(raw_data) # it converts JSON string into a Python dictionary for easier access. Now you can access the image data using data_json["payload"].
            
            # video data(processing)
            if data_json["type"] == "video":
                frame = base64_to_image(data_json["payload"])
                
                if frame is None: 
                    print("Warning: Received an invalid video frame.")
                    continue
                
                # E. Process the Frame 
                # We call your class method!
                result_data, annotated_frame = await asyncio.to_thread(proctor.process_frame, frame)
                
                # F. Send Result Back to Frontend
                # We send the JSON data (status, cheat_count, etc.)
                await websocket.send_json(result_data)
                  
    except WebSocketDisconnect:
        # The connection is ALREADY closed. Do nothing here.
        print("Client Disconnected from Exam Session ID:", session_id)
        
    except Exception as e:
        # If some other code error happens, we try to close the socket.
        print(f"Connection Error: {e}")
        try:
            await websocket.close()
        except RuntimeError:
            pass # Ignore if it's already closed
        
    finally:
        # G. Cleanup
        # Crucial! Close log files and release memory when user leaves.
        pass
        
# 5. Run the Server (Optional - for local testing via 'python main.py')
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)