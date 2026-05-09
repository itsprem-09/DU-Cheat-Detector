from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import json
import uvicorn


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

active_sessions = {}

@app.websocket("/ws/exam/{session_id}")
async def exam_endpoint(websocket: WebSocket, session_id: str):
    await websocket.accept()
    
    # Simple state tracking instead of heavy AI objects
    if session_id not in active_sessions:
        active_sessions[session_id] = {"cheats": 0, "status": "SAFE"}
        
    session = active_sessions[session_id]
    
    try:
        while True:
            # Receiving tiny text packets instead of massive images
            raw_data = await websocket.receive_text()
            data = json.loads(raw_data)
            
            if data["type"] == "violation":
                session["cheats"] += 1
                session["status"] = "WARNING"
                
                # Send back the updated count to display on the UI
                await websocket.send_json({
                    "status": session["status"],
                    "cheat_count": session["cheats"],
                    "violation": data["violation_type"]
                })
                
    except WebSocketDisconnect:
        pass
    
if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)