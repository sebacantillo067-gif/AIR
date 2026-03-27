"""
DroneEye Backend Server
FastAPI + WebSocket + YOLOv8 Detection Engine
"""

import asyncio
import base64
import json
import logging
import time
import uuid
from datetime import datetime
from typing import Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
import jwt

# ─── Config ───────────────────────────────────────────────────────────────────
SECRET_KEY = "your-secret-key-change-in-production"
ALGORITHM = "HS256"
MODEL_PATH = "models/drone_yolo.pt"   # YOLOv8 fine-tuned weights
CONFIDENCE_THRESHOLD = 0.45
IOU_THRESHOLD = 0.45
MAX_CONNECTIONS = 50
FRAME_SKIP = 2          # process every Nth frame (balances load vs latency)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("droneeye")

app = FastAPI(title="DroneEye API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

security = HTTPBearer()

# ─── In-memory stores (replace with Redis/DB in production) ───────────────────
active_connections: Dict[str, WebSocket] = {}
event_log: List[dict] = []
device_registry: Dict[str, dict] = {}

# ─── YOLO model (lazy-loaded) ─────────────────────────────────────────────────
_model = None

def get_model():
    global _model
    if _model is None:
        try:
            from ultralytics import YOLO
            _model = YOLO(MODEL_PATH)
            logger.info("YOLOv8 model loaded successfully")
        except Exception as e:
            logger.warning(f"Custom model not found, using YOLOv8n base: {e}")
            from ultralytics import YOLO
            _model = YOLO("yolov8n.pt")   # fallback – fine-tune for production
    return _model


# ─── Auth helpers ─────────────────────────────────────────────────────────────
def create_token(device_id: str) -> str:
    payload = {"sub": device_id, "iat": time.time(), "exp": time.time() + 86400}
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

def verify_token(token: str) -> str:
    try:
        data = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return data["sub"]
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")


# ─── Detection engine ─────────────────────────────────────────────────────────
def detect_drones(frame_bytes: bytes) -> dict:
    """Run YOLOv8 inference on a JPEG frame. Returns detections + annotated frame."""
    arr = np.frombuffer(frame_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return {"detections": [], "annotated": None}

    model = get_model()
    results = model(img, conf=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD, verbose=False)[0]

    detections = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        # Filter to drone-related classes; adapt class names to your model
        if label.lower() not in ("drone", "uav", "quadcopter", "airplane", "bird"):
            continue
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # Annotate frame
        color = (0, 255, 80) if label.lower() in ("drone", "uav", "quadcopter") else (255, 200, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"{label} {conf:.0%}", (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        cv2.circle(img, (cx, cy), 4, (255, 255, 255), -1)

        detections.append({
            "label": label,
            "confidence": round(conf, 3),
            "bbox": [x1, y1, x2, y2],
            "center": [cx, cy],
        })

    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
    annotated_b64 = base64.b64encode(buf.tobytes()).decode()

    return {"detections": detections, "annotated": annotated_b64}


# ─── REST endpoints ───────────────────────────────────────────────────────────
class RegisterRequest(BaseModel):
    device_name: str
    location: Optional[str] = None

@app.post("/api/register")
async def register_device(req: RegisterRequest):
    device_id = str(uuid.uuid4())[:8]
    token = create_token(device_id)
    device_registry[device_id] = {
        "id": device_id,
        "name": req.device_name,
        "location": req.location,
        "registered_at": datetime.utcnow().isoformat(),
        "status": "offline",
    }
    logger.info(f"Device registered: {device_id} ({req.device_name})")
    return {"device_id": device_id, "token": token}

@app.get("/api/devices")
async def list_devices(creds: HTTPAuthorizationCredentials = Depends(security)):
    verify_token(creds.credentials)
    return {"devices": list(device_registry.values())}

@app.get("/api/events")
async def get_events(
    limit: int = 50,
    creds: HTTPAuthorizationCredentials = Depends(security)
):
    verify_token(creds.credentials)
    return {"events": event_log[-limit:][::-1]}

@app.get("/api/stats")
async def get_stats(creds: HTTPAuthorizationCredentials = Depends(security)):
    verify_token(creds.credentials)
    drone_events = [e for e in event_log if e.get("type") == "drone_detected"]
    return {
        "total_events": len(event_log),
        "drone_detections": len(drone_events),
        "active_devices": len(active_connections),
        "registered_devices": len(device_registry),
    }

@app.get("/health")
async def health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


# ─── WebSocket handler ────────────────────────────────────────────────────────
@app.websocket("/ws/{device_id}")
async def websocket_endpoint(ws: WebSocket, device_id: str, token: str = ""):
    # Authenticate
    try:
        verified_id = verify_token(token)
        if verified_id != device_id:
            await ws.close(code=1008)
            return
    except HTTPException:
        await ws.close(code=1008)
        return

    if len(active_connections) >= MAX_CONNECTIONS:
        await ws.close(code=1013)
        return

    await ws.accept()
    active_connections[device_id] = ws
    if device_id in device_registry:
        device_registry[device_id]["status"] = "online"
    logger.info(f"WS connected: {device_id} | active={len(active_connections)}")

    frame_count = 0
    try:
        while True:
            data = await ws.receive_text()
            msg = json.loads(data)

            if msg.get("type") != "frame":
                continue

            frame_count += 1
            if frame_count % FRAME_SKIP != 0:
                # Send back a lightweight ack without processing
                await ws.send_text(json.dumps({"type": "ack", "frame": frame_count}))
                continue

            # Decode base64 JPEG
            frame_bytes = base64.b64decode(msg["data"])
            geo = msg.get("geo")   # {lat, lng} from device GPS

            # Offload CPU-heavy detection to thread pool
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, detect_drones, frame_bytes)

            response = {
                "type": "detection",
                "frame": frame_count,
                "timestamp": datetime.utcnow().isoformat(),
                "detections": result["detections"],
                "annotated": result["annotated"],
                "geo": geo,
            }

            if result["detections"]:
                # Log event
                event = {
                    "id": str(uuid.uuid4())[:8],
                    "type": "drone_detected",
                    "device_id": device_id,
                    "timestamp": response["timestamp"],
                    "detections": result["detections"],
                    "geo": geo,
                }
                event_log.append(event)
                if len(event_log) > 1000:
                    event_log.pop(0)

                logger.warning(f"DRONE DETECTED by {device_id}: {result['detections']}")

                # Broadcast alert to all connected dashboards
                alert = {"type": "alert", **event}
                disconnected = []
                for cid, cws in active_connections.items():
                    if cid != device_id:
                        try:
                            await cws.send_text(json.dumps(alert))
                        except Exception:
                            disconnected.append(cid)
                for cid in disconnected:
                    active_connections.pop(cid, None)

            await ws.send_text(json.dumps(response))

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"WS error {device_id}: {e}")
    finally:
        active_connections.pop(device_id, None)
        if device_id in device_registry:
            device_registry[device_id]["status"] = "offline"
        logger.info(f"WS disconnected: {device_id}")
