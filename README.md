# DroneEye — Documentación Técnica

## Descripción General

**DroneEye** es una plataforma de detección de drones en tiempo real que utiliza teléfonos móviles como cámaras de vigilancia distribuidas. El video capturado se transmite por WebSocket cifrado a un servidor que ejecuta YOLOv8, devuelve las detecciones anotadas al dispositivo y emite alertas globales a todos los clientes conectados.

---

## Arquitectura del Sistema

```
[Teléfono Móvil / PWA]
        │  HTTPS / WSS
        ▼
[Nginx Reverse Proxy]  ◄── TLS termination, rate limiting
        │
        ▼
[FastAPI Backend]
   ├── REST API  (/api/*)
   │     ├── POST /api/register
   │     ├── GET  /api/devices
   │     ├── GET  /api/events
   │     └── GET  /api/stats
   │
   └── WebSocket  (/ws/{device_id})
         ├── Recibe frames JPEG en base64
         ├── YOLOv8 → detections[]
         ├── Devuelve frame anotado
         └── Broadcast alertas a otros clientes
```

---

## Flujo de Datos

```
1. REGISTRO
   App → POST /api/register {device_name, location}
   Server → {device_id, token (JWT, 24h)}

2. CONEXIÓN WEBSOCKET
   App → WSS /ws/{device_id}?token={jwt}
   Server verifica token → acepta conexión

3. STREAMING
   App captura frame (canvas.toBlob → JPEG base64)
   App → WS.send({type:"frame", data:b64, geo:{lat,lng}})
   Server decodifica → numpy array
   YOLOv8 infiere → detections[]
   Server anotación → frame JPEG base64
   Server → WS.send({type:"detection", detections, annotated, geo})

4. DETECCIÓN POSITIVA
   Server loguea evento en memoria
   Server → broadcast a todos los WS activos {type:"alert", ...}
   App muestra banner, vibra, log de evento

5. DASHBOARD
   App → GET /api/stats (polling cada 10s)
   App renderiza stats y mini-gráfico
```

---

## API Reference

### POST `/api/register`
Registra un nuevo dispositivo y devuelve un JWT.

**Body:**
```json
{
  "device_name": "Puesto Norte",
  "location": "Sector A"
}
```

**Response:**
```json
{
  "device_id": "a1b2c3d4",
  "token": "eyJ..."
}
```

---

### GET `/api/events?limit=50`
Devuelve los últimos N eventos.

**Headers:** `Authorization: Bearer {token}`

**Response:**
```json
{
  "events": [
    {
      "id": "x1y2z3w4",
      "type": "drone_detected",
      "device_id": "a1b2c3d4",
      "timestamp": "2024-01-15T14:32:10.123Z",
      "detections": [
        {
          "label": "drone",
          "confidence": 0.87,
          "bbox": [120, 80, 340, 220],
          "center": [230, 150]
        }
      ],
      "geo": {"lat": 10.9639, "lng": -74.7964}
    }
  ]
}
```

---

### GET `/api/stats`
Métricas globales de la plataforma.

**Response:**
```json
{
  "total_events": 42,
  "drone_detections": 7,
  "active_devices": 3,
  "registered_devices": 10
}
```

---

### WebSocket `/ws/{device_id}?token={jwt}`

**Mensaje del cliente (frame):**
```json
{
  "type": "frame",
  "data": "/9j/4AAQSkZJRgAB...",
  "geo": {"lat": 10.9639, "lng": -74.7964}
}
```

**Respuesta del servidor (detección):**
```json
{
  "type": "detection",
  "frame": 120,
  "timestamp": "2024-01-15T14:32:10.123Z",
  "detections": [...],
  "annotated": "/9j/...",
  "geo": {...}
}
```

**Broadcast de alerta (a otros dispositivos):**
```json
{
  "type": "alert",
  "device_id": "a1b2c3d4",
  "detections": [...],
  "geo": {...}
}
```

---

## Modelo de IA

### YOLOv8 (servidor)
- **Base:** `yolov8n.pt` (nano) o `yolov8s.pt` (small)
- **Input:** 640×640 px
- **Clases:** drone, bird, airplane
- **Inferencia CPU:** ~80–150ms/frame
- **Inferencia GPU (T4):** ~8–15ms/frame
- **Fine-tuning:** ver `ml/train.py`

### Dataset recomendados
- [DUT Anti-UAV](https://github.com/wangdongdut/DUT-Anti-UAV)
- [Drone-vs-Bird Challenge](https://github.com/volare/drone-vs-bird-challenge)
- Datos propios etiquetados con [Label Studio](https://labelstud.io/)

### TFLite (opcional, on-device)
Para procesar en el dispositivo móvil sin conexión:
```bash
python ml/train.py --mode export
# genera: backend/models/drone_yolo_int8.tflite
```

---

## Instalación y Despliegue

### Requisitos
- Docker + Docker Compose v2
- (Opcional) NVIDIA GPU + nvidia-container-toolkit
- Dominio con certificado TLS (Let's Encrypt)

### Pasos

```bash
# 1. Clonar el repositorio
git clone https://github.com/tu-usuario/droneeye
cd droneeye

# 2. Configurar variables de entorno
cp .env.example .env
# Editar SECRET_KEY en .env

# 3. Colocar el modelo entrenado (o usar el base)
# Los pesos van en: backend/models/drone_yolo.pt
# Si no existe, el servidor usa yolov8n.pt automáticamente

# 4. Certificados TLS (producción)
mkdir certs
# Copiar fullchain.pem y privkey.pem de Let's Encrypt

# 5. Levantar la plataforma
docker compose up -d --build

# 6. Verificar
curl https://tu-servidor.com/health
```

### Acceso
- **PWA móvil:** `https://tu-servidor.com`
- **API docs:** `https://tu-servidor.com/docs` (FastAPI Swagger UI)

---

## Seguridad

| Capa | Mecanismo |
|------|-----------|
| Transporte | HTTPS/WSS (TLS 1.2/1.3) |
| Autenticación | JWT firmado (HS256, 24h TTL) |
| Rate limiting | Nginx: 30 req/min por IP |
| Validación frames | Solo base64 JPEG aceptado |
| CORS | Configurar origins en producción |
| Secretos | Variables de entorno, nunca en código |

---

## Escalabilidad

Para múltiples servidores:
1. Reemplazar `dict` en memoria por **Redis** (pub/sub para alertas)
2. Agregar **PostgreSQL** para persistencia de eventos
3. Distribuir inferencia con **Celery** + workers GPU
4. Load balancer (HAProxy/AWS ALB) sobre múltiples instancias FastAPI

```
[Nginx LB]
   ├── Backend-1 (FastAPI + YOLOv8)
   ├── Backend-2 (FastAPI + YOLOv8)
   └── Backend-3 (FastAPI + YOLOv8)
          │
        [Redis]  ← pub/sub para alertas entre instancias
          │
       [PostgreSQL]  ← eventos persistentes
```

---

## Estructura del Proyecto

```
droneeye/
├── backend/
│   ├── server.py          ← FastAPI + WebSocket + detección
│   ├── requirements.txt
│   ├── Dockerfile
│   └── models/            ← pesos YOLOv8 (.pt)
├── frontend/
│   └── index.html         ← PWA (cámara + dashboard + eventos)
├── ml/
│   └── train.py           ← fine-tuning YOLOv8 + export TFLite
├── nginx/
│   └── nginx.conf
├── docker-compose.yml
└── README.md              ← este archivo
```

---

## Rendimiento Esperado

| Escenario | FPS a servidor | Latencia detección | Precisión* |
|-----------|---------------|-------------------|------------|
| CPU servidor (4 cores) | 3–5 | 200–400ms | ~75% mAP |
| GPU servidor (T4) | 10–15 | 30–80ms | ~75% mAP |
| TFLite on-device | 5–8 | 80–150ms | ~68% mAP |

*Con fine-tuning en dataset de drones reales.

---

## Licencia
MIT — uso libre con atribución.
