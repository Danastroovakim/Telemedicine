import os
import sys
import uuid
import socket
from contextlib import asynccontextmanager
from typing import Dict, Any

import httpx
from fastapi import FastAPI, HTTPException, status, Header, Request
from fastapi.responses import HTMLResponse
import uvicorn

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Единый клиент с пулом keep-alive соединений вместо создания
    # нового TCP-подключения на каждый проксируемый кадр/чанк
    app.state.backend_client = httpx.AsyncClient(
        limits=httpx.Limits(max_connections=200, max_keepalive_connections=100)
    )
    yield
    await app.state.backend_client.aclose()

app = FastAPI(title="Server 3: ВКС Телемедицина (API Gateway)", lifespan=lifespan)

VIDEO_SERVER_URL = "http://127.0.0.1:8001/api/v1/analyze-frame"
AUDIO_SERVER_URL = "http://127.0.0.1:8002/api/v1/analyze-audio"

rooms: Dict[str, Dict[str, Any]] = {}

def load_template(filename: str) -> str:
    path = os.path.join(os.path.dirname(__file__), "templates", filename)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

# --- Страницы ---

@app.get("/doctor", response_class=HTMLResponse)
def get_doctor_page():
    return load_template("doctor.html")

@app.get("/patient", response_class=HTMLResponse)
def get_patient_page():
    return load_template("patient.html")

# --- Управление комнатами и сигналинг WebRTC ---

@app.post("/rooms", status_code=status.HTTP_201_CREATED)
def create_room():
    room_id = uuid.uuid4().hex[:6].upper()
    doctor_token = uuid.uuid4().hex
    rooms[room_id] = {
        "doctor_token": doctor_token,
        "patient_token": None,
        "doctor_events": [],
        "patient_events": []
    }
    return {"room": room_id, "token": doctor_token}

@app.post("/rooms/{room}/join", status_code=status.HTTP_200_OK)
def join_room(room: str):
    if room not in rooms:
        raise HTTPException(status_code=404, detail="Комната не найдена")

    room_data = rooms[room]
    if room_data["patient_token"] is not None:
        raise HTTPException(status_code=400, detail="Комната уже занята")

    patient_token = uuid.uuid4().hex
    room_data["patient_token"] = patient_token
    return {"token": patient_token}

def authenticate(room: str, authorization: str) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Отсутствует Bearer токен")
    token = authorization.split("Bearer ")[1].strip()
    if room not in rooms:
        raise HTTPException(status_code=404, detail="Комната не найдена")

    if token == rooms[room]["doctor_token"]:
        return "doctor"
    elif token == rooms[room]["patient_token"]:
        return "patient"
    raise HTTPException(status_code=403, detail="Неверный токен")

@app.post("/rooms/{room}/events", status_code=status.HTTP_202_ACCEPTED)
def send_event(room: str, event: dict, authorization: str = Header(None)):
    role = authenticate(room, authorization)
    target_queue = "patient_events" if role == "doctor" else "doctor_events"
    rooms[room][target_queue].append(event)
    return {"status": "queued"}

@app.get("/rooms/{room}/events", status_code=status.HTTP_200_OK)
def get_events(room: str, after: int = 0, authorization: str = Header(None)):
    role = authenticate(room, authorization)
    queue = rooms[room]["doctor_events"] if role == "doctor" else rooms[room]["patient_events"]
    return {
        "events": queue[after:],
        "next_index": len(queue)
    }

# --- Проксирование видео на Сервер 1 ---

@app.post("/rooms/{room}/frames", status_code=status.HTTP_200_OK)
async def proxy_frame_analysis(room: str, request: Request, authorization: str = Header(None)):
    role = authenticate(room, authorization)
    if role != "patient":
        raise HTTPException(status_code=403, detail="Только пациент отправляет кадры")

    image_bytes = await request.body()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Пустой кадр")

    try:
        client = request.app.state.backend_client
        resp = await client.post(
            VIDEO_SERVER_URL,
            content=image_bytes,
            headers={"Content-Type": "image/jpeg"},
            timeout=5.0
        )
        resp.raise_for_status()
        result = resp.json()
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"Сервер видеоаналитики недоступен: {e}")

    rooms[room]["doctor_events"].append({
        "type": "face_analysis",
        "data": result
    })
    return {"status": "ok", "faces_count": result.get("faces_count", 0)}

# --- Проксирование аудио на Сервер 2 ---

@app.post("/rooms/{room}/audio", status_code=status.HTTP_200_OK)
async def proxy_audio_analysis(room: str, request: Request, authorization: str = Header(None)):
    role = authenticate(room, authorization)
    if role != "patient":
        raise HTTPException(status_code=403, detail="Только пациент отправляет аудио")

    audio_bytes = await request.body()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Пустой аудиофрагмент")

    try:
        client = request.app.state.backend_client
        resp = await client.post(
            AUDIO_SERVER_URL,
            content=audio_bytes,
            headers={"Content-Type": request.headers.get("Content-Type", "audio/webm")},
            timeout=60.0
        )
        resp.raise_for_status()
        result = resp.json()
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"Сервер аудиоаналитики недоступен: {e}")

    # Пересылаем событие врачу (включая raw_text и метрики для отладки)
    if result.get("has_speech") and result.get("sanitized_text"):
        rooms[room]["doctor_events"].append({
            "type": "audio_analysis",
            "data": {
                "timestamp": result["timestamp"],
                "raw_text": result.get("raw_text", ""),
                "text": result["sanitized_text"],
                "debug": result.get("debug", {})
            }
        })

    # Возвращаем полную отладочную сводку и в браузер пациента
    return result

def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip

if __name__ == "__main__":
    # На Windows-консолях с кодовой страницей cp1251 emoji в print() вызывают UnicodeEncodeError
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")

    local_ip = get_local_ip()
    port = 8000

    ssl_kwargs = {}
    if os.path.exists("cert.pem") and os.path.exists("key.pem"):
        ssl_kwargs = {"ssl_certfile": "cert.pem", "ssl_keyfile": "key.pem"}

    scheme = "https" if ssl_kwargs else "http"
    print("\n" + "=" * 55)
    print("🚀 ГЛАВНЫЙ СЕРВЕР (GATEWAY) ЗАПУЩЕН")
    print(f"💻 На ПК (Врач):          {scheme}://localhost:{port}/doctor")
    print(f"📱 На Телефоне (Пациент): {scheme}://{local_ip}:{port}/patient")
    print("=" * 55 + "\n")

    uvicorn.run(app, host="0.0.0.0", port=port, **ssl_kwargs)