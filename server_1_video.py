import asyncio
import base64
import datetime
import sys
import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
import uvicorn

app = FastAPI(title="Server 1: Video Face Detection API")

# На Windows-консолях с кодовой страницей cp1251 emoji в print() вызывают UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")

# Инициализация каскада Хаара для поиска лиц
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Каскад Хаара замедляется квадратично от разрешения: детектируем на
# уменьшенной копии, а рамки рисуем на оригинале
DETECT_MAX_WIDTH = 640

def process_frame(image_bytes: bytes) -> dict:
    """CPU-bound обработка кадра; вызывается в рабочем потоке, чтобы не блокировать event loop."""
    nparr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Ошибка декодирования JPEG")

    height, width = frame.shape[:2]
    scale = min(1.0, DETECT_MAX_WIDTH / width)
    if scale < 1.0:
        small = cv2.resize(frame, (int(width * scale), int(height * scale)))
    else:
        small = frame

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
    )

    for (x, y, w, h) in faces:
        x, y, w, h = (int(v / scale) for v in (x, y, w, h))
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(
            frame, "Patient Face", (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
        )

    _, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    b64_image = base64.b64encode(buffer).decode("utf-8")

    return {
        "timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
        "faces_count": len(faces),
        "face_detected": len(faces) > 0,
        "image": f"data:image/jpeg;base64,{b64_image}"
    }

@app.post("/api/v1/analyze-frame")
async def analyze_frame(request: Request):
    image_bytes = await request.body()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Пустой кадр")
    return await asyncio.to_thread(process_frame, image_bytes)

if __name__ == "__main__":
    print("📷 Сервер 1 (Видеоаналитика) запущен на http://127.0.0.1:8001")
    uvicorn.run(app, host="127.0.0.1", port=8001)