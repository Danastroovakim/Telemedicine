import os
import sys
import shutil
import time
import tempfile
import datetime
import asyncio
import threading
import numpy as np
import httpx
import whisper
from fastapi import FastAPI, HTTPException, Request
import uvicorn

# На Windows-консолях с кодовой страницей cp1251 emoji в print() вызывают UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")

# Если установлен imageio-ffmpeg, автоматически прокидываем его в PATH
try:
    import imageio_ffmpeg
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    ffmpeg_dir = os.path.dirname(ffmpeg_exe)
    target_ffmpeg = os.path.join(ffmpeg_dir, "ffmpeg.exe")
    if not os.path.exists(target_ffmpeg):
        shutil.copy(ffmpeg_exe, target_ffmpeg)
    os.environ["PATH"] += os.pathsep + ffmpeg_dir
except ImportError:
    pass

app = FastAPI(title="Server 2: Audio Whisper + LLM PII Redaction API")

WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "base")
# gigachat (по умолчанию, облако Сбера) или ollama (локальная модель)
LLM_BACKEND = os.getenv("LLM_BACKEND", "gigachat").lower()
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

if LLM_BACKEND == "gigachat":
    from gigachat_client import gigachat
else:
    # Общий клиент с пулом соединений вместо создания на каждый запрос
    ollama_client = httpx.AsyncClient(timeout=30.0)

# Поставьте True, чтобы сохранять последний аудиофрагмент на диск для проверки микрофона
SAVE_DEBUG_AUDIO = True
DEBUG_AUDIO_PATH = os.path.join(os.path.dirname(__file__), "debug_last_chunk.webm")

print(f"⏳ Загрузка модели Whisper ({WHISPER_MODEL_NAME})...")
asr_model = whisper.load_model(WHISPER_MODEL_NAME)
print("✅ Модель Whisper загружена.")

whisper_lock = threading.Lock()

SYSTEM_PROMPT = (
    "Ты — модуль фильтрации персональных данных в медицинской системе. "
    "Замени в тексте пациента любые ФИО, имена, фамилии, номера телефонов, "
    "адреса проживания, email, паспортные данные, СНИЛС, ОМС и точные даты рождения "
    "на тег [СКРЫТО]. Медицинские симптомы, жалобы и общий контекст оставь без изменений. "
    "Верни ТОЛЬКО итоговый обезличенный текст без комментариев и пояснений.\n"
    "ВАЖНО:\n"
    "- Заменяй ТОЛЬКО сами персональные данные, а не весь текст целиком.\n"
    "- Если персональных данных в тексте нет — верни текст без изменений.\n"
    "- Температуру, давление, дозировки лекарств и другие медицинские показатели НЕ скрывай.\n"
    "- Ответ, состоящий из одного лишь тега [СКРЫТО], недопустим, "
    "если только весь исходный текст не является персональными данными.\n"
    "Пример: «Меня зовут Иван Петров, болит голова, телефон 89123456789» → "
    "«Меня зовут [СКРЫТО], болит голова, телефон [СКРЫТО]»"
)

INITIAL_PROMPT = (
    "Разговор пациента и врача на приеме в телемедицине. "
    "Жалобы на здоровье, симптомы, самочувствие, давление, температура."
)

def transcribe_file(filepath: str) -> dict:
    t0 = time.perf_counter()
    try:
        audio = whisper.load_audio(filepath)
        duration_sec = audio.size / 16000.0
        max_amp = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
        rms_amp = float(np.sqrt(np.mean(audio**2))) if audio.size > 0 else 0.0

        print(
            f"📊 [AUDIO SIGNAL] Длительность: {duration_sec:.2f} с | "
            f"Пиковая: {max_amp:.4f} | RMS: {rms_amp:.4f}"
        )

        # Отсекаем слишком короткие чанки
        if audio.size < 16000:  # меньше 1 секунды
            return {"text": "", "duration": duration_sec, "max_amp": max_amp, "status": "too_short"}

        # Отсекаем фоновый шум: ориентируемся на RMS и пик
        # Нормальная речь обычно дает RMS > 0.015 и max_amp > 0.05
        if max_amp < 0.03 or rms_amp < 0.008:
            print("   🔇 Пропуск: уровень сигнала ниже порога слышимой речи.")
            return {"text": "", "duration": duration_sec, "max_amp": max_amp, "status": "silence"}

        with whisper_lock:
            result = asr_model.transcribe(
                audio,
                language="ru",
                fp16=False,
                condition_on_previous_text=False,
                temperature=0.0,
                initial_prompt=INITIAL_PROMPT,
                no_speech_threshold=0.5,           # Отсекать чанки без членораздельной речи
                compression_ratio_threshold=2.2    # Отсекать зацикленные галлюцинации
            )

        text = result.get("text", "").strip()

        # Фильтрация типичных галлюцинаций Whisper на русском языке
        hallucinations = [
            "спасибо за просмотр", "субтитры", "редактор субтитров",
            "продолжение следует", "до новых встреч", "ставьте лайки"
        ]
        if any(h in text.lower() for h in hallucinations) and len(text.split()) < 6:
            text = ""

        dt = time.perf_counter() - t0
        return {
            "text": text,
            "duration": round(duration_sec, 2),
            "max_amp": round(max_amp, 4),
            "whisper_time_sec": round(dt, 2),
            "status": "ok" if text else "no_speech_detected"
        }
    except Exception as e:
        return {"text": "", "duration": 0.0, "max_amp": 0.0, "status": f"error: {e}"}

async def sanitize_text(raw_text: str) -> str:
    if not raw_text:
        return ""
    if LLM_BACKEND == "gigachat":
        sanitized = await sanitize_text_with_gigachat(raw_text)
    else:
        sanitized = await sanitize_text_with_ollama(raw_text)
    return guard_sanitized(raw_text, sanitized)

def guard_sanitized(raw_text: str, sanitized: str) -> str:
    """Защита от чрезмерной фильтрации: LLM не должна 'съедать' весь текст."""
    stripped = sanitized.strip()
    if not stripped:
        print("⚠️ [GUARD] LLM вернула пустой текст — отдаём исходный.")
        return raw_text
    # Ответ из одних тегов [СКРЫТО] (и пунктуации) без содержательного текста
    without_tags = stripped.replace("[СКРЫТО]", "").strip(" .,;:!?-—\n\t")
    if not without_tags:
        print(f"⚠️ [GUARD] LLM скрыла весь текст целиком — отдаём исходный. Было: «{stripped}»")
        return raw_text
    # Ответ подозрительно короче исходника (скрыто больше 60% текста)
    if len(stripped) < 0.4 * len(raw_text.strip()):
        print(
            f"⚠️ [GUARD] Ответ LLM слишком короткий ({len(stripped)} из {len(raw_text.strip())} символов) "
            f"— отдаём исходный."
        )
        return raw_text
    return sanitized

async def sanitize_text_with_gigachat(raw_text: str) -> str:
    t0 = time.perf_counter()
    try:
        sanitized = await gigachat.chat(SYSTEM_PROMPT, f"Текст для обработки: {raw_text}")
        dt = time.perf_counter() - t0
        print(f"🛡 [GIGACHAT за {dt:.2f} с] После фильтра: «{sanitized}»")
        return sanitized
    except Exception as e:
        print(f"⚠️ [GIGACHAT ERROR] Не удалось обратиться к GigaChat: {e}")
        return f"{raw_text} [GigaChat недоступен]"

async def sanitize_text_with_ollama(raw_text: str) -> str:
    t0 = time.perf_counter()
    payload = {
        "model": OLLAMA_MODEL,
        "system": SYSTEM_PROMPT,
        "prompt": f"Текст для обработки: {raw_text}",
        "stream": False,
        "options": {"temperature": 0.0}
    }
    try:
        resp = await ollama_client.post(OLLAMA_URL, json=payload)
        resp.raise_for_status()
        data = resp.json()
        sanitized = data.get("response", raw_text).strip()
        dt = time.perf_counter() - t0
        print(f"🛡 [OLLAMA за {dt:.2f} с] После фильтра: «{sanitized}»")
        return sanitized
    except Exception as e:
        print(f"⚠️ [OLLAMA ERROR] Не удалось обратиться к Ollama ({OLLAMA_URL}): {e}")
        return f"{raw_text} [Ollama недоступна]"

@app.post("/api/v1/analyze-audio")
async def analyze_audio(request: Request):
    audio_bytes = await request.body()
    now_str = datetime.datetime.now().strftime("%H:%M:%S")
    size_kb = len(audio_bytes) / 1024.0

    print("\n" + "-" * 65)
    print(f"📥 [{now_str}] Получен аудиофрагмент: {size_kb:.1f} КБ ({len(audio_bytes)} байт)")

    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Пустой аудиофайл")

    if SAVE_DEBUG_AUDIO:
        try:
            with open(DEBUG_AUDIO_PATH, "wb") as f:
                f.write(audio_bytes)
            print(f"💾 [DEBUG] Аудио сохранено в: {DEBUG_AUDIO_PATH}")
        except Exception as e:
            print(f"⚠️ Не удалось сохранить отладочный файл: {e}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        whisper_info = await asyncio.to_thread(transcribe_file, tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    raw_text = whisper_info["text"]
    if not raw_text:
        return {
            "timestamp": now_str,
            "has_speech": False,
            "raw_text": "",
            "sanitized_text": "",
            "debug": whisper_info
        }

    sanitized_text = await sanitize_text(raw_text)

    return {
        "timestamp": now_str,
        "has_speech": True,
        "raw_text": raw_text,
        "sanitized_text": sanitized_text,
        "debug": whisper_info
    }

if __name__ == "__main__":
    backend_name = "GigaChat" if LLM_BACKEND == "gigachat" else f"Ollama ({OLLAMA_MODEL})"
    print(f"🎙️ Сервер 2 (Аудиоаналитика Whisper + {backend_name}) запущен на http://127.0.0.1:8002")
    uvicorn.run(app, host="127.0.0.1", port=8002)