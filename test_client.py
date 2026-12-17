import os
import shutil
import sys
import time
import numpy as np
import whisper

# Автоматический проброс ffmpeg в PATH (если установлен imageio-ffmpeg)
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

WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "base")


def load_asr_model(model_name: str = WHISPER_MODEL_NAME):
    print(f"⏳ Загрузка модели Whisper ({model_name})...")
    t0 = time.perf_counter()
    model = whisper.load_model(model_name)
    print(f"✅ Модель загружена за {time.perf_counter() - t0:.2f} с.\n")
    return model


def transcribe_audio(model, filepath: str) -> dict:
    if not os.path.exists(filepath):
        print(f"❌ Ошибка: файл не найден -> {filepath}")
        return {"text": "", "status": "file_not_found"}

    t0 = time.perf_counter()
    try:
        # Загрузка и декодирование аудио в 16 кГц моно через ffmpeg
        audio = whisper.load_audio(filepath)
        duration_sec = audio.size / 16000.0
        max_amp = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
        rms_amp = float(np.sqrt(np.mean(audio**2))) if audio.size > 0 else 0.0

        print(f"📊 [СИГНАЛ] Файл: {os.path.basename(filepath)}")
        print(f"   Длительность: {duration_sec:.2f} с | Пиковая амплитуда: {max_amp:.4f} | RMS: {rms_amp:.4f}")

        # Проверка порога тишины и длительности
        if audio.size < 8000:
            print("   ⚠️ Фрагмент короче 0.5 с — пропуск.")
            return {"text": "", "duration": duration_sec, "status": "too_short"}

        if max_amp < 0.005:
            print("   ⚠️ Слишком тихий сигнал (max_amp < 0.005) — пропуск.")
            return {"text": "", "duration": duration_sec, "status": "silence"}

        # Транскрибация с теми же параметрами, что и на сервере
        result = model.transcribe(
            audio,
            language="ru",
            fp16=False,
            condition_on_previous_text=False,
            temperature=0.0
        )

        text = result.get("text", "").strip()
        elapsed = time.perf_counter() - t0

        print(f"⏱️ Время обработки: {elapsed:.2f} с")
        print(f"🗣️ Распознанный текст:\n{'-' * 40}\n{text if text else '[Речь не обнаружена]'}\n{'-' * 40}\n")

        return {
            "text": text,
            "duration": round(duration_sec, 2),
            "max_amp": round(max_amp, 4),
            "time_sec": round(elapsed, 2),
            "status": "ok" if text else "no_speech_detected"
        }

    except Exception as e:
        print(f"❌ [ОШИБКА]: {e}")
        return {"text": "", "status": f"error: {e}"}


if __name__ == "__main__":
    # Если путь передан аргументом командной строки — используем его,
    # иначе проверяем сохраненный сервером debug-файл
    if len(sys.argv) > 1:
        audio_file = sys.argv[1]
    else:
        audio_file = os.path.join(os.path.dirname(__file__), "debug_last_chunk.webm")

    print("=== ТЕСТ ТРАНСКРИБАЦИИ WHISPER ===")
    model = load_asr_model()
    transcribe_audio(model, audio_file)