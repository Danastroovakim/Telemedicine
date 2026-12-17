"""Интеграционный тест API Gateway (server_3_gateway.py).

Проверяет: выдачу страниц, жизненный цикл комнат, аутентификацию,
сигналинг WebRTC (offer/answer/ice), видеотракт (кадры -> Сервер 1 -> событие врачу)
и аудиотракт (аудио -> Сервер 2 -> стенограмма врачу).

Запуск: python test_gateway_api.py
"""
import base64
import json
import os
import sys
import urllib.request

import httpx

BASE = "http://127.0.0.1:8000"
TEST_FACE = "test_face.jpg"  # скачивается автоматически, если отсутствует
TEST_AUDIO = os.environ.get("TEST_AUDIO", "sample-speech-1m.wav")  # при наличии

passed = failed = 0


def check(name, cond, extra=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"  PASS: {name}")
    else:
        failed += 1
        print(f"  FAIL: {name} {extra}")


def auth(token):
    return {"Authorization": f"Bearer {token}"}


def download_test_face():
    url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg"
    try:
        urllib.request.urlretrieve(url, TEST_FACE)
        return True
    except Exception as e:
        print(f"  (не удалось скачать тестовое фото: {e})")
        return False


def test_pages(client):
    print("\n[1] Страницы /doctor и /patient")
    for path, marker in (("/doctor", "Кабинет Врача"), ("/patient", "Приём Врача")):
        r = client.get(path)
        check(f"GET {path} -> 200", r.status_code == 200)
        check(f"GET {path} содержит '{marker}'", marker in r.text)


def test_room_lifecycle(client):
    print("\n[2] Жизненный цикл комнаты и ошибки")
    r = client.post("/rooms/NOPE/join")
    check("join несуществующей комнаты -> 404", r.status_code == 404)

    r = client.post("/rooms")
    check("создание комнаты -> 201", r.status_code == 201)
    room, doc_token = r.json()["room"], r.json()["token"]
    check("код комнаты 6 символов", len(room) == 6, f"room={room!r}")

    r = client.post(f"/rooms/{room}/join")
    check("вход пациента -> 200", r.status_code == 200)
    pat_token = r.json()["token"]

    r = client.post(f"/rooms/{room}/join")
    check("второй пациент -> 400 (комната занята)", r.status_code == 400)

    r = client.get(f"/rooms/{room}/events")
    check("события без токена -> 401", r.status_code == 401)
    r = client.get(f"/rooms/{room}/events", headers=auth("bad-token"))
    check("события с неверным токеном -> 403", r.status_code == 403)
    r = client.get(f"/rooms/XXXXXX/events", headers=auth("bad-token"))
    check("события по несуществующей комнате -> 404", r.status_code == 404)
    return room, doc_token, pat_token


def test_signaling(client, room, doc_token, pat_token):
    print("\n[3] Сигналинг WebRTC (offer/answer/ice)")
    offer = {"type": "offer", "sdp": {"type": "offer", "sdp": "fake-offer-sdp"}}
    client.post(f"/rooms/{room}/events", json=offer, headers=auth(doc_token))

    r = client.get(f"/rooms/{room}/events?after=0", headers=auth(pat_token))
    data = r.json()
    check("пациент получил offer", any(e.get("type") == "offer" for e in data["events"]),
          json.dumps(data, ensure_ascii=False))

    answer = {"type": "answer", "sdp": {"type": "answer", "sdp": "fake-answer-sdp"}}
    client.post(f"/rooms/{room}/events", json=answer, headers=auth(pat_token))
    r = client.get(f"/rooms/{room}/events?after=0", headers=auth(doc_token))
    check("врач получил answer", any(e.get("type") == "answer" for e in r.json()["events"]))

    ice = {"type": "ice", "candidate": {"candidate": "candidate:1 1 udp 1 1.2.3.4 1234 typ host"}}
    client.post(f"/rooms/{room}/events", json=ice, headers=auth(pat_token))
    r = client.get(f"/rooms/{room}/events", headers=auth(doc_token))
    idx = r.json()["next_index"]
    r2 = client.get(f"/rooms/{room}/events?after={idx}", headers=auth(doc_token))
    check("после next_index новых событий нет", r2.json()["events"] == []
          and r2.json()["next_index"] == idx)


def test_video_path(client, room, doc_token, pat_token):
    print("\n[4] Видеотракт: кадр -> Сервер 1 -> событие врачу")
    r = client.post(f"/rooms/{room}/frames", headers=auth(doc_token), content=b"fake")
    check("врач не может отправлять кадры -> 403", r.status_code == 403)
    r = client.post(f"/rooms/{room}/frames", headers=auth(pat_token), content=b"")
    check("пустой кадр -> 400", r.status_code == 400)

    if not download_test_face():
        check("тестовое фото с лицом", False, "нет файла и нет интернета")
        return
    with open(TEST_FACE, "rb") as f:
        frame = f.read()
    r = client.post(f"/rooms/{room}/frames",
                    headers={**auth(pat_token), "Content-Type": "image/jpeg"}, content=frame)
    check("отправка кадра с лицом -> 200", r.status_code == 200, r.text[:200])
    check("лицо обнаружено (faces_count >= 1)",
          r.status_code == 200 and r.json().get("faces_count", 0) >= 1, r.text[:200])

    r = client.get(f"/rooms/{room}/events?after=0", headers=auth(doc_token))
    evs = [e for e in r.json()["events"] if e.get("type") == "face_analysis"]
    check("врач получил face_analysis", len(evs) >= 1)
    if evs:
        check("face_analysis содержит картинку base64",
              evs[-1]["data"]["image"].startswith("data:image/jpeg;base64,"))


def test_audio_path(client, room, doc_token, pat_token):
    print("\n[5] Аудиотракт: аудио -> Сервер 2 (Whisper + GigaChat/Ollama) -> стенограмма врачу")
    if not os.path.exists(TEST_AUDIO):
        print(f"  (пропуск: нет файла {TEST_AUDIO})")
        return
    with open(TEST_AUDIO, "rb") as f:
        audio = f.read()
    r = client.post(f"/rooms/{room}/audio",
                    headers={**auth(pat_token), "Content-Type": "audio/wav"}, content=audio)
    check("отправка аудио -> 200", r.status_code == 200, r.text[:300])
    if r.status_code != 200:
        return
    body = r.json()
    check("Whisper распознал речь (has_speech)",
          body.get("has_speech") is True, json.dumps(body, ensure_ascii=False)[:300])
    print(f"  сырой текст: {body.get('raw_text', '')!r}")
    print(f"  очищенный:   {body.get('sanitized_text', '')!r}")
    if body.get("has_speech"):
        r = client.get(f"/rooms/{room}/events?after=0", headers=auth(doc_token))
        evs = [e for e in r.json()["events"] if e.get("type") == "audio_analysis"]
        check("врач получил audio_analysis", len(evs) >= 1)
        if evs:
            check("в событии есть обезличенный текст",
                  bool(evs[-1]["data"].get("text")))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    with httpx.Client(base_url=BASE, timeout=120.0) as client:
        test_pages(client)
        room, doc_token, pat_token = test_room_lifecycle(client)
        test_signaling(client, room, doc_token, pat_token)
        test_video_path(client, room, doc_token, pat_token)
        if len(sys.argv) > 1 and sys.argv[1] == "--audio":
            test_audio_path(client, room, doc_token, pat_token)

    print(f"\nИтог: {passed} пройдено, {failed} провалено")
    sys.exit(1 if failed else 0)
