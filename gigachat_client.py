"""Асинхронный клиент GigaChat API (Сбер) с кэшированием OAuth-токена.

Использование:
    from gigachat_client import gigachat
    text = await gigachat.chat(system_prompt, user_text)

Токен живёт ~30 минут; клиент переиспользует его и обновляет автоматически.
Настройки через переменные окружения: GIGACHAT_AUTH_KEY, GIGACHAT_SCOPE,
GIGACHAT_MODEL.
"""
import asyncio
import os
import time
import uuid

import httpx
import urllib3

# У API Сбера сертификат от УЦ Минцифры; без установленного в систему
# корневого сертификата проверку TLS приходится отключать.
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

GIGACHAT_AUTH_KEY = os.getenv("GIGACHAT_AUTH_KEY", "")
GIGACHAT_SCOPE = os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
GIGACHAT_MODEL = os.getenv("GIGACHAT_MODEL", "GigaChat")

OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
CHAT_URL = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"

# Запас, чтобы не дёргать API токеном вплотную к истечению срока
TOKEN_EXPIRY_MARGIN_SEC = 60.0


class GigaChatClient:
    def __init__(self) -> None:
        self._client = httpx.AsyncClient(verify=False, timeout=30.0)
        self._token: str | None = None
        self._expires_at: float = 0.0
        self._lock = asyncio.Lock()

    async def _request_token(self) -> str:
        if not GIGACHAT_AUTH_KEY:
            raise RuntimeError("Не задана переменная окружения GIGACHAT_AUTH_KEY")
        # RqUID обязан быть UUID с дефисами — иначе API отвечает 400
        resp = await self._client.post(
            OAUTH_URL,
            headers={
                "Authorization": f"Basic {GIGACHAT_AUTH_KEY}",
                "RqUID": str(uuid.uuid4()),
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
            },
            data={"scope": GIGACHAT_SCOPE},
        )
        resp.raise_for_status()
        data = resp.json()
        self._token = data["access_token"]
        # expires_at приходит в миллисекундах epoch
        self._expires_at = data["expires_at"] / 1000.0 - TOKEN_EXPIRY_MARGIN_SEC
        return self._token

    async def _get_token(self, force_refresh: bool = False) -> str:
        async with self._lock:
            if force_refresh or not self._token or time.time() >= self._expires_at:
                return await self._request_token()
            return self._token

    async def chat(self, system_prompt: str, user_text: str) -> str:
        for attempt in range(2):  # вторая попытка — после принудительного обновления токена
            token = await self._get_token(force_refresh=attempt > 0)
            resp = await self._client.post(
                CHAT_URL,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json",
                },
                json={
                    "model": GIGACHAT_MODEL,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_text},
                    ],
                    "temperature": 0.0,
                    "stream": False,
                },
            )
            if resp.status_code == 401 and attempt == 0:
                continue  # токен мог быть отозван раньше срока
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
        raise RuntimeError("GigaChat: не удалось выполнить запрос")


# Единственный экземпляр на процесс: общий пул соединений и общий кэш токена
gigachat = GigaChatClient()
