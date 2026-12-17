"""Нагрузочный тест видеотракта для одновременных пар врач–пациент.

Запуск: python load_test_sessions.py
Требуются запущенные серверы на портах 8000 и 8001.
"""

import argparse
import asyncio
import csv
import datetime
import json
import os
import platform
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class Session:
    room: str
    doctor_token: str
    patient_token: str


@dataclass
class FrameResult:
    sessions: int
    session_index: int
    tick: int
    latency_ms: float
    status_code: int | None
    error: str


def make_frame() -> bytes:
    y, x = np.mgrid[0:480, 0:640]
    image = np.empty((480, 640, 3), dtype=np.uint8)
    image[:, :, 0] = (x // 3 + y // 5) % 256
    image[:, :, 1] = (x // 7 + y // 2) % 256
    image[:, :, 2] = (x // 2 + y // 9) % 256
    cv2.circle(image, (320, 220), 90, (180, 190, 205), -1)
    cv2.circle(image, (285, 195), 10, (40, 40, 40), -1)
    cv2.circle(image, (355, 195), 10, (40, 40, 40), -1)
    cv2.ellipse(image, (320, 250), (35, 15), 0, 0, 180, (60, 60, 100), 3)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 60])
    if not ok:
        raise RuntimeError("Не удалось создать тестовый JPEG-кадр")
    return encoded.tobytes()


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def create_sessions(client: httpx.AsyncClient, count: int) -> list[Session]:
    sessions = []
    for _ in range(count):
        response = await client.post("/rooms")
        response.raise_for_status()
        data = response.json()
        room, doctor_token = data["room"], data["token"]

        response = await client.post(f"/rooms/{room}/join")
        response.raise_for_status()
        patient_token = response.json()["token"]
        sessions.append(Session(room, doctor_token, patient_token))
    return sessions


async def send_frame(
    client: httpx.AsyncClient,
    session: Session,
    frame: bytes,
    sessions: int,
    session_index: int,
    tick: int,
) -> FrameResult:
    started = time.perf_counter()
    status_code = None
    error = ""
    try:
        response = await client.post(
            f"/rooms/{session.room}/frames",
            content=frame,
            headers={**auth(session.patient_token), "Content-Type": "image/jpeg"},
        )
        status_code = response.status_code
        if status_code != 200:
            error = response.text[:300]
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    return FrameResult(
        sessions=sessions,
        session_index=session_index,
        tick=tick,
        latency_ms=(time.perf_counter() - started) * 1000,
        status_code=status_code,
        error=error,
    )


async def patient_worker(
    client: httpx.AsyncClient,
    session: Session,
    frame: bytes,
    sessions: int,
    session_index: int,
    duration: int,
    start_at: float,
) -> list[FrameResult]:
    loop = asyncio.get_running_loop()
    requests = []
    for tick in range(duration):
        await asyncio.sleep(max(0, start_at + tick - loop.time()))
        requests.append(
            asyncio.create_task(
                send_frame(client, session, frame, sessions, session_index, tick)
            )
        )
    return await asyncio.gather(*requests)


async def doctor_worker(
    client: httpx.AsyncClient,
    session: Session,
    duration: int,
    start_at: float,
) -> int:
    loop = asyncio.get_running_loop()
    event_index = 0
    errors = 0
    for tick in range(duration):
        await asyncio.sleep(max(0, start_at + tick - loop.time()))
        try:
            response = await client.get(
                f"/rooms/{session.room}/events",
                params={"after": event_index},
                headers=auth(session.doctor_token),
            )
            if response.status_code != 200:
                errors += 1
            else:
                event_index = response.json()["next_index"]
        except Exception:
            errors += 1
    return errors


def summarize(
    sessions: int,
    results: list[FrameResult],
    elapsed: float,
    poll_errors: int,
) -> dict:
    successful = [r.latency_ms for r in results if not r.error]
    errors = len(results) - len(successful)
    summary = {
        "sessions": sessions,
        "requests": len(results),
        "successes": len(successful),
        "errors": errors,
        "error_rate_percent": errors / len(results) * 100 if results else 0.0,
        "doctor_poll_errors": poll_errors,
        "elapsed_s": elapsed,
        "throughput_rps": len(successful) / elapsed if elapsed else 0.0,
    }
    if successful:
        summary.update(
            {
                "mean_ms": statistics.fmean(successful),
                "median_ms": statistics.median(successful),
                "p95_ms": float(np.percentile(successful, 95)),
                "p99_ms": float(np.percentile(successful, 99)),
                "min_ms": min(successful),
                "max_ms": max(successful),
            }
        )
    else:
        summary.update(
            {key: None for key in ("mean_ms", "median_ms", "p95_ms", "p99_ms", "min_ms", "max_ms")}
        )
    return summary


async def run_level(
    client: httpx.AsyncClient,
    sessions_count: int,
    duration: int,
    frame: bytes,
) -> tuple[list[FrameResult], dict]:
    sessions = await create_sessions(client, sessions_count)
    start_at = asyncio.get_running_loop().time() + 1.0
    started = time.perf_counter()
    patient_batches, doctor_errors = await asyncio.gather(
        asyncio.gather(
            *(
                patient_worker(client, session, frame, sessions_count, index, duration, start_at)
                for index, session in enumerate(sessions)
            )
        ),
        asyncio.gather(
            *(doctor_worker(client, session, duration, start_at) for session in sessions)
        ),
    )
    elapsed = time.perf_counter() - started
    results = [result for batch in patient_batches for result in batch]
    return results, summarize(sessions_count, results, elapsed, sum(doctor_errors))


async def warmup(client: httpx.AsyncClient, frame: bytes, requests: int) -> None:
    if requests == 0:
        return
    session = (await create_sessions(client, 1))[0]
    for tick in range(requests):
        result = await send_frame(client, session, frame, 0, 0, tick)
        if result.error:
            raise RuntimeError(f"Прогрев завершился ошибкой: {result.error}")


def save_results(
    output_dir: Path,
    raw_results: list[FrameResult],
    summaries: list[dict],
    args: argparse.Namespace,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "latency_raw.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(FrameResult.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(asdict(result) for result in raw_results)

    fields = [
        "sessions", "requests", "successes", "errors", "error_rate_percent",
        "doctor_poll_errors", "elapsed_s", "throughput_rps", "mean_ms",
        "median_ms", "p95_ms", "p99_ms", "min_ms", "max_ms",
    ]
    with (output_dir / "latency_summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            writer.writerow(
                {
                    key: round(value, 3) if isinstance(value, float) else value
                    for key, value in summary.items()
                }
            )

    metadata = {
        "created_at": datetime.datetime.now().astimezone().isoformat(),
        "configuration": {
            "base_url": args.base_url,
            "sessions": args.sessions,
            "duration_s": args.duration,
            "warmup_requests": args.warmup,
            "frame_size": "640x480 JPEG, quality 60",
            "frame_rate_per_session": 1,
            "doctor_poll_rate_per_session": 1,
            "audio_included": False,
        },
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "logical_cpu_count": os.cpu_count(),
            "opencv": cv2.__version__,
        },
        "results": summaries,
    }
    with (output_dir / "latency_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    x = [summary["sessions"] for summary in summaries]
    fig, (ax, error_ax) = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    for key, label, color in (
        ("mean_ms", "Средняя", "#0284c7"),
        ("median_ms", "Медиана", "#059669"),
        ("p95_ms", "95-й перцентиль", "#dc2626"),
    ):
        y = [summary[key] if summary[key] is not None else np.nan for summary in summaries]
        ax.plot(x, y, marker="o", linewidth=2, label=label, color=color)

    ax.set_title("Зависимость задержки видеотракта от числа сеансов")
    ax.set_ylabel("Задержка успешного запроса, мс")
    ax.grid(True, alpha=0.25)
    ax.legend()
    ax.set_ylim(bottom=0)

    error_rates = [summary["error_rate_percent"] for summary in summaries]
    error_ax.bar(x, error_rates, width=0.8, color="#dc2626", alpha=0.75)
    error_ax.set_xlabel("Одновременные пары врач–пациент")
    error_ax.set_ylabel("Ошибки, %")
    error_ax.set_xticks(x)
    error_ax.set_ylim(0, 100)
    error_ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "latency_vs_sessions.png", dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--sessions",
        type=lambda value: [int(item) for item in value.split(",")],
        default=[1, 2, 4, 8, 16, 32],
        help="Уровни нагрузки через запятую (по умолчанию: 1,2,4,8,16,32)",
    )
    parser.add_argument("--duration", type=int, default=10, help="Секунд на уровень")
    parser.add_argument("--warmup", type=int, default=3, help="Прогревочных запросов")
    parser.add_argument("--timeout", type=float, default=15.0, help="Таймаут запроса, секунд")
    parser.add_argument("--output-dir", type=Path, default=Path("load_test_results"))
    args = parser.parse_args()
    if not args.sessions or any(count < 1 for count in args.sessions):
        parser.error("--sessions должен содержать положительные целые числа")
    if args.duration < 1 or args.warmup < 0 or args.timeout <= 0:
        parser.error("Некорректные значения duration, warmup или timeout")
    return args


async def main() -> None:
    args = parse_args()
    frame = make_frame()
    raw_results = []
    summaries = []
    limits = httpx.Limits(
        max_connections=max(args.sessions) * 4,
        max_keepalive_connections=max(args.sessions) * 2,
    )
    async with httpx.AsyncClient(
        base_url=args.base_url,
        timeout=args.timeout,
        limits=limits,
    ) as client:
        print(f"Прогрев: {args.warmup} запросов")
        await warmup(client, frame, args.warmup)
        for sessions_count in args.sessions:
            print(f"\nСеансов: {sessions_count}; длительность: {args.duration} с")
            results, summary = await run_level(client, sessions_count, args.duration, frame)
            raw_results.extend(results)
            summaries.append(summary)
            if summary["errors"]:
                examples = [r.error for r in results if r.error]
                print(f"  Пример ошибки: {examples[0]}")
            mean = f"{summary['mean_ms']:.1f}" if summary["mean_ms"] is not None else "—"
            p95 = f"{summary['p95_ms']:.1f}" if summary["p95_ms"] is not None else "—"
            print(
                f"  Средняя: {mean} мс | p95: {p95} мс | "
                f"ошибок: {summary['errors']}/{summary['requests']}"
            )
            await asyncio.sleep(1.0)

    save_results(args.output_dir, raw_results, summaries, args)
    print("\nСеансов | Средняя, мс | Медиана, мс | p95, мс | Ошибки")
    for summary in summaries:
        def fmt(key: str) -> str:
            return f"{summary[key]:.1f}" if summary[key] is not None else "—"

        print(
            f"{summary['sessions']:>7} | {fmt('mean_ms'):>11} | "
            f"{fmt('median_ms'):>11} | {fmt('p95_ms'):>7} | "
            f"{summary['errors']}/{summary['requests']}"
        )
    print(f"\nРезультаты сохранены в: {args.output_dir.resolve()}")


if __name__ == "__main__":
    asyncio.run(main())
