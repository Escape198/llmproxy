from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass

import httpx
import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(no_args_is_help=True, add_completion=False)
_console = Console()

_PROMPTS_COMMON = [
    "Hello, how are you?",
    "What is the capital of France?",
    "Give me three productivity tips.",
    "Summarize the plot of Hamlet.",
    "Explain quantum entanglement briefly.",
]

_PROMPTS_PARAPHRASE = [
    "Hi, how have you been?",
    "What's the capital city of France?",
    "Share three tips for being more productive.",
    "Give me a brief summary of Hamlet.",
    "Quickly explain what quantum entanglement is.",
]

_PROMPTS_CODE = [
    "Write a Python function that returns the n-th Fibonacci number.",
    "Refactor this loop into a list comprehension: ```py\nout = []\nfor x in xs:\n  if x > 0: out.append(x*2)```",
    "Show me an example of a Go interface and how to implement it.",
]

_PROMPTS_REASONING = [
    "Prove that the square root of 2 is irrational.",
    "Why does the Monty Hall problem favor switching?",
    "Step by step, derive the quadratic formula.",
]

_PROMPTS_SUMMARY = [
    "Summarize: The mitochondrion is a double-membrane-bound organelle...",
    "TL;DR: a long, rambling story about a knight, a dragon, and an honest cobbler.",
]


@dataclass
class Stats:
    sent: int = 0
    ok: int = 0
    err: int = 0
    cache_hits: int = 0
    fallbacks: int = 0
    total_latency_ms: float = 0.0


async def _one_request(
    client: httpx.AsyncClient,
    url: str,
    api_key: str,
    prompt: str,
    *,
    model: str,
    task: str | None,
    stream: bool,
) -> tuple[bool, float, str, str]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": stream,
        "max_tokens": 80,
    }
    headers = {"Authorization": f"Bearer {api_key}"}
    if task:
        headers["X-LLMGW-Task"] = task
    t0 = time.perf_counter()
    try:
        if stream:
            async with client.stream(
                "POST", f"{url}/v1/chat/completions", json=body, headers=headers, timeout=30.0
            ) as r:
                async for _ in r.aiter_lines():
                    pass
                latency = (time.perf_counter() - t0) * 1000
                return (
                    r.status_code < 400,
                    latency,
                    r.headers.get("X-LLMGW-Cache", "none"),
                    r.headers.get("X-LLMGW-Attempts", ""),
                )
        r = await client.post(
            f"{url}/v1/chat/completions", json=body, headers=headers, timeout=30.0
        )
        latency = (time.perf_counter() - t0) * 1000
        return (
            r.status_code < 400,
            latency,
            r.headers.get("X-LLMGW-Cache", "none"),
            r.headers.get("X-LLMGW-Attempts", ""),
        )
    except Exception:
        latency = (time.perf_counter() - t0) * 1000
        return False, latency, "none", ""


async def _worker(
    client: httpx.AsyncClient,
    url: str,
    api_key: str,
    rps_per_worker: float,
    duration_s: float,
    stats: Stats,
) -> None:
    interval = 1.0 / max(rps_per_worker, 0.001)
    deadline = time.monotonic() + duration_s
    rng = random.Random()
    while time.monotonic() < deadline:
        family = rng.choices(
            ["common", "para", "code", "reason", "summary"],
            weights=[5, 5, 2, 2, 2],
            k=1,
        )[0]
        if family == "common":
            prompt = rng.choice(_PROMPTS_COMMON)
            task = None
        elif family == "para":
            prompt = rng.choice(_PROMPTS_PARAPHRASE)
            task = None
        elif family == "code":
            prompt = rng.choice(_PROMPTS_CODE)
            task = "code"
        elif family == "reason":
            prompt = rng.choice(_PROMPTS_REASONING)
            task = "reasoning"
        else:
            prompt = rng.choice(_PROMPTS_SUMMARY)
            task = "summary"

        model = rng.choice(["auto", "gpt-4o-mini", "claude-3-5-sonnet"])
        stream = rng.random() < 0.15

        ok, latency, cache, attempts = await _one_request(
            client, url, api_key, prompt, model=model, task=task, stream=stream
        )
        stats.sent += 1
        stats.total_latency_ms += latency
        if ok:
            stats.ok += 1
            if cache != "none":
                stats.cache_hits += 1
            if "," in attempts and ":ok" in attempts:
                stats.fallbacks += 1
        else:
            stats.err += 1
        await asyncio.sleep(interval)


@app.command()
def run(
    url: str = typer.Option("http://localhost:8080", help="Gateway base URL"),
    api_key: str = typer.Option("demo-key-1", help="API key for the gateway"),
    rps: float = typer.Option(20.0, help="Target requests per second"),
    duration: float = typer.Option(60.0, help="Duration in seconds"),
    concurrency: int = typer.Option(16, help="Worker count"),
) -> None:
    asyncio.run(_drive(url, api_key, rps, duration, concurrency))


async def _drive(url: str, api_key: str, rps: float, duration: float, concurrency: int) -> None:
    stats = Stats()
    rps_per_worker = rps / max(concurrency, 1)
    async with httpx.AsyncClient(timeout=30.0, limits=httpx.Limits(max_connections=128)) as client:
        workers = [
            asyncio.create_task(_worker(client, url, api_key, rps_per_worker, duration, stats))
            for _ in range(concurrency)
        ]
        await asyncio.gather(*workers)

    table = Table(title="Load summary")
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("requests", str(stats.sent))
    table.add_row("ok", str(stats.ok))
    table.add_row("err", str(stats.err))
    table.add_row("error_rate", f"{(stats.err / max(stats.sent, 1)):.2%}")
    table.add_row("cache_hits", str(stats.cache_hits))
    table.add_row("cache_hit_rate", f"{(stats.cache_hits / max(stats.sent, 1)):.2%}")
    table.add_row("fallback_hits", str(stats.fallbacks))
    table.add_row("avg_latency_ms", f"{(stats.total_latency_ms / max(stats.sent, 1)):.1f}")
    _console.print(table)


@app.command()
def chaos(
    url: str = typer.Option("http://localhost:8080"),
    api_key: str = typer.Option("demo-key-1"),
    provider: str = typer.Option("mock-balanced", help="Provider whose breaker to flap"),
    interval: float = typer.Option(10.0, help="Toggle every N seconds"),
    cycles: int = typer.Option(6),
) -> None:
    asyncio.run(_chaos(url, api_key, provider, interval, cycles))


async def _chaos(url: str, api_key: str, provider: str, interval: float, cycles: int) -> None:
    headers = {"Authorization": f"Bearer {api_key}"}
    async with httpx.AsyncClient() as client:
        for i in range(cycles):
            action = "open" if i % 2 == 0 else "reset"
            r = await client.post(f"{url}/admin/breakers/{provider}/{action}", headers=headers)
            _console.print(f"[bold]{provider}[/]: {action} -> {r.status_code} {r.text}")
            await asyncio.sleep(interval)


if __name__ == "__main__":
    app()
