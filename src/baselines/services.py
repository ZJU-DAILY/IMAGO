"""The local services the baselines depend on, started on demand and left running:

  gateway   baselines.model_server (MIRA-MEM's models behind an OpenAI-compatible endpoint), on the CPU
  memos     PostgreSQL with pgvector (.venvs/memos-pg) and the MemOS server (baselines.memos_server), VisualMem's
            text memory; configured by runs/console-memories/memos/memos.env
All listen on localhost only.
"""
import os
import subprocess
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / "runs/console-memories"
GATEWAY_PORT, MEMOS_PORT, POSTGRES_PORT = 8721, 8731, 55432
GATEWAY = f"http://127.0.0.1:{GATEWAY_PORT}/v1"
MEMOS = f"http://127.0.0.1:{MEMOS_PORT}"


def up(url):
    try:
        return httpx.get(url, timeout=3).status_code < 500
    except httpx.HTTPError:
        return False


def wait(url, seconds, what):
    end = time.time() + seconds
    while time.time() < end:
        if up(url):
            return
        time.sleep(1)
    raise RuntimeError(f"{what} did not start; see its log under runs/console-memories")


def detach(command, log, env=None, cwd=ROOT):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as handle:
        subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=handle, stderr=handle, start_new_session=True, cwd=cwd,
                         env={**os.environ, **(env or {})})


def ensure_gateway():
    if up(f"{GATEWAY}/models"):
        return
    detach([ROOT / ".venv/bin/python", "-m", "baselines.model_server", "--port", str(GATEWAY_PORT)], HOME / "gateway/gateway.log",
           {"PYTHONPATH": str(ROOT / "src"), "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"})
    wait(f"{GATEWAY}/models", 180, "The model gateway")


def memos_env():
    values = {}
    for line in (HOME / "memos/memos.env").read_text().splitlines():
        key, _, value = line.partition("=")
        if key.strip() and not key.startswith("#"):
            values[key.strip()] = value.strip()
    return values


def ensure_postgres():
    base, pg = HOME / "memos", ROOT / ".venvs/memos-pg/bin"
    if subprocess.run([pg / "pg_ctl", "-D", base / "pgdata", "status"], capture_output=True).returncode != 0:
        subprocess.run([pg / "pg_ctl", "-D", base / "pgdata", "-l", base / "postgres.log", "-w", "start",
                        "-o", f"-p {POSTGRES_PORT} -k {base} -c listen_addresses=127.0.0.1"], check=True, capture_output=True)


def ensure_memos():
    ensure_gateway()
    if up(f"{MEMOS}/docs"):
        return
    base = HOME / "memos"
    ensure_postgres()
    detach([ROOT / ".venvs/visualmem/bin/python", "-m", "baselines.memos_server", "--port", str(MEMOS_PORT)], base / "memos.log",
           {**memos_env(), "PYTHONPATH": str(ROOT / "src"), "HOME": str(base / "home"), "PYTHONUNBUFFERED": "1"}, cwd=base)
    wait(f"{MEMOS}/docs", 300, "The MemOS server")
