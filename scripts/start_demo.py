"""
Cross-platform lightweight DEMO launcher for the unified MEDISPHERE application.

Starts the FastAPI backend in DEMO mode (synthetic corpus, CPU-only retrieval,
deterministic seeded patient database) alongside the Next.js frontend dev server.
Requires zero external corpora, FAISS indexes, MedCPT weights, or LLM servers.

Usage:
    python scripts/start_demo.py
    python scripts/start_demo.py --backend-port 8000 --frontend-port 3000
    python scripts/start_demo.py --check
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_frontend_cmd(port: int) -> list[str]:
    if shutil.which("pnpm"):
        return ["pnpm", "exec", "next", "dev", "-H", "127.0.0.1", "-p", str(port)]
    npm_bin = shutil.which("npm.cmd") or shutil.which("npm")
    if npm_bin:
        return [npm_bin, "exec", "--", "next", "dev", "-H", "127.0.0.1", "-p", str(port)]
    npx_bin = shutil.which("npx.cmd") or shutil.which("npx")
    if npx_bin:
        return [npx_bin, "next", "dev", "-H", "127.0.0.1", "-p", str(port)]
    raise RuntimeError("Neither pnpm, npm, nor npx was found in PATH. Install Node.js >= 20 first.")


def _terminate_process(proc: subprocess.Popen[bytes] | subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            proc.terminate()
            proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def run_preflight_check() -> int:
    """Verify DEMO corpus, Node package tooling, and Python imports without binding ports."""
    demo_corpus = REPO_ROOT / "demo" / "synthetic_biomedical_corpus.json"
    if not demo_corpus.is_file():
        print(f"[ERROR] Missing synthetic demo corpus: {demo_corpus}", file=sys.stderr)
        return 1
    if not (REPO_ROOT / "node_modules").is_dir():
        print("[ERROR] node_modules/ not found. Run `pnpm install` or `npm install` first.", file=sys.stderr)
        return 1
    try:
        _resolve_frontend_cmd(3000)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    import tempfile

    fd, tmp_db = tempfile.mkstemp(prefix="ms_preflight_", suffix=".db")
    os.close(fd)
    env = os.environ.copy()
    env.setdefault("MEDISPHERE_MODE", "demo")
    env.setdefault("MEDISPHERE_ENABLE_LLM", "false")
    env.setdefault("MEDISPHERE_SEED_DEMO_PATIENTS", "true")
    env["MEDISPHERE_PATIENTS_DB"] = tmp_db
    try:
        probe = subprocess.run(
            [sys.executable, "-c", "import backend.app, uvicorn, fastapi, medisphere_evidence; print('PREFLIGHT_OK')"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
    finally:
        if os.path.exists(tmp_db):
            try:
                os.remove(tmp_db)
            except Exception:
                pass
    if probe.returncode != 0:
        print(probe.stderr or probe.stdout, file=sys.stderr)
        return probe.returncode
    print("PREFLIGHT_OK (DEMO corpus, backend, toolkit, and frontend tooling verified)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start unified MEDISPHERE backend + frontend in DEMO mode.")
    parser.add_argument("--backend-port", type=int, default=8000, help="FastAPI port (default: 8000)")
    parser.add_argument("--frontend-port", type=int, default=3000, help="Next.js port (default: 3000)")
    parser.add_argument("--check", action="store_true", help="Run DEMO preflight check and exit")
    args = parser.parse_args(argv)

    if args.check:
        return run_preflight_check()

    fe_cmd = _resolve_frontend_cmd(args.frontend_port)
    env = os.environ.copy()
    env["MEDISPHERE_MODE"] = "demo"
    env.setdefault("MEDISPHERE_SEED_DEMO_PATIENTS", "true")
    env.setdefault("MEDISPHERE_ENABLE_LLM", "false")
    env["NEXT_PUBLIC_API_URL"] = f"http://127.0.0.1:{args.backend_port}"

    print("=" * 72)
    print("MEDISPHERE Unified Research Prototype — Lightweight DEMO Mode")
    print("DISCLAIMER: Uses synthetic demo evidence and synthetic patient records.")
    print("Not clinically validated. Must not be used for real clinical decisions.")
    print("=" * 72)
    print(f"Backend API : http://127.0.0.1:{args.backend_port} (docs: /docs)")
    print(f"Frontend UI : http://127.0.0.1:{args.frontend_port}")
    print("Press Ctrl+C to stop both servers.\n")

    be_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.app:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.backend_port),
    ]

    be_proc = subprocess.Popen(be_cmd, cwd=str(REPO_ROOT), env=env)
    fe_proc = subprocess.Popen(fe_cmd, cwd=str(REPO_ROOT), env=env)

    stop_requested = False

    def _handle_sig(signum, frame):  # noqa: ARG001
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    try:
        while not stop_requested:
            be_rc = be_proc.poll()
            fe_rc = fe_proc.poll()
            if be_rc is not None:
                print(f"\n[DEMO Launcher] Backend exited with code {be_rc}; stopping frontend.")
                return be_rc or 1
            if fe_rc is not None:
                print(f"\n[DEMO Launcher] Frontend exited with code {fe_rc}; stopping backend.")
                return fe_rc or 1
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        print("\nStopping MEDISPHERE DEMO servers...")
        _terminate_process(fe_proc)
        _terminate_process(be_proc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
