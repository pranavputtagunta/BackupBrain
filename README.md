# BackupBrain

## Tests

Run the built-in smoke tests with:

```powershell
python -m unittest discover -s tests
```

## Demo Quickstart

Use the repo-local scripts for a repeatable demo flow on Windows:

```powershell
.\.venv\Scripts\python.exe scripts\demo_preflight.py
.\scripts\run_demo_worker.ps1
.\scripts\run_demo_emulator.ps1
```

If the app cannot reach the worker or emulator, verify the values in `ar_glasses_app/src/config.ts` match your laptop IP / target endpoint.

## Release Checklist

Use this before calling a build or demo "good":

1. `python -m unittest discover -s tests` passes.
2. `GET /health` returns `status=ok`, the expected `contract_version`, and metrics.
3. `POST /memory-event` writes to a temporary or known-safe memory path and updates counters.
4. The mobile app shows no contract mismatch in the status line.
5. Recognition on a real face is stable for at least a few ticks without prompt flicker.
6. The emulator accepts WebSocket payloads and renders the same display content as firmware.

## End-to-End Sanity Path

When you want to verify the full stack quickly:

1. Start the Vision Worker (`uvicorn main:app --host 0.0.0.0 --port 8000`).
2. Open the mobile app and confirm health shows known people and Whisper readiness.
3. Point the app at a known face and confirm the prompt appears only after a stable detection.
4. Speak a short sentence and confirm a memory event is submitted.
5. Run the glasses emulator and confirm the AR payload mirrors the app display payload.