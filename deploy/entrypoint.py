import os
import sys
from pathlib import Path

db = Path(os.environ.get("SNIPER_DB_PATH", "/tmp/bnb_sniper.db"))
try:
    db.parent.mkdir(parents=True, exist_ok=True)
except OSError:
    fallback = Path("/tmp/bnb_sniper.db")
    fallback.parent.mkdir(parents=True, exist_ok=True)
    os.environ["SNIPER_DB_PATH"] = str(fallback)
    print(f"[entrypoint] Fallback SNIPER_DB_PATH -> {fallback}", flush=True)

port = os.environ.get("PORT", "8080")
os.execvp(sys.executable, [sys.executable, "main.py", "--host", "0.0.0.0", "--port", port])
