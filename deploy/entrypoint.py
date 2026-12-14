import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.storage.cloud_sync import restore_from_postgres_or_seed

db = Path(os.environ.get("SNIPER_DB_PATH", "/tmp/bnb_sniper.db"))
try:
    db.parent.mkdir(parents=True, exist_ok=True)
except OSError:
    db = Path("/tmp/bnb_sniper.db")
    db.parent.mkdir(parents=True, exist_ok=True)
    os.environ["SNIPER_DB_PATH"] = str(db)
    print(f"[entrypoint] Fallback SNIPER_DB_PATH -> {db}", flush=True)

seed_gz = ROOT_DIR / "deploy" / "seed" / "bnb_sniper.db.gz"
res = restore_from_postgres_or_seed(db, seed_gz_path=seed_gz if seed_gz.exists() else None)
print(
    f"[entrypoint] DB ready ({res['source']}, restored={res['restored']}, "
    f"rounds={res['rounds']}, settled={res['settled']}, trades={res['trades']})",
    flush=True,
)

port = os.environ.get("PORT", "8080")
os.execvp(sys.executable, [sys.executable, "main.py", "--host", "0.0.0.0", "--port", port])
