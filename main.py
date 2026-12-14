from __future__ import annotations

import argparse
import os
import uvicorn

from app.engine.live_runner import build_lan_urls


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BNB 5m Sniper Pro Realtime Web Server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8001, help="Bind port (default: 8001)")
    parser.add_argument(
        "--no-live-feeds",
        action="store_true",
        help="Disable external live Binance/Polymarket feeds (offline test mode)",
    )
    args = parser.parse_args()

    if args.no_live_feeds:
        os.environ["SNIPER_ENABLE_LIVE_FEEDS"] = "0"
    os.environ["SNIPER_PORT"] = str(args.port)

    urls, primary = build_lan_urls(args.port)
    print("=" * 64)
    print("  BNB 5m Sniper Pro — Realtime Quant Web Dashboard")
    print("=" * 64)
    print(f"  PC Local URL   : http://localhost:{args.port}")
    print(f"  Phone Wi-Fi URL: {primary}")
    for u in urls:
        if u not in (primary, f"http://localhost:{args.port}"):
            print(f"  Alt LAN URL    : {u}")
    print("=" * 64)

    uvicorn.run("app.main:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
