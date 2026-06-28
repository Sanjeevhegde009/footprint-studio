"""Launch the footprint charting web app.

    python scripts/run_footprint.py            # http://127.0.0.1:8000
    python scripts/run_footprint.py --port 8050 --host 0.0.0.0
Open the printed URL in your (Windows) browser.
"""
import typer
import uvicorn


def main(host: str = "127.0.0.1", port: int = 8000, reload: bool = False):
    print(f"\n  Footprint chart -> http://{host}:{port}\n")
    uvicorn.run("nifty_gamma.footprint.server:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    typer.run(main)
