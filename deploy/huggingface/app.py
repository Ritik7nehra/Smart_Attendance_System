"""Hugging Face Space: the Smart Attendance dashboard on made-up data.

The app's code is fetched from GitHub at one pinned commit, so the Space holds only what
is needed to host it. To publish newer code, change COMMIT.
"""
# ruff: noqa: E402, I001
import io
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

import spaces  # must be imported before torch

COMMIT = "f6040b0da1da0b0d0ee6bc694857c7766f8f7881"
REPOSITORY = "https://github.com/Ritik7nehra/Smart_Attendance_System"


def source_dir() -> Path:
    checkout = Path(__file__).resolve().parent.parent.parent  # safe at any depth: /app/app.py
    if (checkout / "smart_attendance").is_dir():
        return checkout  # run from a clone of the repository
    target = Path("/tmp/smart-attendance-source")
    root = target / f"Smart_Attendance_System-{COMMIT}"
    if not root.is_dir():
        with urllib.request.urlopen(f"{REPOSITORY}/archive/{COMMIT}.tar.gz", timeout=60) as reply:
            with tarfile.open(fileobj=io.BytesIO(reply.read()), mode="r:gz") as archive:
                archive.extractall(target, filter="data")
    return root


sys.path.insert(0, str(source_dir()))
os.environ.setdefault("SA_DATA_DIR", "/tmp/smart-attendance-demo")

import gradio as gr

import demo
from smart_attendance.config import Settings
from smart_attendance.insights import service
from smart_attendance.serving import api

settings = Settings()
demo.in_new_process(settings, "warm_up")  # this process must not train, see demo.py
service.run_forecast = api.run_forecast = demo.stored_forecast
server = gr.Server()


@server.api(name="train_search")
@spaces.GPU(duration=90)
def train_search() -> str:
    """Retrain photo search on many more drawn faces than the startup model saw."""
    demo.train_search(settings, people=500, per_person=16, epochs=14, device="cuda")
    return "Done. Search again to use the new model."


server.add_middleware(demo.PublicDashboard, settings=settings, gpu_training=True)

if __name__ == "__main__":
    server.launch(ssr_mode=False)
