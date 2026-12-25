"""Local face-recognition attendance tracker.

Usage:
  python app.py download-models
  python app.py enroll --name "Jane Doe"
  python app.py run --liveness
  python app.py export --output attendance.csv
  python app.py --help

Only enroll people who have explicitly agreed to biometric processing.
"""
from smart_attendance.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
