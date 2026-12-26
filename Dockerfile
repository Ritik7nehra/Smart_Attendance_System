FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 SA_DATA_DIR=/data
WORKDIR /app

COPY requirements-server.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements-server.txt -c constraints.txt

COPY app.py ./
COPY smart_attendance ./smart_attendance

RUN useradd --system --uid 10001 app && mkdir /data && chown app /data
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD \
  python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

# Listening on 0.0.0.0 requires SA_API_KEY; the app refuses to start without it.
CMD ["python", "app.py", "serve", "--host", "0.0.0.0", "--port", "8000"]
