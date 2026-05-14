FROM python:3.13-slim

WORKDIR /app

RUN pip install --no-cache-dir fastapi uvicorn[standard]

COPY src/ src/

ENV PYTHONPATH=/app/src

EXPOSE 8080

CMD ["uvicorn", "bluebeard.api:app", "--host", "0.0.0.0", "--port", "8080"]
