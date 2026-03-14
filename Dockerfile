FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8002
EXPOSE 8503

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8002"]
