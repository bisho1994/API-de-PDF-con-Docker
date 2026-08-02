FROM python:3.12-slim

WORKDIR /app

# Instalar dependencias del sistema necesarias para OpenCV (libGL.so.1)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 10000

CMD ["uvicorn", "backend:app", "--host", "0.0.0.0", "--port", "10000"]