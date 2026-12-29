FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd -m analyst && chown -R analyst /app
USER analyst
EXPOSE 8000
CMD ["sh","-c","python pipeline.py && exec python -m uvicorn app:app --host 0.0.0.0"]
