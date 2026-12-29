FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY app.py pipeline.py source.py index.html rank.py test_rank.py pytest.ini ./
# Leave code root-owned. The pipeline needs only its cache and report.
RUN useradd --create-home --user-group analyst \
    && install -d -m 0700 -o analyst -g analyst /app/.cache \
    && install -m 0644 -o analyst -g analyst /dev/null /app/report.json
USER analyst
EXPOSE 8000
CMD ["sh", "-ec", "python pipeline.py && exec python -m uvicorn app:app --host 0.0.0.0 --port 8000"]
