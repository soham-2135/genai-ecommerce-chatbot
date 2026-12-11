FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --upgrade pip
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').save('/opt/embedding-model')"
COPY app ./app
COPY resources ./resources
COPY seed.sqlite ./seed.sqlite
COPY start.sh ./start.sh
CMD ["sh", "/app/start.sh"]
