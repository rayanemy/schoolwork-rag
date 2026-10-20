# the study app, built once
FROM node:24-slim AS app
WORKDIR /app
COPY app/package.json app/package-lock.json ./
RUN npm ci
COPY app/ ./
RUN npm run build

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /srv

# cpu build of pytorch: the embedder and reranker also run without a gpu, only slower
RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-cache-dir --no-deps .
COPY --from=app /app/dist app/dist

EXPOSE 8000

CMD ["uvicorn", "schoolwork_rag.api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
