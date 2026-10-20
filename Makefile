PYTHON ?= python

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	cd app && npm install && npm run build

models:
	ollama pull qwen3:8b
	ollama pull gemma4:e4b

index:
	curl -X POST http://localhost:8000/api/index

run:
	uvicorn schoolwork_rag.api.main:create_app --factory --host 0.0.0.0 --port 8000

app-dev:
	cd app && npm run dev

mcp:
	$(PYTHON) -m schoolwork_rag.mcp_server

test:
	pytest --cov=src/schoolwork_rag --cov-report=term-missing

lint:
	ruff check .
	ruff format --check .

typecheck:
	mypy src/

docker-up:
	docker compose up --build
