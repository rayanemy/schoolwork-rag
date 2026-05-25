PYTHON ?= python

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

run:
	uvicorn schoolwork_rag.api.main:create_app --factory --host 0.0.0.0 --port 8000

test:
	pytest --cov=src/schoolwork_rag --cov-report=term-missing

lint:
	ruff check .
	ruff format --check .

typecheck:
	mypy src/

docker-up:
	docker compose up --build
