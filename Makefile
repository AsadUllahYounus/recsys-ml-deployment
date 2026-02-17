train:
	python -m src.train

test:
	pytest -q

run:
	uvicorn app.main:app --reload
