.PHONY: setup download test profile reproduce app clean

ifeq ($(OS),Windows_NT)
PYTHON := .venv/Scripts/python.exe
PYTEST := .venv/Scripts/pytest.exe
STREAMLIT := .venv/Scripts/streamlit.exe
else
PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
STREAMLIT := .venv/bin/streamlit
endif

setup:
	chmod +x setup.sh && ./setup.sh

download:
	$(PYTHON) -m ltr.cli download

test:
	$(PYTEST) -v tests/

profile:
	$(PYTHON) -m ltr.cli profile

reproduce:
	$(PYTHON) -m ltr.cli reproduce

app:
	$(STREAMLIT) run app/simulator.py

clean:
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in list(pathlib.Path('.').rglob('__pycache__')) + [pathlib.Path('.pytest_cache')]]"
