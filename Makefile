.PHONY: install test validate-raw sim-replica sim-cohort benchmark lint app
install:
	pip install -e ".[dev,stats,app]"
test:
	pytest -q
lint:
	ruff check src tests
validate-raw:
	python -m bioastra.cli validate data/raw/bioAstra_crew_vitals.json
sim-replica:   # 3 crew, 14 sols, events mimicking the provided dataset
	python -m bioastra.cli simulate --profile provided_like --scenario provided_replica --seed 42 --out data/synthetic/replica
sim-cohort:    # virtual cohort for benchmarking detectors (ground-truth labelled)
	python -m bioastra.cli simulate --profile mars_transit --n-astronauts 100 --seed 7 --out data/synthetic/cohort
benchmark:     # run detector benchmark on synthetic cohort (100 astronauts × 180 sols)
	python -m bioastra.evaluate --n-astronauts 100 --n-sols 180 --seed 7 --profile mars_transit --events random --out data/benchmark
app:           # launch the BioAstra Sentinel Streamlit dashboard
	python -m streamlit run app/streamlit_app.py