export PYTHONPATH := .

test:
	python -m pytest -q tests/

partC:
	python experiments/c1_c2_pca_basics.py | tee reports/c1_c2_output.txt
	python experiments/c3_johnson_lindenstrauss.py | tee reports/c3_output.txt
	python experiments/c4_svd_benchmark.py | tee reports/c4_output.txt

cwru:
	python experiments/cwru_validation.py --data data/external/CWRU_Bearing_NumPy/Data --out reports/results/cwru.json

demo:
	python experiments/d_pipeline.py --synthetic --features bands  --out reports/results/demo_bands.json
	python experiments/d_pipeline.py --synthetic --features orders --out reports/results/demo_orders.json

partD:
	python experiments/d_pipeline.py --manifest data/manifest.csv --features bands  --out reports/results/phone_bands.json
	python experiments/d_pipeline.py --manifest data/manifest.csv --features orders --out reports/results/phone_orders.json

figures:
	python experiments/make_figures.py

report: figures
	python experiments/make_tables.py
	cd reports/latex && latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex

all: test partC cwru demo report

.PHONY: test partC cwru demo partD figures report all
