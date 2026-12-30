.PHONY: install test toy prepare train eval-base eval-adapter compare report
install:
	python -m pip install -e '.[train,qlora,report,dev]'
test:
	python -m pytest -q
toy:
	python scripts/make_smoke_dataset.py --count 120
	python scripts/prepare_data.py --source jsonl --input data/sample/toy_instructions.jsonl --output data/smoke
prepare:
	python scripts/prepare_data.py --source dolly
train:
	python scripts/train.py --config configs/qwen_05b_qlora.yaml
eval-base:
	python scripts/evaluate.py --config configs/qwen_05b_qlora.yaml --checkpoint base --output results/base
eval-adapter:
	python scripts/evaluate.py --config configs/qwen_05b_qlora.yaml --checkpoint adapter --output results/adapter
compare:
	python scripts/compare.py --base results/base --adapter results/adapter --output results/comparison.json
report:
	python scripts/plot_results.py --comparison results/comparison.json
