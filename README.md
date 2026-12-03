# TWMI-Bench: Think-with-Multiple-Images Benchmark

[Project page](https://lxysl.github.io/TWMI-Bench/) · [Dataset](https://huggingface.co/datasets/lxysl/TWMI-Bench)

TWMI-Bench evaluates multimodal models that actively process multiple input images before answering. It provides four inference protocols—`tool`, `tool-search`, `code`, and `direct`—plus final-answer, trajectory-intent, and step/turn-correctness judges.

## Installation

```bash
pip install -r requirements.txt
```

API models use provider keys from the environment. For example:

```bash
export OPENAI_API_KEY="your-openai-key"
export GEMINI_API_KEY="your-gemini-key"
```

Place local checkpoints under `models/Thyme-RL/` and `models/DeepEyesV2-7B/`, or override the model path in `cli/registry.py` or the runner CLI.

## Repository layout

```text
TWMI-Bench/
├── benchmarks/          # User-provided benchmark data
├── models/              # Local model checkpoints
├── eval_results/        # Prepared tasks, runs, predictions, and judge outputs
├── cli/                 # Prepare, run, and aggregate entry points
├── tool/                # Structured visual-tool protocol
├── tool-search/         # Tool retrieval plus structured visual tools
├── code/                # Free-form image-processing code protocol
├── direct/              # Direct-answer baseline
├── evaluation/          # LLM-as-a-judge evaluators and prompt templates
├── tools/               # Standalone request helper
└── utils/               # Shared runtime utilities
```

## Data

The benchmark is released on Hugging Face: <https://huggingface.co/datasets/lxysl/TWMI-Bench>.
The release stores tasks and images in Parquet; its `export_dataset.py` restores a local
`final.jsonl` plus the image files (requires `pyarrow` and `huggingface_hub`):

```bash
hf download lxysl/TWMI-Bench --repo-type dataset --local-dir TWMI-Bench-data
python TWMI-Bench-data/export_dataset.py --parquet-dir TWMI-Bench-data --output /absolute/path/dataset
```

`final.jsonl` also contains each task's reference trajectory, so it can be passed as
`--reference-trace` to the trajectory judges below.

## Prepare, run, and aggregate

Prepare a flat task directory from the exported dataset:

```bash
python -m cli.prepare \
  --source /absolute/path/dataset/final.jsonl \
  --task-dir eval_results/twmi_tasks
```

Run one model and protocol, then build its prediction JSONL. `--dataset-root` points to the
export directory, against which the image paths in `final.jsonl` are resolved:

```bash
python -m cli.run \
  --model gpt-5.4-thinking \
  --protocol tool \
  --task-dir eval_results/twmi_tasks \
  --dataset-root /absolute/path/dataset

python -m cli.evaluate \
  --model gpt-5.4-thinking \
  --protocol tool \
  --task-dir eval_results/twmi_tasks
```

Use `python -m cli.run --list` to inspect registered models and protocols. Replace `tool` with `tool-search`, `code`, or `direct` to run another protocol. Registry defaults write all artifacts below `eval_results/`; the `tool-search` protocol uses the canonical directory and prediction name `tool_search`.

## LLM-as-a-judge evaluation

The judge key argument is a file path. Pass `--judge-ak-file /path/to/key.txt`; do not substitute the key contents into the shell command. Omitting `--base-url` uses the official endpoint for the selected judge transport. Public OpenAI-compatible providers can be selected with their documented base URL.

Final-answer accuracy applies to all four protocols:

```bash
python -m evaluation.eval_final_answer_accuracy \
  --model gpt-5.4-thinking \
  --protocol tool \
  --predictions-dir eval_results/tool \
  --judge-model google/gemma-4-26B-A4B-it \
  --judge-api openai-chat \
  --judge-ak-file /path/to/openai_api_key.txt
```

For `tool` and `tool-search`, evaluate trajectory intent and per-call correctness with:

```bash
python -m evaluation.eval_intent \
  --model gpt-5.4-thinking \
  --protocol tool \
  --predictions-dir eval_results/tool \
  --reference-trace /path/to/reference_trace.jsonl \
  --judge-model qwen3.5-397b-a17b \
  --judge-api openai-chat \
  --judge-ak-file /path/to/openai_api_key.txt

python -m evaluation.eval_correctness \
  --model gpt-5.4-thinking \
  --protocol tool \
  --predictions-dir eval_results/tool \
  --judge-model qwen3.5-397b-a17b \
  --judge-api openai-chat \
  --judge-ak-file /path/to/openai_api_key.txt
```

For `code`, use the code-specific evaluators. Intent reads the complete raw model-emitted code and original images; correctness judges each image-producing turn from its code, available inputs, and generated outputs:

```bash
python -m evaluation.eval_intent_code \
  --model gpt-5.4-thinking \
  --predictions-dir eval_results/code \
  --reference-trace /path/to/reference_trace.jsonl \
  --judge-model qwen3.5-397b-a17b \
  --judge-api openai-chat \
  --judge-ak-file /path/to/openai_api_key.txt

python -m evaluation.eval_correctness_code \
  --model gpt-5.4-thinking \
  --predictions-dir eval_results/code \
  --judge-model qwen3.5-397b-a17b \
  --judge-api openai-chat \
  --judge-ak-file /path/to/openai_api_key.txt
```

Reference-trace rows are matched by `task_id` when available, otherwise by the task's `source_file` and `source_line`. The supported release schema is:

```json
{
  "source_file": "source.jsonl",
  "source_line": 1,
  "reference_trace": {
    "trace": [{"operation": "zoom_in", "intent": "Inspect the relevant region."}],
    "note": "Equivalent operations may also be valid."
  }
}
```

## Citation

```bibtex
@article{twmi-bench2026,
  title={TWMI-Bench: Benchmarking Active Visual Agents across Multiple Images},
  author={Authors Anonymous},
  journal={AAAI 2027 Submission},
  year={2027}
}
```
