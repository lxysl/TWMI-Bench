<div align="center">

<h1>TWMI-Bench: Benchmarking Active Visual Agents<br>across Multiple Images</h1>

<p>
  Xiaoyu Liu<sup>1,2</sup>,
  Yongdong Luo<sup>2,3</sup>,
  Yuhao Chen<sup>2</sup>,
  YiFan Zhang<sup>4</sup>,
  Minghua Wu<sup>3</sup>,
  Xiawu Zheng<sup>3</sup>,
  Yibo Hu<sup>2</sup>,
  Meiguang Jin<sup>2</sup>,
  Chaoyou Fu<sup>1,†</sup>
</p>

<p>
  <sup>1</sup>Nanjing University&nbsp;&nbsp;
  <sup>2</sup>Taobao &amp; Tmall Group of Alibaba&nbsp;&nbsp;
  <sup>3</sup>Xiamen University<br>
  <sup>4</sup>Institute of Automation, Chinese Academy of Sciences<br>
  <sup>†</sup>Corresponding author
</p>

<p>
  <a href="https://arxiv.org/pdf/2612.13699"><img alt="Paper" src="https://img.shields.io/badge/Paper-PDF-4b5563?logo=googledocs&logoColor=white"></a>
  <a href="https://arxiv.org/abs/2612.13699"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2612.13699-b31b1b?logo=arxiv&logoColor=white"></a>
  <a href="https://lxysl.github.io/TWMI-Bench/"><img alt="Project Page" src="https://img.shields.io/badge/Project-Page-2f6feb?logo=googlechrome&logoColor=white"></a>
  <a href="https://huggingface.co/datasets/lxysl/TWMI-Bench"><img alt="Dataset" src="https://img.shields.io/badge/Dataset-Hugging%20Face-ffd21e?logo=huggingface&logoColor=black"></a>
</p>

</div>

<p align="center">
  <a href="assets/teaser_video.mp4"><img src="assets/teaser_video.gif" width="100%" alt="TWMI-Bench at a glance"></a>
</p>
<p align="center"><em>
  TWMI-Bench at a glance (click for the <a href="assets/teaser_video.mp4">MP4 version</a>).
</em></p>

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="Overview of TWMI-Bench">
</p>
<p align="center"><em>
  Overview of TWMI-Bench. Left: examples with strong inter-image dependencies, where the model must invoke
  multi-image tools to answer accurately. Middle: benchmark and tool statistics. Right: the capability taxonomy.
</em></p>

## News

- **[2026-12]** TWMI-Bench is accepted to AAAI 2027. The [paper](https://arxiv.org/abs/2612.13699), the code, the [dataset](https://huggingface.co/datasets/lxysl/TWMI-Bench), and the [project page](https://lxysl.github.io/TWMI-Bench/) are released.

## Overview

Multimodal large language models are evolving from passive visual perceivers into active visual agents that
transform images with tools or code, a paradigm known as Think-with-Images (TWI). Existing evaluations, however,
largely center on a single focal image. **TWMI-Bench** evaluates *Think-with-Multiple-Images* (TWMI): tasks whose
answer depends on coordinating visual operations across images.

- **1,349 human-verified tasks** across 8 capability categories and 34 subcategories, stratified by three
  difficulty levels and by strong versus weak inter-image dependency. Each task has 3.06 images on average.
- **Four inference protocols** with **61 visual tools** (41 single-image and 20 multi-image) behind the
  tool-based ones.
- **Process-level evaluation.** Besides final-answer accuracy, the evaluation measures trajectory intent
  (against expert reference trajectories), step correctness, and tool-use efficiency, accepting equivalent
  operations and valid execution orders.

| Protocol | What the model can do |
| --- | --- |
| Direct | Answer from the input images, without operating on them |
| Tool | Call the 61 visual tools |
| Tool Search | Start with `tool_search` and ten default tools; retrieve the other tools on demand |
| Code | Write free-form image-processing code |

**Main findings.** The strongest model reaches only 62.86% accuracy, while specialized TWI models remain below
29%. Tool access is not uniformly beneficial: it improves GPT-5.4 Thinking by 11.16 points but reduces Thyme by
4.92 points. Most models severely underuse multi-image tools relative to expert trajectories, and higher-quality
trajectories consistently align with better final-answer accuracy. The full leaderboard is on the
[project page](https://lxysl.github.io/TWMI-Bench/#leaderboard).

## Getting Started

### Installation

```bash
git clone https://github.com/lxysl/TWMI-Bench.git
cd TWMI-Bench
pip install -r requirements.txt
```

API models use provider keys from the environment, for example:

```bash
export OPENAI_API_KEY="your-openai-key"
export GEMINI_API_KEY="your-gemini-key"
```

Place local checkpoints under `models/Thyme-RL/` and `models/DeepEyesV2-7B/`, or override the model path in
`cli/registry.py` or the runner CLI.

### Data

The benchmark is released on [Hugging Face](https://huggingface.co/datasets/lxysl/TWMI-Bench). The release stores
tasks and images in Parquet; its `export_dataset.py` restores a local `final.jsonl` plus the image files
(requires `pyarrow` and `huggingface_hub`):

```bash
hf download lxysl/TWMI-Bench --repo-type dataset --local-dir TWMI-Bench-data
python TWMI-Bench-data/export_dataset.py --parquet-dir TWMI-Bench-data --output /absolute/path/dataset
```

`final.jsonl` also contains each task's reference trajectory, so it can be passed as `--reference-trace` to the
trajectory judges below.

### Run a model

Prepare a flat task directory from the exported dataset:

```bash
python -m cli.prepare \
  --source /absolute/path/dataset/final.jsonl \
  --task-dir eval_results/twmi_tasks
```

Run one model and protocol, then build its prediction JSONL. `--dataset-root` points to the export directory,
against which the image paths in `final.jsonl` are resolved:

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

Use `python -m cli.run --list` to inspect registered models and protocols. Replace `tool` with `tool-search`,
`code`, or `direct` to run another protocol. Registry defaults write all artifacts below `eval_results/`; the
`tool-search` protocol uses the canonical directory and prediction name `tool_search`.

## Evaluation

Final-answer accuracy, IS, and SCS are scored by LLM judges. The judge key argument is a file path: pass
`--judge-ak-file /path/to/key.txt` and do not substitute the key contents into the shell command. Omitting
`--base-url` uses the official endpoint for the selected judge transport; public OpenAI-compatible providers can
be selected with their documented base URL. The commands below use the judges of the paper:
`google/gemma-4-26B-A4B-it` for final answers and `qwen3.5-397b-a17b` for trajectories.

| Metric | Protocols | Evaluator |
| --- | --- | --- |
| Final-answer accuracy | all four | `evaluation.eval_final_answer_accuracy` |
| Intent Score (IS) | Tool, Tool Search | `evaluation.eval_intent` |
| Step Correctness Score (SCS) | Tool, Tool Search | `evaluation.eval_correctness` |
| Intent Score (IS) | Code | `evaluation.eval_intent_code` |
| Step Correctness Score (SCS) | Code | `evaluation.eval_correctness_code` |

**Final-answer accuracy** applies to all four protocols:

```bash
python -m evaluation.eval_final_answer_accuracy \
  --model gpt-5.4-thinking \
  --protocol tool \
  --predictions-dir eval_results/tool \
  --judge-model google/gemma-4-26B-A4B-it \
  --judge-api openai-chat \
  --judge-ak-file /path/to/openai_api_key.txt
```

**Trajectory intent and per-call correctness** for `tool` and `tool-search`:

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

**Code-specific evaluators** for `code`. Intent reads the complete raw model-emitted code and the original images;
correctness judges each image-producing turn from its code, available inputs, and generated outputs:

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

<details>
<summary><b>Reference-trace format</b></summary>
<br>

Reference-trace rows are matched by `task_id` when available, otherwise by the task's `source_file` and
`source_line`. The supported release schema is:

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

</details>

## Repository Structure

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

## Citation

If you find TWMI-Bench useful, please cite:

```bibtex
@misc{liu2026twmibench,
  title        = {TWMI-Bench: Benchmarking Active Visual Agents across Multiple Images},
  author       = {Xiaoyu Liu and Yongdong Luo and Yuhao Chen and YiFan Zhang and
                  Minghua Wu and Xiawu Zheng and Yibo Hu and Meiguang Jin and Chaoyou Fu},
  year         = {2026},
  eprint       = {2612.13699},
  archivePrefix= {arXiv},
  primaryClass = {cs.CV}
}
```

## Acknowledgements

This repository draws on the code of [Agentic-MME](https://github.com/ChoS3nE11ven/Agentic-MME) and [VTC-Bench](https://github.com/zhuzil/VTC-Bench). We thank their authors for open-sourcing them.
