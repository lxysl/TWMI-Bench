# TWMI-Bench: Think-with-Multiple-Images Benchmark

TWMI-Bench is a benchmark for evaluating active visual agents across multiple images using the Think-with-Images (TWI) paradigm. This repository contains code for running inference with four different reasoning protocols and evaluating results on accuracy, intent, and step correctness metrics.

## Quick Start

```bash
# Set API keys (replace with your own)
export OPENAI_API_KEY="your-openai-key"
export DASHSCOPE_API_KEY="your-dashscope-key"

# Prepare task data
python -m cli.prepare --source benchmarks/twmi_en_tasks --task-dir eval_results/twmi_tasks

# Run inference (example: GPT-5.4 Thinking, Tool protocol)
python -m cli.run \
    --model gpt-5.4-thinking \
    --protocol tool \
    --task-dir eval_results/twmi_tasks \
    --out-dir eval_results/tool/gpt-5.4-thinking_tool_run

# Run code protocol
python -m cli.run \
    --model qwen3.5-397b-a17b \
    --protocol code \
    --task-dir eval_results/twmi_tasks \
    --out-dir eval_results/code/qwen3.5-397b-a17b_code_run
```

## Four Reasoning Protocols

The benchmark supports four distinct reasoning paradigms:

1. **Tool**: Function-calling with predefined visual tools (15 rounds max)
2. **Code**: Free-form Python code execution in sandboxed environment (15 rounds)
3. **Direct**: Baseline — model answers directly from images without tool use
4. **Tool-Search**: Tool + tool retrieval via natural language (30 rounds max)

Each protocol evaluates different aspects of multi-image understanding and reasoning capabilities.

## Model Support

Supported models include:

- **OpenAI-compatible APIs**: gpt-5.4-thinking, gpt-5.4, o4-mini, kimi-k2.5
- **DashScope**: qwen3.5-397b-a17b (judge), qwen3.6-plus  
- **Gemini-native**: gemini-3.1-pro, gemini-3.1-flash
- **Anthropic-native**: claude-opus-4-6
- **Local**: thyme, deepeyes (need to download models to `models/` directory)

List supported models and protocols:
```bash
python -m cli.run --list
```

## Directory Structure

```
TWMI-Bench/
├── cli/                          # Entry point scripts
│   ├── run.py                   # Main runner launcher
│   ├── prepare.py               # Flatten task directories
│   ├── evaluate.py              # Accuracy evaluation wrapper
│   └── registry.py              # Model & protocol definitions
├── tool/                         # Tool protocol runners (function calling)
├── code/                         # Code protocol runners (code execution)
├── direct/                       # Direct inference runners (no tools)
├── tool-search/                  # Tool search protocol runners
├── evaluation/                   # Evaluation scripts
│   ├── eval_final_answer_accuracy_simple.py
│   ├── eval_intent_simple.py
│   ├── eval_correctness_simple.py
│   ├── eval_intent_code_simple.py
│   ├── eval_correctness_code_simple.py
│   └── prompts/                  # Judge prompt templates
├── configs/                      # Configuration files
│   ├── api.json.example         # API template
│   └── search_config.json       # Search tool config
├── tools/                        # Shared utilities
│   └── request_llm_tool.py      # LLM API request helper
├── models/                       # Local models (thyme, deepeyes)
└── benchmarks/                   # Task data (user-provided)
```

## Data Format

### Input Tasks (`benchmarks/twmi_en_tasks/`)

Task JSON files follow this format:
```json
{
  "task_id": "unique_identifier",
  "category": "focusing/counting/chart/etc",
  "metadata": {
    "question": "What is the difference between these charts?",
    "answer": "The second chart shows higher growth rates..."
  },
  "input": {
    "images": ["img1.png", "img2.png"],
    "prompt": "Compare these two charts and explain the key differences."
  }
}
```

Reference traces (`reference_trace.jsonl`) should contain:
```json
{
  "task_id": "unique_identifier",
  "traces": [
    {
      "steps": [
        {"tool": "zoom_in", "reason": "Focus on region X"},
        {"tool": "crop", "reason": "Extract specific area"}
      ]
    }
  ]
}
```

## Running Inference

### Single Task

```bash
python -m cli.run \
    --model qwen3.5-397b-a17b \
    --protocol tool \
    --task-dir eval_results/twmi_tasks \
    --max-tasks 1 \
    --dry-run  # Print command without executing
```

### Full Evaluation

Run all models x protocols combinations (requires shell orchestration):

```bash
for protocol in tool code tool-search direct; do
  for model in gpt-5.4-thinking qwen3.5-397b-a17b gemini-3.1-pro; do
    python -m cli.run \
      --model $model \
      --protocol $protocol \
      --task-dir eval_results/twmi_tasks \
      --out-dir eval_results/$protocol/$model
  done
done
```

### Intent Score for Code Protocol (0-3 scale)

Evaluate overall strategy against reference trace:

```bash
python -m evaluation.eval_intent_code_simple \
    --model qwen3.5-397b-a17b \
    --protocol code \
    --predictions-dir eval_results/code \
    --reference-trace reference_trace.jsonl \
    --judge-model qwen3.5-397b-a17b \
    --judge-api openai-chat \
    --judge-base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
    --judge-ak-file dashscope_ak.txt
```

Output structure per task:
```
eval_results/<protocol>/<model>/
  <task_id>/
    model_answer.txt
    conversation.json
    tool_use_list.json
    run_meta.json
    tool_images/   # Generated tool output images
```

## Evaluation

### Final Answer Accuracy

Use LLM-as-a-judge to compare model answer vs gold answer:

```bash
python -m evaluation.eval_final_answer_accuracy_simple \
    --model qwen3.5-397b-a17b \
    --protocol tool \
    --predictions-dir eval_results/tool \
    --judge-model qwen3.5-397b-a17b \
    --judge-api openai-chat \
    --judge-base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
    --judge-ak-file dashscope_ak.txt \
    --temperature 0.0
```

Outputs `summary.json` with accuracy metrics per category/dimension.

### Intent Score (0-3 scale)

Evaluate overall trajectory strategy against reference trace:

```bash
python -m evaluation.eval_intent_simple \
    --model qwen3.5-397b-a17b \
    --protocol tool \
    --predictions-dir eval_results/tool \
    --reference-trace reference_trace.jsonl \
    --judge-model qwen3.5-397b-a17b \
    --judge-api openai-chat \
    --judge-base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
    --judge-ak-file dashscope_ak.txt
```

Scores:
- **3**: Perfect strategy matching reference
- **2**: Good strategy with minor deviations
- **1**: Weak but relevant attempt
- **0**: Incorrect or random approach

### Step Correctness Score (per-step, 0/1)

Evaluate each tool call for correctness:

```bash
python -m evaluation.eval_correctness_simple \
    --model qwen3.5-397b-a17b \
    --protocol tool \
    --predictions-dir eval_results/tool \
    --reference-trace reference_trace.jsonl \
    --judge-model qwen3.5-397b-a17b \
    --judge-api openai-chat \
    --judge-base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
    --judge-ak-file dashscope_ak.txt
```

Computes step-level micro-accuracy (correct steps / total steps).

## Judge Configuration

For DashScope API (recommended judge):
```bash
--judge-api openai-chat
--judge-base-url https://dashscope.aliyuncs.com/compatible-mode/v1
--judge-ak-file $(cat ~/.config/dashscope_api_key)
```

For OpenAI API:
```bash
--judge-api openai-chat
--judge-base-url https://api.openai.com/v1
--judge-ak-file $(cat ~/.config/openai_api_key)
```

For Anthropic (Claude-native):
```bash
--judge-api anthropic-messages
--judge-base-url https://api.anthropic.com
--judge-ak-file $(cat ~/.config/anthropic_api_key)
```

## Requirements

Install dependencies:
```bash
pip install -r requirements.txt
```

Or manually:
```bash
pip install openai pillow numpy matplotlib requests fastapi uvicorn
pip install transformers==5.5.4  # For local models
```

## Citation

If you use TWMI-Bench in your research, please cite our paper:

```bibtex
@article{twmi-bench2026,
  title={TWMI-Bench: Benchmarking Active Visual Agents across Multiple Images},
  author={Authors Anonymous},
  journal={AAAI 2027 Submission},
  year={2027}
}
```

## License

This code is released under the MIT License. See LICENSE file for details.

## Contributing

We welcome contributions! Please note:
- Maintain anonymity during peer review period
- Keep API keys out of code (use environment variables or config files)
- Follow existing code style and commenting conventions
- Add tests for new features where applicable

## Troubleshooting

**Issue**: `ImportError: cannot import name 'resolve_model'`
- **Fix**: Ensure PYTHONPATH includes TWMI-Bench root directory
  ```bash
  export PYTHONPATH="/path/to/TWMI-Bench:$PYTHONPATH"
  ```

**Issue**: `Model not found: gpt-5.4-thinking`
- **Fix**: Check `cli/registry.py` MODEL_REGISTRY for valid model aliases

**Issue**: Predictions file not found
- **Fix**: Use exact naming pattern: `{model}_{protocol}_predictions.jsonl`

For issues, please open an issue on GitHub after publication.
