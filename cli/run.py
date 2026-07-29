"""Run one (model, protocol, task_dir) combination.

This is purely a launcher: it reads the registry, picks the right runner
script, builds the argv, and execs it. Parallelism / retries / queueing
are explicitly *out of scope* — that belongs to a separate orchestrator.

CLI:
  python -m cli.run \
      --model gpt-5.4-thinking \
      --protocol tool \
      --task-dir eval_results/twmi_tasks
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
AGENTIC_DIR = THIS_DIR.parent
sys.path.insert(0, str(AGENTIC_DIR))

from cli.registry import (  # noqa: E402
    DEFAULT_ANTHROPIC_BASE_URL,
    DEFAULT_GEMINI_BASE_URL,
    DEFAULT_OPENAI_BASE_URL,
    ModelSpec,
    ProtocolSpec,
    ROOT,
    default_predictions_jsonl,
    default_run_dir,
    default_summary_json,
    list_supported,
    resolve_model,
    resolve_protocol,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=False, default="",
                    help="Model alias from registry (e.g. gpt-5.4-thinking, thyme).")
    ap.add_argument("--protocol", required=False, default="",
                    help="One of: tool, code, tool-search, direct.")
    ap.add_argument("--task-dir", type=Path, default=None,
                    help="Flat task directory built by `cli.prepare`.")
    ap.add_argument("--dataset-root", type=Path, default=None,
                    help="Root directory for resolving relative image paths in task JSONs. "
                         "Default: parent of this repository.")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Override per-task run dir. Default: eval_results/<protocol>/<slug><suffix>.")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="Sampling temperature.")
    ap.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "api-default"),
        default="high",
        help="Reasoning effort for OpenAI-compatible reasoning models. "
             "Defaults to the model registry value, then high. Use api-default to omit the field.",
    )
    ap.add_argument("--max-rounds", type=int, default=None,
                    help="Override protocol's default max_rounds. Ignored for direct.")
    ap.add_argument("--max-tool-calls", type=int, default=None,
                    help="Override protocol's default max_tool_calls. Ignored for direct.")
    ap.add_argument("--max-tasks", type=int, default=0,
                    help="0 = unlimited.")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--task-delay", type=float, default=None,
                    help="Override protocol's default task_delay (seconds).")
    # Unified image policy passed to every runner (all 4 model kinds get identical
    # images → fair comparison). Defaults cap each image at <=4.5MB JPEG q95 while
    # preserving full resolution; small images stay original/lossless.
    ap.add_argument("--image-max-size-mb", type=float, default=3.5,
                    help="Per-image size cap in MB before JPEG compression kicks in.")
    ap.add_argument("--image-quality", type=int, default=95,
                    help="JPEG quality (1-100) used when an image must be compressed.")
    ap.add_argument("--max-image-pixels", type=int, default=8192 * 8192,
                    help="Max pixels (w*h); larger images are downscaled. Default keeps full res.")
    ap.add_argument("--skip-existing", action="store_true", default=True)
    ap.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    ap.add_argument("--list", action="store_true",
                    help="Print supported models and protocols, then exit.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the command that would be executed and exit.")
    ap.add_argument(
        "--gemini-api-format",
        choices=("native", "openai"),
        default="native",
        help="Gemini transport for kind=gemini.",
    )
    return ap.parse_args()


def runner_for(spec: ModelSpec, proto: ProtocolSpec) -> Path:
    if spec.kind == "api":
        if spec.api_transport == "responses":
            rel = proto.runner_api_responses
        elif spec.api_transport == "chat":
            rel = proto.runner_api
        else:
            raise ValueError(f"Unknown api_transport for {spec.alias}: {spec.api_transport!r}")
    elif spec.kind == "anthropic":
        rel = proto.runner_anthropic
        if not rel:
            raise ValueError(
                f"Protocol {proto.name!r} has no Claude (Anthropic) runner. "
                f"Cannot run model {spec.alias!r} with this protocol."
            )
    elif spec.kind == "gemini":
        rel = proto.runner_gemini
        if not rel:
            raise ValueError(
                f"Protocol {proto.name!r} has no Gemini native runner. "
                f"Cannot run model {spec.alias!r} with this protocol."
            )
    elif spec.kind == "local":
        if spec.real_id == "thyme":
            rel = proto.runner_thyme
        elif spec.real_id == "deepeyes":
            rel = proto.runner_deepeyes
        else:
            raise ValueError(f"Unknown local model real_id: {spec.real_id}")
    else:
        raise ValueError(f"Unknown model kind: {spec.kind}")
    return AGENTIC_DIR / rel


def aggregate_paths_for_out_dir(proto: ProtocolSpec, out_dir: Path) -> tuple[Path, Path]:
    base_name = out_dir.name
    suffix = proto.suffix
    if base_name.endswith(suffix):
        prefix = base_name[: -len(suffix)]
    else:
        prefix = base_name
    predictions = out_dir.with_name(f"{prefix}{suffix.replace('_run', '_predictions.jsonl')}")
    summary = out_dir.with_name(f"{prefix}{suffix.replace('_run', '_summary.json')}")
    return predictions, summary


def build_command(args: argparse.Namespace, spec: ModelSpec, proto: ProtocolSpec,
                  task_dir: Path, out_dir: Path, python_bin: str) -> list[str]:
    runner = runner_for(spec, proto)
    if not runner.is_file():
        raise FileNotFoundError(f"Runner not found: {runner}")

    task_delay = args.task_delay
    if task_delay is None:
        # api + anthropic + gemini are remote, rate-limit-prone → use the api delay;
        # only local (thyme/deepeyes) uses the local delay.
        task_delay = proto.default_task_delay_local if spec.kind == "local" else proto.default_task_delay_api

    temperature = spec.default_temperature if spec.default_temperature >= 0 else args.temperature
    dataset_root = (args.dataset_root.expanduser().resolve()
                    if args.dataset_root is not None else ROOT)
    cmd: list[str] = [
        python_bin, str(runner),
        "--task_dir", str(task_dir),
        "--dataset_root", str(dataset_root),
        "--out_dir", str(out_dir),
        "--temperature", str(temperature),
        "--task_delay", str(task_delay),
        "--shard", str(args.shard),
        "--num_shards", str(args.num_shards),
        # Unified image policy for every runner / model kind (underscore flag
        # names are identical across all 16 runners + direct_utils).
        "--image_max_size_mb", str(args.image_max_size_mb),
        "--image_quality", str(args.image_quality),
        "--max_image_pixels", str(args.max_image_pixels),
    ]
    if args.max_tasks:
        cmd += ["--max_tasks", str(args.max_tasks)]
    if args.skip_existing:
        cmd += ["--skip_existing"]

    if proto.use_rounds:
        cmd += [
            "--max_rounds", str(args.max_rounds if args.max_rounds is not None else proto.default_max_rounds),
            "--max_tool_calls", str(args.max_tool_calls if args.max_tool_calls is not None else proto.default_max_tool_calls),
        ]
    elif proto.name == "direct":
        if args.out_dir is None:
            predictions_jsonl = default_predictions_jsonl(proto, spec)
            summary_json = default_summary_json(proto, spec)
        else:
            predictions_jsonl, summary_json = aggregate_paths_for_out_dir(proto, out_dir)
        cmd += [
            "--output_jsonl", str(predictions_jsonl),
            "--summary_json", str(summary_json),
        ]

    if spec.kind == "api":
        base_url = spec.base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE_URL
        api_key = os.environ.get("OPENAI_API_KEY") or ""
        cmd += [
            "--model", spec.real_id,
            "--api_key", api_key,
            "--base_url", base_url,
        ]
        reasoning_effort = args.reasoning_effort or spec.default_reasoning_effort or "high"
        cmd += ["--reasoning_effort", reasoning_effort]
    elif spec.kind == "anthropic":
        # Claude-native endpoint + its own key. Pass --ak_file (a path) rather
        # than --api_key so the secret never lands in the process argv. The
        # runner appends "/v1/messages" to base_url, so pass it without /v1.
        ak_file = os.environ.get("ANTHROPIC_AK_FILE", "")
        base_url = os.environ.get("ANTHROPIC_BASE_URL") or DEFAULT_ANTHROPIC_BASE_URL
        cmd += [
            "--model", spec.real_id,
            "--ak_file", str(Path(ak_file)),
            "--base_url", base_url,
        ]
    elif spec.kind == "gemini":
        # Gemini uses file-path based secret passing for both native and
        # OpenAI-compatible transports so keys never appear in argv/dry-run logs.
        if args.gemini_api_format == "openai":
            ak_file = os.environ.get("GEMINI_OPENAI_AK_FILE", "")
            base_url = (
                os.environ.get("GEMINI_OPENAI_BASE_URL")
                or os.environ.get("OPENAI_BASE_URL")
                or spec.base_url
                or DEFAULT_OPENAI_BASE_URL
            )
            cmd += [
                "--model", spec.real_id,
                "--ak_file", str(Path(ak_file)),
                "--base_url", base_url,
                "--api_format", "openai",
            ]
        else:
            ak_file = os.environ.get("GEMINI_AK_FILE", "")
            base_url = spec.base_url or os.environ.get("GEMINI_BASE_URL") or DEFAULT_GEMINI_BASE_URL
            cmd += [
                "--model", spec.real_id,
                "--ak_file", str(Path(ak_file)),
                "--base_url", base_url,
                "--api_format", "native",
            ]
    else:
        if not spec.model_path:
            raise ValueError(f"Local model {spec.alias} has no model_path in registry.")
        cmd += ["--model_path", spec.model_path]

    return cmd


def main() -> None:
    args = parse_args()
    if args.list:
        print(list_supported())
        return
    if not args.model or not args.protocol:
        raise SystemExit("--model and --protocol are required (use --list to see options)")

    spec = resolve_model(args.model)
    proto = resolve_protocol(args.protocol)

    if args.task_dir is None:
        raise SystemExit("--task-dir is required (build with `python -m cli.prepare` first)")
    task_dir = args.task_dir.expanduser().resolve()
    if not task_dir.is_dir():
        raise SystemExit(f"--task-dir not found: {task_dir}")

    out_dir = (args.out_dir.expanduser().resolve()
               if args.out_dir is not None else default_run_dir(proto, spec))
    out_dir.mkdir(parents=True, exist_ok=True)

    python_bin = os.environ.get("PYTHON_BIN") or "python"

    try:
        cmd = build_command(args, spec, proto, task_dir, out_dir, python_bin)
    except ValueError as e:
        raise SystemExit(str(e)) from None

    transport = f", transport={spec.api_transport}" if spec.kind == "api" else ""
    print(f"[run] model={spec.alias} ({spec.kind}, real_id={spec.real_id}{transport})")
    print(f"[run] protocol={proto.name}")
    print(f"[run] task_dir={task_dir}")
    print(f"[run] out_dir={out_dir}")
    redacted = [c if not (i > 0 and cmd[i - 1] == "--api_key") else "<REDACTED>"
                for i, c in enumerate(cmd)]
    print(f"[run] cmd={' '.join(redacted)}")

    if args.dry_run:
        return

    env = os.environ.copy()
    # Make sure imports inside the runners can find sibling modules.
    env["PYTHONPATH"] = f"{AGENTIC_DIR}:{AGENTIC_DIR / 'utils'}:{env.get('PYTHONPATH', '')}".rstrip(":")

    rc = subprocess.run(cmd, env=env, cwd=str(AGENTIC_DIR)).returncode
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
