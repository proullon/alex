import argparse
import asyncio
from . import ifeval


def positive(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def main():
    parser = argparse.ArgumentParser(description="Run public benchmarks against Alex")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare-ifeval", help="Download pinned upstream grader/data and NLTK resources")
    prepare.add_argument("--source-dir", default="benchmarks/.cache/ifeval")
    run = sub.add_parser("ifeval", help="Run official strict and loose IFEval scoring")
    run.add_argument("--source-dir", default="benchmarks/.cache/ifeval")
    run.add_argument("--url", default=None, help="Default: ALEX_URL or http://127.0.0.1:8080")
    run.add_argument("--model", required=True)
    run.add_argument("--backend", choices=("ollama", "openai"), default="ollama")
    run.add_argument("--agent-id", type=positive, help="Omit for Alex chat without a tool agent")
    run.add_argument("--max-planner-depth", type=int, choices=range(0, 6), default=0)
    run.add_argument("--timeout", type=positive, default=300)
    run.add_argument("--limit", type=positive, help="Seeded subset; report marked partial")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if args.command == "prepare-ifeval":
        ifeval.prepare(args.source_dir)
    else:
        asyncio.run(ifeval.run(args))
