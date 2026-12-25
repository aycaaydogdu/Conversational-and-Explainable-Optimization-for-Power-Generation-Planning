"""Run a local llama.cpp model without sharing reference labels."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

from .evaluate import HERE, SIZES, context, validate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=HERE / "stress.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, choices=SIZES, default=35)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--port", type=int, default=8491)
    parser.add_argument("--model", default="Qwen2.5-0.5B-Instruct-Q4_K_M")
    parser.add_argument(
        "--status-only",
        action="store_true",
        help="Prefill the JSON status key and decode only its value",
    )
    parser.add_argument(
        "--router",
        action="store_true",
        help="Use the alternative status-only instruction",
    )
    args = parser.parse_args()
    if args.router and not args.status_only:
        parser.error("--router requires --status-only")
    rows = [json.loads(s) for s in args.data.read_text().splitlines()]
    validate(rows, args.repo)
    from backend.clarify import INSTRUCTIONS, Clarification

    schema = Clarification.model_json_schema()
    system = (
        INSTRUCTIONS
        + "\nReturn a JSON object matching this schema: "
        + json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    )
    if args.router:
        system = (HERE / "router.txt").read_text()
    if args.ids:
        if set(args.ids) - {q["id"] for q in rows}:
            parser.error("Unknown id")
        rows = [q for q in rows if q["id"] in args.ids]

    def generate(q):
        data = json.dumps(
            {"context": context(q, args.size), "transcript": q["transcript"]},
            ensure_ascii=False,
        )
        prompt = (
            "<|im_start|>system\n"
            + system
            + "<|im_end|>\n<|im_start|>user\n"
            + data
            + "<|im_end|>\n<|im_start|>assistant\n"
        )
        options = dict(json_schema=schema, n_predict=200)
        if args.status_only:
            prompt += '{"status":"'
            options = dict(
                grammar='root ::= "ready" | "needs_clarification" | "unsupported"',
                n_predict=10,
            )
        t = time.monotonic()
        d = (
            client.post(
                "/completion",
                json=dict(prompt=prompt, **options, temperature=0, seed=491, cache_prompt=True),
            )
            .raise_for_status()
            .json()
        )
        return dict(
            id=q["id"],
            size=args.size,
            model=args.model,
            raw=d["content"],
            stop=d["stop_type"],
            input_tokens=d["tokens_evaluated"],
            output_tokens=d["tokens_predicted"],
            cached_tokens=d["timings"]["cache_n"],
            ms=round(1000 * (time.monotonic() - t)),
        )

    with (
        args.out.open("x", encoding="utf8") as f,
        httpx.Client(
            base_url=f"http://127.0.0.1:{args.port}", timeout=600, trust_env=False
        ) as client,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        for future in as_completed([pool.submit(generate, q) for q in rows]):
            record = future.result()
            print(json.dumps(record, ensure_ascii=False), file=f, flush=True)
            print(record["id"], record["size"], record["ms"], flush=True)


if __name__ == "__main__":
    main()
