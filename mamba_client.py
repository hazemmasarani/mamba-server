"""Simple load-test client for the Falcon-Mamba HTTP server."""

from __future__ import annotations
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Tuple


def _post(
    host: str,
    port: int,
    payload: Dict[str, Any],
    timeout: float,
) -> Tuple[int, Dict[str, Any]]:
    """Send a POST request to /generate and return status plus JSON payload."""
    encoded = json.dumps(payload).encode("utf-8")
    url = f"http://{host}:{port}/generate"
    request = urllib.request.Request(
        url=url,
        data=encoded,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8")
        return response.status, json.loads(body)


def run_batch(
    host: str,
    port: int,
    prompt: str,
    batch_size: int,
    max_new_tokens: int,
    min_new_tokens: int,
    temperature: float,
    top_p: float,
    stop_on_eos: bool,
    timeout: float,
) -> List[Dict[str, Any]]:
    """Send a single batched request to the server."""
    prompts = [prompt] * batch_size
    payload = {
        "max_new_tokens": max_new_tokens,
        "min_new_tokens": min_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stop_on_eos": stop_on_eos,
    }
    if batch_size == 1:
        payload["prompt"] = prompts[0]
    else:
        payload["prompts"] = prompts
    status, response = _post(host, port, payload, timeout)

    if batch_size == 1 or "results" not in response:
        entries = [response]
    else:
        entries = response.get("results", [])
        if len(entries) != batch_size:
            # Safeguard: pad or truncate to match expected batch size
            entries = (entries + [{}] * batch_size)[:batch_size]

    shared_meta = {
        key: response.get(key)
        for key in ("model_id", "max_new_tokens", "min_new_tokens")
    }

    return [
        {
            "index": idx,
            "status": status,
            "response": {**shared_meta, **(entries[idx] or {})},
        }
        for idx in range(batch_size)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Hit a running Falcon-Mamba server with replicated prompts "
            "to exercise batch-size and sequence-length settings."
        )
    )
    parser.add_argument("--host", default="0.0.0.0", help="Server host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Server port (default: 8000)")
    parser.add_argument("--prompt", required=True, help="Prompt text to replicate.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Number of requests to fire sequentially.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Target completion length per request.",
    )
    parser.add_argument(
        "--min-new-tokens",
        type=int,
        default=0,
        help="Minimum completion length per request (defaults to max).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.9,
        help="Sampling temperature (use 0 for greedy decoding).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Top-p nucleus sampling probability.",
    )
    parser.add_argument(
        "--stop-on-eos",
        action="store_true",
        help="Stop generation early when EOS is produced (default: keep generating).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="HTTP request timeout in seconds.",
    )
    args = parser.parse_args()

    min_tokens = args.min_new_tokens or args.max_new_tokens
    start_time = time.time()
    try:
        responses = run_batch(
            host=args.host,
            port=args.port,
            prompt=args.prompt,
            batch_size=max(1, args.batch_size),
            max_new_tokens=max(1, args.max_new_tokens),
                min_new_tokens=max(0, min_tokens),
                temperature=args.temperature,
                top_p=args.top_p,
                stop_on_eos=args.stop_on_eos,
                timeout=args.timeout,
        )
    except urllib.error.URLError as error:
        print(f"Request failed: {error}", file=sys.stderr)
        sys.exit(1)

    duration = time.time() - start_time
    print(f"Completed {len(responses)} requests in {duration:.2f}s")
    for item in responses:
        status = item["status"]
        response = item["response"]
        tokens = response.get("tokens_generated")
        completion = response.get("completion", "")[:200]
        print(f"[{item['index']}] status={status} tokens={tokens} text={completion!r}")


if __name__ == "__main__":
    main()
