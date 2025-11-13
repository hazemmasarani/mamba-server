"""Utility helpers for loading and serving Mamba models."""

from __future__ import annotations
import argparse
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Type

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from mamba_server import server_factory

MODEL_ID = "tiiuae/falcon-mamba-7b"
CACHE_DIR = Path(__file__).resolve().parent.parent / "mamba_parallelism" / "hf-cache"
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8000
LOGGER = logging.getLogger(__name__)


def ensure_cache_dir(path: Path) -> None:
    """Create the cache directory if it does not already exist."""
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)


def _resolve_device(explicit_device: Optional[str] = None) -> torch.device:
    """Return the target torch device, prioritising a single GPU when available."""
    if explicit_device:
        return torch.device(explicit_device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(cache_dir: Optional[Path] = None, device: Optional[str] = None):
    """Load Mamba with a configurable Hugging Face cache location."""
    resolved_cache = Path(cache_dir) if cache_dir else CACHE_DIR
    ensure_cache_dir(resolved_cache)
    target_device = _resolve_device(device)
    torch_dtype = torch.float16 if target_device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        cache_dir=str(resolved_cache),
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    )
    model.to(target_device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        cache_dir=str(resolved_cache),
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer

def generate(
        model: InferenceServer, 
        tokenizer: AutoTokenizer,
        prompt: str, 
        sequence_length: int = 512,
        temperature: float = 1.0, 
        top_p: float = 1.0, 
        min_tokens: int|None = 10, 
        max_tokens: int|None = 50, 
        stop_on_eos: bool|None = True,
    ):
    """
    Generate text autoregressively using this server's infer() method.
    """
    print("Min and Max token length", min_tokens, max_tokens)
    # ---- Step 1: Tokenize ----
    encoding = tokenizer(
        prompt, 
        return_tensors="pt", 
        truncation=True, 
        max_length=sequence_length, 
        padding="max_length"
    )
    input_ids = encoding["input_ids"]

    # ---- Step 2: Embedding ----
    embeddings = model.embedd_tokens(input_ids)

    # ---- Step 3: Autoregressive generation ----
    lm_head = AutoModelForCausalLM.from_pretrained("state-spaces/mamba-2.8b-hf").eval().get_output_embeddings()
    output_tokens = None
    i = 0
    while i < min_tokens:
        output_ids = model.infer(embeddings.detach())

        last_hidden = output_ids[:, -1, :]
        logits = lm_head(last_hidden)

        probs = torch.softmax(logits / temperature, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        
        if output_tokens is None:
            output_tokens = next_token
        else:
            output_tokens = torch.cat([output_tokens, next_token], dim=1)
        
        print(f"Output tokens: {output_tokens}")

        embeddings = output_ids
        i += 1
    
    print(f"Last Output tokens: {output_tokens}")
    output_text = tokenizer.decode(output_tokens[0], skip_special_tokens=False)
    print(f"Generated text: {output_text}")
    return output_text
    


class MambaService:
    """Thread-safe inference wrapper around a single-GPU Mamba model."""

    def __init__(self, model: AutoModelForCausalLM, tokenizer: AutoTokenizer):
        self.model = model
        self.tokenizer = tokenizer
        # self.device = next(model.parameters()).device
        self.lock = threading.Lock()

    def generate(
        self,
        prompt: str | list[str],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.9,
        top_p: float = 0.9,
        min_new_tokens: Optional[int] = None,
        stop_on_eos: bool = True,
    ) -> Dict[str, Any]:
        """Generate text for one or more prompts."""
        if isinstance(prompt, str):
            prompts = [prompt]
        elif isinstance(prompt, list) and prompt and all(isinstance(p, str) for p in prompt):
            prompts = prompt
        else:
            raise ValueError("Prompt must be a non-empty string or list of strings.")

        if any(len(p.strip()) == 0 for p in prompts):
            raise ValueError("Prompt must be a non-empty string.")

        resolved_max_tokens = max(1, int(max_new_tokens))
        resolved_min_tokens = (
            max(0, int(min_new_tokens)) if min_new_tokens is not None else resolved_max_tokens
        )
        if resolved_min_tokens > resolved_max_tokens:
            raise ValueError("min_new_tokens cannot exceed max_new_tokens.")

        generation_kwargs: Dict[str, Any] = {
            "max_new_tokens": resolved_max_tokens,
            "min_new_tokens": resolved_min_tokens,
            "do_sample": temperature > 0,
            "top_p": float(top_p),
        }
        if temperature > 0:
            generation_kwargs["temperature"] = float(temperature)
        if not stop_on_eos:
            generation_kwargs["eos_token_id"] = None

        generate(
            self.model, 
            self.tokenizer, 
            prompts, 
            128, 
            temperature, 
            top_p, 
            min_new_tokens, 
            max_new_tokens, 
            stop_on_eos
        )
        return {}

        encoded = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
        )
        encoded = {key: tensor.to(self.device) for key, tensor in encoded.items()}

        with self.lock, torch.inference_mode():
            output = self.model.generate(**encoded, **generation_kwargs)

        input_lengths = (encoded["attention_mask"].sum(dim=1)).tolist()
        results: list[Dict[str, Any]] = []
        for idx, sequence in enumerate(output):
            generated_tokens = sequence[input_lengths[idx] :]
            completion = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            results.append(
                {
                    "completion": completion,
                    "tokens_generated": generated_tokens.shape[-1],
                }
            )

        response: Dict[str, Any]
        if isinstance(prompt, str):
            response = results[0]
        else:
            response = {"results": results}

        response.update(
            {
                "model_id": MODEL_ID,
                "max_new_tokens": generation_kwargs["max_new_tokens"],
                "min_new_tokens": generation_kwargs["min_new_tokens"],
            }
        )
        return {
            **response,
        }


class MambaHTTPRequestHandler(BaseHTTPRequestHandler):
    """Simple JSON-over-HTTP interface for Mamba generation."""

    server_version = "MambaHTTP/0.1"
    protocol_version = "HTTP/1.1"

    def _json_response(self, payload: Dict[str, Any], status: int = 200) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:  # noqa: N802 (HTTP verb naming)
        if self.path == "/healthz":
            self._json_response({"status": "ok"})
            return
        self._json_response({"error": "Not found"}, status=404)

    def do_POST(self) -> None:  # noqa: N802 (HTTP verb naming)
        if self.path != "/generate":
            self._json_response({"error": "Not found"}, status=404)
            return

        content_length = self.headers.get("Content-Length")
        if not content_length:
            self._json_response({"error": "Missing Content-Length header"}, status=411)
            return

        try:
            length = int(content_length)
        except ValueError:
            self._json_response({"error": "Invalid Content-Length header"}, status=400)
            return

        body = self.rfile.read(length)
        try:
            payload = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            self._json_response({"error": "Request body must be valid JSON"}, status=400)
            return

        prompt = payload.get("prompt")
        prompts = payload.get("prompts")
        max_new_tokens = payload.get("max_new_tokens", 128)
        temperature = payload.get("temperature", 0.9)
        top_p = payload.get("top_p", 0.9)
        min_new_tokens = payload.get("min_new_tokens")
        stop_on_eos = payload.get("stop_on_eos", True)

        try:
            result = self.server.service.generate(  # type: ignore[attr-defined]
                prompts if prompts is not None else prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                min_new_tokens=min_new_tokens,
                stop_on_eos=bool(stop_on_eos),
            )
        except ValueError as value_error:
            LOGGER.error("Validation error: %s", value_error)
            self._json_response({"error": str(value_error)}, status=400)
            return
        except Exception as exc:  # pragma: no cover - defensive logging
            LOGGER.exception("Generation failed: %s", exc)
            self._json_response({"error": "Generation failed"}, status=500)
            return

        self._json_response(result, status=200)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003 (shadow builtins)
        LOGGER.info("%s - %s", self.address_string(), format % args)


class MambaHTTPServer(ThreadingHTTPServer):
    """HTTP server that exposes a Mamba inference service."""

    daemon_threads = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        RequestHandlerClass: Type[BaseHTTPRequestHandler],
        service: MambaService,
    ):
        super().__init__(server_address, RequestHandlerClass)
        self.service = service


def run_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    cache_dir: Optional[str] = None,
    device: Optional[str] = None,
) -> None:
    """Start an HTTP server that serves Mamba completions."""
    # model, tokenizer = load_model(cache_dir=cache_dir, device=device)
    
    model = server_factory("TP", 4)
    model.prepare()
    tokenizer = AutoTokenizer.from_pretrained("state-spaces/mamba-2.8b-hf")
    service = MambaService(model, tokenizer)
    server = MambaHTTPServer((host, port), MambaHTTPRequestHandler, service)
    LOGGER.info(
        "Serving Mamba (%s) on http://%s:%d",
        MODEL_ID,
        host,
        port,
        # service.device,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Received shutdown signal, closing server...")
    finally:
        server.server_close()


def main() -> None:
    """CLI entry point for launching the Mamba server."""
    parser = argparse.ArgumentParser(description="Serve Mamba via HTTP.")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Host/IP to bind.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port to bind.")
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Optional path for the Hugging Face cache.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device override (defaults to CUDA if available).",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Python logging level (e.g. INFO, DEBUG).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))
    run_server(
        host=args.host,
        port=args.port,
        cache_dir=args.cache_dir,
        device=args.device,
    )


if __name__ == "__main__":
    main()
