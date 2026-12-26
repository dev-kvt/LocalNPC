import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
from threading import Lock
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.config import GPTconfig as GPTConfig
from src.model import GPT
from src.tokenizer import BPETokenizer


PROJECT_DIR = Path(__file__).resolve().parent.parent
MAX_PROMPT_LENGTH = 4096
MAX_NEW_TOKENS = 512


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TextGenerator:
    def __init__(self, checkpoint_path: Path):
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        self.device = get_device()
        with torch.serialization.safe_globals([GPTConfig]):
            checkpoint = torch.load(
                checkpoint_path, map_location=self.device, weights_only=True
            )

        if "tokenizer" in checkpoint:
            self.tokenizer = BPETokenizer.from_dict(checkpoint["tokenizer"])
        elif "stoi" in checkpoint and "itos" in checkpoint:
            raise ValueError(
                f"Legacy character-level checkpoint detected ({checkpoint_path}). "
                "Retrain with `train.py` to produce a BPE + RMSNorm checkpoint."
            )
        else:
            raise ValueError(
                f"Checkpoint is missing tokenizer metadata: {checkpoint_path}"
            )

        self.model = GPT(checkpoint["cfg"]).to(self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()
        self.generation_lock = Lock()

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        repetition_penalty: float = 1.0,
        stop_token: str | None = "<|end|>",
    ) -> str:
        tokens = self.tokenizer.encode(prompt)
        if not tokens:
            tokens = self.tokenizer.encode("\n")

        stop_id = (
            self.tokenizer.token_to_id(stop_token)
            if stop_token and hasattr(self.tokenizer, "token_to_id")
            else None
        )

        idx = torch.tensor([tokens], dtype=torch.long, device=self.device)
        context = idx[:, -self.model.cfg.context_len :]
        generated: list[int] = []
        with self.generation_lock:
            logits, _, past_key_values = self.model(context, use_cache=True)
            for step in range(max_new_tokens):
                next_logits = logits[:, -1, :].clone()
                if repetition_penalty != 1.0 and generated:
                    for seen_id in set(generated):
                        score = next_logits[0, seen_id]
                        next_logits[0, seen_id] = (
                            score / repetition_penalty
                            if score > 0
                            else score * repetition_penalty
                        )

                next_logits = next_logits / temperature
                if top_k:
                    values, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                    next_logits[next_logits < values[:, [-1]]] = float("-inf")
                probabilities = torch.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)
                token_id = next_token.item()
                if stop_id is not None and token_id == stop_id:
                    break
                generated.append(token_id)

                if step + 1 == max_new_tokens:
                    continue

                context = torch.cat((context, next_token), dim=1)
                if context.size(1) <= self.model.cfg.context_len:
                    logits, _, past_key_values = self.model(
                        next_token,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                else:
                    context = context[:, -self.model.cfg.context_len :]
                    logits, _, past_key_values = self.model(context, use_cache=True)

        return self.tokenizer.decode(generated)


def create_handler(generator: TextGenerator):
    class GenerationHandler(BaseHTTPRequestHandler):
        def send_json(self, status: int, data: dict):
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/api/health":
                self.send_json(
                    200,
                    {
                        "ready": True,
                        "device": str(generator.device),
                        "vocabulary_size": generator.tokenizer.vocab_size,
                        "context_length": generator.model.cfg.context_len,
                        "tokenizer_type": "bpe",
                    },
                )
                return

            if path == "/":
                page = (PROJECT_DIR / "web" / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
                return

            self.send_json(404, {"error": "Not found"})

        def do_POST(self):
            if urlparse(self.path).path != "/api/generate":
                self.send_json(404, {"error": "Not found"})
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self.send_json(400, {"error": "Invalid Content-Length"})
                return
            if content_length <= 0 or content_length > 16_384:
                self.send_json(400, {"error": "Request body must be between 1 and 16384 bytes"})
                return

            try:
                payload = json.loads(self.rfile.read(content_length))
            except (json.JSONDecodeError, UnicodeDecodeError):
                self.send_json(400, {"error": "Request body must be valid JSON"})
                return
            if not isinstance(payload, dict):
                self.send_json(400, {"error": "Request body must be a JSON object"})
                return

            prompt = payload.get("prompt", "")
            max_new_tokens = payload.get("max_new_tokens", 160)
            temperature = payload.get("temperature", 0.8)
            top_k = payload.get("top_k", 40)
            repetition_penalty = payload.get("repetition_penalty", 1.0)
            stop_token = payload.get("stop_token", "<|end|>")

            if not isinstance(prompt, str) or len(prompt) > MAX_PROMPT_LENGTH:
                self.send_json(
                    400, {"error": f"Prompt must be a string of at most {MAX_PROMPT_LENGTH} characters"}
                )
                return
            if (
                isinstance(max_new_tokens, bool)
                or not isinstance(max_new_tokens, int)
                or not 1 <= max_new_tokens <= MAX_NEW_TOKENS
            ):
                self.send_json(
                    400, {"error": f"max_new_tokens must be an integer from 1 to {MAX_NEW_TOKENS}"}
                )
                return
            if (
                isinstance(temperature, bool)
                or not isinstance(temperature, (int, float))
                or not 0.1 <= temperature <= 2.0
            ):
                self.send_json(400, {"error": "temperature must be a number from 0.1 to 2.0"})
                return
            if (
                isinstance(top_k, bool)
                or not isinstance(top_k, int)
                or not 0 <= top_k <= generator.tokenizer.vocab_size
            ):
                self.send_json(
                    400, {"error": f"top_k must be an integer from 0 to {generator.tokenizer.vocab_size}"}
                )
                return
            if (
                isinstance(repetition_penalty, bool)
                or not isinstance(repetition_penalty, (int, float))
                or not 1.0 <= repetition_penalty <= 2.5
            ):
                self.send_json(
                    400, {"error": "repetition_penalty must be a number from 1.0 to 2.5"}
                )
                return
            if stop_token is not None and not isinstance(stop_token, str):
                self.send_json(400, {"error": "stop_token must be a string or null"})
                return

            try:
                completion = generator.generate(
                    prompt,
                    max_new_tokens,
                    float(temperature),
                    top_k,
                    repetition_penalty=float(repetition_penalty),
                    stop_token=stop_token,
                )
            except ValueError as error:
                self.send_json(400, {"error": str(error)})
                return
            self.send_json(200, {"completion": completion})

        def log_message(self, format: str, *args):
            print(f"{self.address_string()} - {format % args}")

    return GenerationHandler


def main():
    parser = argparse.ArgumentParser(description="Generate text with the trained BPE GPT.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_DIR / "ckpt.pt",
        help="Path to the trained checkpoint (default: ckpt.pt)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Interface to bind (default: localhost)")
    parser.add_argument("--port", type=int, default=8000, help="Port to serve on (default: 8000)")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    generator = TextGenerator(args.checkpoint)
    server = ThreadingHTTPServer((args.host, args.port), create_handler(generator))
    print(f"Model loaded on {generator.device}; open http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
