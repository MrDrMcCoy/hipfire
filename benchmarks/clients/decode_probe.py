#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Kaden Schutt
# hipfire — see LICENSE and NOTICE in the project root.
"""Measure one greedy decode run against the hipfire serve route.

The prompt is built by repeating a committed benchmark prompt to a target byte
length, so the exact bytes (and their md5) travel with every number. The client
prints prompt tokens, time to first content token, and the content decode rate;
thinking is disabled so the token budget is spent on content, not reasoning.
"""

import argparse
import hashlib
import json
import sys
import time
import urllib.request


def build_prompt(source: str, target_bytes: int) -> str:
    chunk = open(source, encoding="utf-8").read()
    parts = []
    total = 0
    index = 0

    while total < target_bytes:
        part = f"[excerpt {index}]\n{chunk}"
        parts.append(part)
        total += len(part.encode())
        index += 1

    return "".join(parts)[:target_bytes]


def decode(port: int, prompt: str, max_tokens: int) -> dict:
    body = {
        "model": "qwen3.8:flash-next",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )

    start = time.monotonic()
    first = None
    content = []
    usage = {}
    finish = None

    with urllib.request.urlopen(request, timeout=7200) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                event = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]
            for choice in event.get("choices") or []:
                text = (choice.get("delta") or {}).get("content")
                if text:
                    if first is None:
                        first = time.monotonic()
                    content.append(text)
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
    end = time.monotonic()

    text = "".join(content)
    decode_seconds = max(end - (first or end), 1e-9)
    output_tokens = usage.get("completion_tokens") or len(content)

    return {
        "prompt_md5": hashlib.md5(prompt.encode()).hexdigest(),
        "prompt_bytes": len(prompt.encode()),
        "prompt_tokens": usage.get("prompt_tokens"),
        "output_tokens": output_tokens,
        "time_to_first_token_s": round((first or end) - start, 3),
        "wall_s": round(end - start, 3),
        "decode_tok_s": round(output_tokens / decode_seconds, 2),
        "finish_reason": finish,
        "content_head": text[:120],
        "content_tail": text[-60:],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-source", default="benchmarks/prompts/bare_factual.txt")
    parser.add_argument("--prompt-bytes", type=int, default=86000)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--port", type=int, default=11435)
    parser.add_argument("--label", default="")
    args = parser.parse_args()

    prompt = build_prompt(args.prompt_source, args.prompt_bytes)
    result = decode(args.port, prompt, args.max_tokens)
    result["label"] = args.label
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
