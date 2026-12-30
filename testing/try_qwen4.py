#!/usr/bin/env python3
"""try_qwen4.py [PORT] [LONG]: a few questions with known answers for the server of serve_qwen4.sh; exits 1 if one is wrong.

LONG adds a prompt of about that many tokens with a code hidden at its start. Standard library only.
"""

import json
import sys
import time
import urllib.error
import urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
LONG = int(sys.argv[2]) if len(sys.argv) > 2 else 0
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather of a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


def ask(name, content, expected, **options):
    """Send one chat request, print its answer, tokens and seconds, and say whether `expected` is in the answer."""
    body = {"model": "qwen4", "temperature": 0, "messages": [{"role": "user", "content": content}], **options}
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    start = time.time()
    try:
        reply = json.loads(urllib.request.urlopen(request, timeout=5400).read())
    except urllib.error.HTTPError as error:
        print(f"WRONG {name}: HTTP {error.code} {error.read().decode()[:300]}", flush=True)
        return False
    message, usage = reply["choices"][0]["message"], reply["usage"]
    # A tool call may come with a sentence before it.
    calls = [json.dumps(call["function"]) for call in message.get("tool_calls") or []]
    answer = " ".join([(message.get("content") or "").strip(), *calls]).strip()
    right = expected in answer
    print(
        f"{'ok   ' if right else 'WRONG'} {name}: {answer[:150]!r}, {usage['prompt_tokens']} + "
        f"{usage['completion_tokens']} tokens, {time.time() - start:.1f} s",
        flush=True,
    )
    return right


def main():
    direct = {"chat_template_kwargs": {"enable_thinking": False}}
    results = [
        ask("with thinking", "What is 17 * 23? Answer with the number only.", "391", max_tokens=2000),
        ask("without thinking", "What is the capital of Portugal? One word.", "Lisbon", max_tokens=50, **direct),
        ask("tool call", "What is the weather in Lisbon?", '"name": "get_weather"', max_tokens=2000, tools=[WEATHER]),
    ]
    if LONG:
        # One line is about 20 tokens; the reply's token count says exactly how long the prompt was.
        lines = "\n".join(f"Log entry {i}: the lamp was lit at dusk and nothing unusual was seen." for i in range(LONG // 20))
        prompt = f"The secret code of the lighthouse is 48213.\n\n{lines}\n\nWhat is the secret code of the lighthouse?"
        results.append(ask("long prompt", prompt, "48213", max_tokens=50, **direct))
    sys.exit(not all(results))


if __name__ == "__main__":
    main()
