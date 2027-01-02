import asyncio
import json
from datetime import datetime, timezone

import aiohttp


OLLAMA_URL = "http://localhost:11434"
MODEL_PAIRS = [
    {"model_label": "Qwen2.5 0.5B", "Q4_K_M": "qwen2.5:0.5b", "Q8_0": "qwen2.5:0.5b-instruct-q8_0"},
    {"model_label": "Qwen2.5 1.5B", "Q4_K_M": "qwen2.5:1.5b", "Q8_0": "qwen2.5:1.5b-instruct-q8_0"},
    {"model_label": "Qwen2.5 3B", "Q4_K_M": "qwen2.5:3b", "Q8_0": "qwen2.5:3b-instruct-q8_0"},
]

PROMPTS = [
    ("Arithmetic", "A shop has 17 boxes with 24 pencils in each box. It sells 135 pencils. How many remain? Show the calculation."),
    ("Instruction following", "Give exactly three numbered steps for safely restarting a local web server. Each step must be one sentence. Add no introduction or conclusion."),
    ("Code", "Write a Python function returning the second-largest distinct integer in a list. Explain its result for [4, 1, 4, 3]. Handle fewer than two distinct values."),
    ("Factual recall", "In two sentences, explain the difference between RAM and disk storage, and give one example of each being used by a running program."),
]


async def ask(session, name, prompt):
    payload = {
        "model": name,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "keep_alive": "10m",
        # Leave enough room for complete arithmetic and code answers.
        "options": {"num_predict": 350},
    }
    try:
        async with session.post(f"{OLLAMA_URL}/api/chat", json=payload) as response:
            response.raise_for_status()
            data = await response.json()
            return data.get("message", {}).get("content", ""), ""
    except Exception as exc:
        return "", str(exc)


async def main():
    output = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "results": []}
    timeout = aiohttp.ClientTimeout(total=900)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for pair in MODEL_PAIRS:
            for prompt_name, prompt in PROMPTS:
                for quant in ("Q4_K_M", "Q8_0"):
                    model = pair[quant]
                    answer, error = await ask(session, model, prompt)
                    output["results"].append({
                        "model_label": pair["model_label"],
                        "quantization": quant,
                        "ollama_name": model,
                        "prompt_name": prompt_name,
                        "prompt": prompt,
                        "answer": answer,
                        "error": error,
                        "notes": "",
                    })
                    print(f"\n{pair['model_label']} {quant} | {prompt_name}\n{answer or error}")

    with open("spot_check_results.json", "w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)
    print("\nSaved spot_check_results.json. Fill in the notes after comparing answers.")


if __name__ == "__main__":
    asyncio.run(main())
