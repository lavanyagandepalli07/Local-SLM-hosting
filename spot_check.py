
import asyncio
import aiohttp
import json

# --- CONFIGURATION ---
# Installed Qwen 2.5 model variants
MODELS = ["qwen2.5:3b", "qwen2.5:1.5b", "qwen2.5:0.5b"]
PROMPTS = [
    "Explain the difference between a CPU and a GPU in 3 sentences.",
    "Write a Python function to sort a list of integers using bubble sort.",
    "What are the pros and cons of 4-bit quantization?"
]
# ---------------------
async def get_answer(session, model, prompt):
    url = "http://localhost:11434/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 200,
        "stream": False
    }
    try:
        async with session.post(url, json=payload) as response:
            data = await response.json()
            return data['choices'][0]['message']['content']
    except Exception as e:
        return f"Error: {e}"

async def main():
    async with aiohttp.ClientSession() as session:
        for prompt in PROMPTS:
            print(f"\n{'='*60}")
            print(f"PROMPT: {prompt}")
            print(f"{'='*60}")
            
            for model in MODELS:
                print(f"\n--- Model: {model} ---")
                answer = await get_answer(session, model, prompt)
                print(answer)
                print("-" * 30)

if __name__ == "__main__":
    asyncio.run(main())