"""Send one request to a model without the retry wrapper and print the full error.

    python diag.py "claude-opus-4-5-20251101" anthropic
    python diag.py "qwen/qwen3-8b:free"

Useful because tenacity wraps provider errors in RetryError, which hides the message.
"""
import asyncio, os, sys
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()
model = sys.argv[1] if len(sys.argv) > 1 else "z-ai/glm-5.2:free"
provider = sys.argv[2] if len(sys.argv) > 2 else "openrouter"


async def main() -> None:
    if provider == "anthropic":
        client = AsyncOpenAI(base_url="https://api.anthropic.com/v1/",
                             api_key=os.getenv("ANTHROPIC_API_KEY"))
    else:
        client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1",
                             api_key=os.getenv("OPENROUTER_API_KEY"))
    print(f"model requested: {model}   provider: {provider}")
    try:
        r = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with the single word OK."}],
            max_tokens=20,
        )
        print("SUCCESS")
        print("  served by :", getattr(r, "model", "?"))
        print("  provider  :", getattr(r, "provider", "?"))
        print("  content   :", r.choices[0].message.content)
    except Exception as e:
        print("FAILED")
        print("  type   :", type(e).__name__)
        print("  status :", getattr(e, "status_code", "?"))
        print("  message:", str(e)[:900])
        body = getattr(e, "body", None)
        if body:
            print("  body   :", str(body)[:900])


asyncio.run(main())
