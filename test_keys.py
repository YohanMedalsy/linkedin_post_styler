import os
import sys
from dotenv import load_dotenv
import asyncio

# Load .env from current directory
load_dotenv()

async def test_keys():
    print("Testing API Keys...")
    
    # 1. Check Anthropic
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if not anthropic_key:
        print("❌ ANTHROPIC_API_KEY not found in environment")
    else:
        print(f"✅ ANTHROPIC_API_KEY found (length: {len(anthropic_key)})")
        try:
            from langchain_anthropic import ChatAnthropic
            # Initialize with minimal params to test auth
            llm = ChatAnthropic(model="claude-3-haiku-20240307", api_key=anthropic_key)
            print("   Attempting Anthropic API call...")
            resp = await llm.ainvoke("Hello")
            print(f"   ✅ Anthropic API call successful: {resp.content}")
        except Exception as e:
            print(f"   ❌ Anthropic API call failed: {e}")

    print("-" * 30)

    # 2. Check OpenAI
    openai_key = os.getenv("OPENAI_API_KEY")
    if not openai_key:
        print("❌ OPENAI_API_KEY not found in environment")
    else:
        print(f"✅ OPENAI_API_KEY found (length: {len(openai_key)})")
        try:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(model="gpt-3.5-turbo", api_key=openai_key)
            print("   Attempting OpenAI API call...")
            resp = await llm.ainvoke("Hello")
            print(f"   ✅ OpenAI API call successful: {resp.content}")
        except Exception as e:
            print(f"   ❌ OpenAI API call failed: {e}")

if __name__ == "__main__":
    asyncio.run(test_keys())
