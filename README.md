# DrekAI OpenAI Wrapper

A modern, **async-first** Python wrapper for OpenAI-compatible LLM APIs with built-in **tool/function calling** support.

> **Works with OpenAI, Gemini (via proxy), and any OpenAI-compatible endpoint.**

---

## ✨ Features

- **Async-native** – built on `httpx` / `openai` async client
- **Tool use** – define Python functions as AI-callable tools with automatic sandbox parameter injection
- **Streaming** – stream responses token-by-token with a simple callback
- **Sandboxed parameters** – keep secrets invisible to the LLM while still passing them to tools
- **Multi-turn chats** – conversation history management
- **Image support** – send local files, URLs, or base64 images inline
- **Thinking / reasoning** – support for extended-thinking models with effort control
- **Gemini compatibility** – automatic tool-call shimming for Gemini models behind OpenAI proxies

---

## 📦 Installation

```bash
pip install drekai
```

Or install from source:

```bash
git clone https://github.com/drek124/drekai.git
cd drekai
pip install .
```

---

## 🚀 Quick Start

```python
import asyncio
from drekai import Model, Chatbot

# 1. Define a model endpoint
model = Model("gpt-4o", "https://api.example.com/v1", api_key="sk-...")

# 2. Create a chatbot
bot = Chatbot(
    name="Helper",
    system_prompt="You are a helpful assistant.",
    parent_model=model,
    temperature=0.7,
)

async def main():
    # One-shot generation
    response = await bot.generate_text("Hello!")
    print(response.choices[0].message.content)

    # Multi-turn chat
    chat = bot.start_chat()
    r1 = await chat.generate_reply("What's the weather in Tokyo?")
    print(r1.choices[0].message.content)
    r2 = await chat.generate_reply("And in London?") # Context retained
    print(r2.choices[0].message.content)

asyncio.run(main())
```

---

## 🛠️ Tool Use

```python
from drekai import Model, Chatbot
from drekai.tools import Tool

model = Model("gpt-4o", "https://api.example.com/v1", api_key="sk-...")
bot = Chatbot("Assistant", "You are a helpful assistant.", model)

async def get_weather(city: str):
    """Get the current weather for a city."""
    # In a real app, call a weather API here
    return f"The weather in {city} is sunny, 25°C."

tools = [
    Tool(
        name="fetch_weather", # Overwrite function name if needed
        callback=get_weather, 
    )
]

async def main():
    chat = bot.start_chat()
    response = await chat.generate_reply(
        "What's the weather in Paris?",
        tools=tools,
    )
    print(response.choices[0].message.content)

asyncio.run(main())
```

### Sandboxed Parameters

Keep secrets like user IDs invisible to the LLM:

```python
async def get_friends(user: User | SandboxParam, limit: int = 50) -> str:
    """Fetch the user's friends list."""
    return str(user.get_friends(limit=limit))

tools = [
    Tool(
        callback=get_friends, # All info about the function name, description & parameters will be taken from the callback.
    )
]

await chat.generate_reply(
    "Who are my friends?",
    tools=tools,
    sandbox_params={"user": current_user},  # injected at call time
)
```

---

## 🖼️ Images

```python
from drekai.messaging import Image

# Local file
await chat.generate_reply(
    "Describe this image.",
    items=[Image("/path/to/photo.jpg")],
)

# URL
await chat.generate_reply(
    "Describe this image.",
    items=[Image("https://example.com/photo.jpg")],
)

# Base64
await chat.generate_reply(
    "Describe this image.",
    items=[Image(base64_data, b64=True)],
)
```

---

## 📖 API Reference

### `Model(model_id, base_url, *, api_key)`
Root model representing an API endpoint.

### `Chatbot(name, system_prompt, parent_model, *, api_key, temperature, thinking, reasoning_effort)`
A named chatbot built on a model.

### `Chat`
Created via `chatbot.start_chat()`. Manages conversation history.

| Method | Description |
|---|---|
| `generate_reply(...)` | Generate the next response |
| `add_message_to_context(content, role)` | Manually add a message |
| `clear()` | Reset history (keeps system prompt) |
| `delete_first_message(role)` | Remove first message with given role |
| `stop_live_generation()` | Stop an active stream mid-generation |

#### Tool progress callbacks
Long agentic tasks run several model turns ("batches") before the final reply. To follow them live, pass:

- `batch_callback(content, tool_calls)` – called when a turn requests tool calls, with that turn's text (may be `None`), before the tools run.
- `tool_callback(tool, args, result, error)` – called after each tool runs; `args` holds only the model's arguments, `error` is the exception the tool raised (or `None` if it returned normally).

```python
async def on_batch(content, tool_calls):
    if content:
        print(content)

async def on_tool(tool, args, result, error):
    print(f"- {'failed' if error else 'used'} {tool.name}")

r = await chat.generate_reply("Set up the server", tools=tools,
                              batch_callback=on_batch, tool_callback=on_tool)
```

#### Tool errors
- Raise `ToolError("message")` in a tool for an expected failure (bad input, missing permission, not found...). The model gets `ERROR: message` (even with `show_tool_error_type=False`), no traceback is logged, and `tool_callback` receives it as `error`.
- Any other exception is logged with its traceback; the model gets `ERROR: <exception>`, or `TOOL ERROR` with `show_tool_error_type=False`.
- Raise `SilentToolException` to end the reply without sending the model anything; it's re-raised from `generate_reply`.
- If the model sends arguments that aren't one valid JSON object, the tool doesn't run: the model gets an `ERROR:` asking it to retry, `tool_callback` gets a `ToolError`, and the call's arguments are swapped for `{}` in the history. A call to a tool that doesn't exist gets an `ERROR:` too (no `tool_callback`).

```python
from drekai.tools import ToolError

async def kick_member(member_id: int):
    """Kick a member"""
    if member_id not in members:
        raise ToolError("member not found")
    ...
```

### `ChatSettings(max_tokens, show_tool_error_type, extra_body)`
Per-chat configuration. `extra_body` adds provider-specific fields to the request (e.g. `{"prompt_cache_key": "..."}`).

### `Tool(name, description, callback)`
An AI-callable function.

### `MessageItem` / `Image`
Chat message attachments.




## 📄 License

MIT License. See [LICENSE](LICENSE) for details.
