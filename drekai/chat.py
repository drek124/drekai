import asyncio
import inspect
import random
import string
import json
import traceback
import logging
from .tools import Tool, SilentToolException, ToolError
from .messaging import MessageItem
from .settings import ChatSettings
from openai import HttpxBinaryResponseContent
DEFAULT_OPTIONS = ChatSettings()

class Chat:
    def __init__(self, model, options: ChatSettings = None):
        self.model = model
        self.messages: list = [{
                    "role": "system",
                    "content": model.system_prompt
                }]
        self.total_tokens: int = 0
        # The same usage split up, since each part has its own price. `input_tokens` includes `cached_tokens`
        self.input_tokens: int = 0
        self.cached_tokens: int = 0
        self.output_tokens: int = 0
        self.options: ChatSettings = options or DEFAULT_OPTIONS
        self._stop_event: asyncio.Event | None = None
        self.id: str = (self.model.id + '-' + ''.join(random.choice(string.ascii_lowercase) for _ in range(15))).upper()



    def add_message_to_context(self, content: str, role: str = 'user', extra_data: dict = {}):
        """Adds a message to the messages context."""
        self.messages.append({
            "role": role,
            "content": str(content)
        } | extra_data)

    def _count_usage(self, usage):
        """Adds one request's usage to the chat's counters."""
        details = getattr(usage, 'prompt_tokens_details', None)
        # DeepSeek reports cache hits in its own field, the rest use OpenAI's
        cached = getattr(details, 'cached_tokens', None) or getattr(usage, 'prompt_cache_hit_tokens', None) or 0
        self.total_tokens += usage.total_tokens
        self.input_tokens += usage.prompt_tokens or 0
        self.cached_tokens += cached
        self.output_tokens += usage.completion_tokens or 0

    async def generate_reply(
            self, prompt: str = None, prompt_role: str = 'user', *, thinking_callback = None,
            tools: list[Tool] = None, sandbox_params = {}, stream_callback = None, options: ChatSettings = None,
            items: list[MessageItem] = [], batch_callback = None, tool_callback = None,
    ) -> HttpxBinaryResponseContent:
        """## Response Generation
        ### Parameters
        - prompt: Add a prompt before generating
        - prompt_role: The role of the prompt; such as `'user'`, `'system'` & `'assistant'`
        - thinking_callback: The `async callback(thought: str)`; executed when a tool is called
        - tools: The list of available tools
        - sandbox_params: The sandboxed parameters that are invisible to the model; if a tool call from this request requires a certain sandboxed parameter, it will be fetched from here. (e.g. `{'user_id': user.id}`)
        - stream_callback: `async callback(chunk: str)`; sets `stream` to `True`
        - items: The list of chat items to insert in the message (e.g. images)
        - options: The overwrite of the chat settings
        - batch_callback: `async callback(content: str | None, tool_calls: list)`; executed when the model finishes a turn that requests tool calls, before the tools run. The final turn isn't passed here, it's returned.
        - tool_callback: `async callback(tool: Tool, args: dict, result, error: Exception | None)`; executed after each tool call. `args` only holds the model's arguments (no sandboxed parameters); `error` is the exception the tool raised, or `None` if it returned normally

        A tool raising `SilentToolException` stops the reply: nothing is sent back to the model, the batch's remaining tool calls don't run, and the exception is re-raised from here.
        A tool raising `ToolError` sends `"ERROR: <message>"` to the model without logging a traceback (meant for expected failures).
        """
        
        contents = [] + [item.value for item in items]
        if prompt:
            contents.append({"type": "text", "text": str(prompt)})

        if contents:
            self.messages.append({
            "role": prompt_role,
            "content": contents
        })

        params = {}

        if not options:
            options = self.options
        
        if options.max_tokens:
            params['max_tokens'] = options.max_tokens

        if tools:
            params['tools'] = [tool.raw for tool in tools]

        # Only ever one of `thinking` and `reasoning_effort`: some APIs (e.g. Fireworks) refuse a request with both
        extra_body = dict(options.extra_body or {})
        if self.model.thinking:
            params['reasoning_effort'] = self.model.reasoning_effort
        elif 'deepseek.com' in self.model.parent_model.base_url:
            extra_body['thinking'] = {"type": "disabled"}  # DeepSeek's own API has its own switch
        else:
            params['reasoning_effort'] = 'none'

        if extra_body:
            params['extra_body'] = extra_body

        stream = True if stream_callback else False
        cut_off = False  # The reply hit max_tokens
        

        r = await self.model.client.chat.completions.create(
        model=self.model.parent_model.id,
        messages=self.messages,
        stream=stream,
        temperature=self.model.temperature, 
        **params
    )

        if stream_callback:
            full_content = ""
            reasoning_content = ""
            tool_calls_dict = {}
            self._stop_event = asyncio.Event()
            async for chunk in r:
                if self._stop_event.is_set():
                    await r.close()
                    full_content += '\n[GENERATION_STOPPED]'
                    assistant_msg = {"role": "assistant", "content": full_content}
                    self.messages.append(assistant_msg)
                    return assistant_msg
                # Track token usage if included in stream
                if chunk.usage:
                    self._count_usage(chunk.usage)

                if not chunk.choices:
                    continue

                delta = chunk.choices[0].delta

                # 1. Accumulate text content & stream it
                if delta.content:
                    full_content += delta.content
                    await stream_callback(delta.content)

                if hasattr(delta, 'reasoning_content') and delta.reasoning_content:
                    reasoning_content += delta.reasoning_content
                    if thinking_callback:
                        await thinking_callback(delta.reasoning_content)

                # 3. Assemble streamed tool calls
                if delta.tool_calls:
                    for tc in delta.tool_calls:
                        idx = tc.index
                        if idx not in tool_calls_dict:
                            tool_calls_dict[idx] = tc
                        else:
                            # Concatenate incoming argument chunks
                            if tc.function and tc.function.arguments:
                                tool_calls_dict[idx].function.arguments += tc.function.arguments

            # Convert assembled tool calls to list
            tool_calls = list(tool_calls_dict.values()) if tool_calls_dict else None
            text_response = full_content

            # Append assembled message to history
            assistant_msg = {"role": "assistant", "content": full_content or None}
            if tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments
                        }
                    }
                    for tc in tool_calls
                ]
            self.messages.append(assistant_msg)

        else:
            # Non-streaming path
            self.messages.append(r.choices[0].message)
            self._count_usage(r.usage)
            text_response = r.choices[0].message.content
            tool_calls = r.choices[0].message.tool_calls
            reasoning_content = getattr(r.choices[0].message, 'reasoning_content', None)
            cut_off = getattr(r.choices[0], 'finish_reason', None) == 'length'


        

        # Tool Execution Phase
        if tool_calls:
            # Before anything can stop the reply (a callback, a silent tool), so the history never keeps broken arguments
            parsed_args = [self._parse_tool_args(tc) for tc in tool_calls]

            if batch_callback:
                await batch_callback(text_response, tool_calls)


            if getattr(self.model.parent_model, 'tool_compatability', None) == 'gemini':
                # Convert Pydantic SDK object to dict if non-streaming
                if not isinstance(self.messages[-1], dict) and hasattr(self.messages[-1], "model_dump"):
                    self.messages[-1] = self.messages[-1].model_dump()

                last_msg = self.messages[-1]

                if isinstance(last_msg, dict) and "tool_calls" in last_msg:
                    for tc in last_msg["tool_calls"]:
                        # 1. Attach directly to tool call dict
                        tc["thought_signature"] = "skip_thought_signature_validator"
                        
                        # 2. Attach to provider_specific_fields / extra_content (OpenAI proxy target)
                        tc["extra_content"] = {"google": {"thought_signature": "skip_thought_signature_validator"}}

            for ii, tc in enumerate(tool_calls, start=1):
                tool = None
                sandbox_params['_tc_index'] = ii # Add tool call index incase a tool needs it
                sandbox_params['_tc_id'] = tc.id # ^ Same thing for tool call ID B)
                for t in tools:
                    if t.name == tc.function.name:
                        tool = t
                        break

                if reasoning_content and thinking_callback:
                    await thinking_callback(reasoning_content)
                tool_error = None
                model_args, args_error = parsed_args[ii - 1]
                if args_error:
                    # Broken arguments (e.g. two objects glued together): the tool doesn't run, and the model gets told
                    # so it can retry, instead of the whole reply crashing
                    tool_error = ToolError(f"your arguments for {tc.function.name} weren't valid JSON ({args_error}), so it didn't run; call it again with one valid JSON object"
                                           + (". Your reply hit the length limit, so make it shorter or split it over several calls" if cut_off else ''))

                if tool is None:
                    logging.warning(f"Model called an unknown tool {tc.function.name!r} ({tc.id})")
                    tool_response = f"ERROR: there's no tool named {tc.function.name}"
                elif tool_error:
                    tool_response = f"ERROR: {tool_error}"
                else:
                    args = dict(model_args)
                    for sp in tool.sandbox_params:
                        args[sp] = sandbox_params[sp]
                    try:
                        try:
                            inspect.signature(tool.callback).bind(**args)
                        except TypeError as e:
                            # The model left out a required argument or made one up: tell it which, so it can retry
                            logging.warning(f"Tool call {tc.function.name!r} ({tc.id}) has wrong arguments: {e}")
                            raise ToolError(f"wrong arguments for {tc.function.name}: {e}; it didn't run, call it again with the right arguments") from e
                        tool_response = await tool.callback(**args)

                    except SilentToolException:
                        raise # Nothing goes back to the model; the caller handles it

                    except ToolError as e:
                        # Expected failure: its message is meant for the model, and there's no traceback worth logging
                        tool_error = e
                        tool_response = f"ERROR: {e}"

                    except Exception as e:
                        tool_error = e
                        tb = traceback.format_exc()
                        tool_response = f"ERROR: {e}" if options.show_tool_error_type else "TOOL ERROR"
                        logging.error(tb)

                if tool_callback and tool is not None:
                    await tool_callback(tool, model_args, tool_response, tool_error)

                last_tool = (ii == len(tool_calls))
                response = await self._tool_response(
                    tc.id,
                    tool_response,
                    stream_callback=stream_callback,
                    generate_response=last_tool,
                    sandbox_params=sandbox_params,
                    tools=tools,
                    thinking_callback=thinking_callback,
                    options=options,
                    batch_callback=batch_callback,
                    tool_callback=tool_callback
                )

                if not last_tool:
                    continue

            return response
            

        return r


    async def stop_live_generation(self):
        "Stops the live generation"
        self._stop_event.set()
    
    def clear(self):
        """Wipes the chat; the system prompt doesn't get removed."""
        self.messages = []
        if self.model.system_prompt:
                self.messages.append({
                    "role": "system",
                    "content": self.model.system_prompt
                })

    def delete_first_message(self, role: str):
        """Deletes the first message in the context with the targeted role. System prompt cannot be deleted."""
        for msg in self.messages:
            if msg == self.messages[0]: continue
            if msg['role'] != role: continue
            self.messages.remove(msg)
            break

    def _parse_tool_args(self, tc) -> tuple[dict, ValueError | None]:
        """Returns a tool call's `(arguments, error)`. Arguments that aren't a JSON object get blanked in the history.
        Missing ones (`''` or `None`, e.g. for a tool without parameters) count as `{}`, with no error."""
        raw = tc.function.arguments
        if not raw:
            self._blank_tool_args(tc.id)
            return {}, None
        try:
            args = json.loads(raw)
            if not isinstance(args, dict):
                raise ValueError(f"expected a JSON object, got {type(args).__name__}")
            return args, None
        except ValueError as e:  # JSONDecodeError is a ValueError
            logging.warning(f"Tool call {tc.function.name!r} ({tc.id}) has invalid arguments: {e}; raw: {raw[:2000]}")
            self._blank_tool_args(tc.id)
            return {}, e

    def _blank_tool_args(self, call_id: str):
        """Swaps a tool call's missing or unparseable arguments for `{}` in the history, so APIs that validate the
        history's tool call arguments (e.g. Fireworks) don't reject every later request."""
        for m in reversed(self.messages):
            calls = m.get('tool_calls') if isinstance(m, dict) else getattr(m, 'tool_calls', None)
            for c in calls or []:
                if (c.get('id') if isinstance(c, dict) else c.id) != call_id:
                    continue
                if isinstance(c, dict):
                    c['function']['arguments'] = '{}'
                else:
                    c.function.arguments = '{}'
                return

    async def _tool_response(self, call_id: str, content, *, stream_callback, generate_response: bool = True, sandbox_params: dict = {}, tools = [],
                            thinking_callback = None, options: ChatSettings = None, batch_callback = None, tool_callback = None):
        self.messages.append({'role': 'tool', 'tool_call_id': call_id, 'content': str(content)})
        if not generate_response: return
        response = await self.generate_reply(
            tools=tools, sandbox_params=sandbox_params, stream_callback=stream_callback,
            thinking_callback=thinking_callback, options=options,
            batch_callback=batch_callback, tool_callback=tool_callback
        )
        return response
