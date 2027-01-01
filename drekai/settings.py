class ChatSettings:
    def __init__(self, *, max_tokens: int = None, show_tool_error_type: bool = True, extra_body: dict = None):
        """## DrekAI Chat Settings
        ### Parameters
        - max_tokens: The maximum input + output completion tokens allowed per response
        - show_tool_error_type: Shows the LLM the exception that occured during the tool's execution; if `False`, the LLM recieves "TOOL ERROR". If `True`, the LLM recieves the exception message (Not traceback).
        - extra_body: Extra fields for the request's body, for what only some providers have (e.g. `{'prompt_cache_key': '...'}`)"""
        self.max_tokens = max_tokens
        self.show_tool_error_type = show_tool_error_type
        self.extra_body = extra_body
