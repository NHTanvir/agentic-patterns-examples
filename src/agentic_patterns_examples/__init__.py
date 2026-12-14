"""Twelve agentic AI patterns in plain Python, no framework."""

from .llm import LLM, CallCounter, FnLLM, OpenAICompatible, ScriptedLLM
from .tools import Tool, calculator, read_file_tool

__version__ = "0.1.0"

__all__ = [
    "LLM",
    "CallCounter",
    "FnLLM",
    "OpenAICompatible",
    "ScriptedLLM",
    "Tool",
    "calculator",
    "read_file_tool",
]
