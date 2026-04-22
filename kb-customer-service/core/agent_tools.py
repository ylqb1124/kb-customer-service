# /core/agent_tools.py

from langchain_core.tools import tool
from core.rag_summize import RagSummarize


rag = RagSummarize()

@tool(description="基于rag的文本总结工具，输入为文本，输出为总结结果")
def rag_summarize_tool(query: str) -> str:
    return rag.rag_summarize(query)