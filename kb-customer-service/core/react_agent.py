# /core/react_agent.py

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import json
import logging

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from agent_tools import rag_summarize_tool
from config.config_loader import loader

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_prompt():
    """加载系统提示词"""
    try:
        with open(loader.get("system_prompt"), "r", encoding="utf-8") as f:
            prompt_text = f.read()
        logger.info(f"✅ 提示词模板加载成功")
        return prompt_text
    except Exception as e:
        logger.error(f"❌ 提示词模板加载失败: {e}")
        raise


class ReactAgent:
    def __init__(self):
        # 创建 ChatOpenAI 实例
        llm = ChatOpenAI(
            base_url=loader.get("vllm_endpoint"),
            api_key="not-needed",
            model="customer_service",
            temperature=0.7,
            max_tokens=512,
            timeout=30.0
        )
        
        self.agent = create_agent(
            model=llm,
            system_prompt=load_prompt(),
            tools=[rag_summarize_tool],
            # middleware=[]
        )

    def execute_stream(self, query :str):
        input_dict = {
            "messages":[
                {
                    "role": "user",
                    "content": query
                },
            ]
        }

        for chunk in self.agent.stream(input_dict, stream_mode="values"):
            latest_msg = chunk["messages"][-1]
            if latest_msg.content:
                yield latest_msg.content.strip() + '\n'

if __name__ == '__main__':
    agent = ReactAgent()
    for chunk in agent.execute_stream("避障功能变差，经常碰撞家具怎么解决？"):
        print(chunk, end='', flush=True)