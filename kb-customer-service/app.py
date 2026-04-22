#!/usr/bin/env python3
"""
扫地机器人客服RAG系统 - 极简版
"""
import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "core"))

import streamlit as st
from core.react_agent import ReactAgent


import warnings
warnings.filterwarnings("ignore")

# 页面配置
st.set_page_config(
    page_title="扫地机器人客服",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 初始化Session State
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "你好！我是扫地机器人客服助手，有什么可以帮助你的吗？"
        }
    ]

if "agent" not in st.session_state:
    st.session_state.agent = ReactAgent()

# 主标题
st.title("🤖 扫地机器人客服系统")
st.markdown("---")

# 使用Streamlit原生聊天组件
for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar="👤" if message["role"] == "user" else "🤖"):
        st.markdown(message["content"])

# 用户输入
if prompt := st.chat_input("请输入你的问题..."):
    # 添加用户消息
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)
    
    # 生成助手回复
    with st.chat_message("assistant", avatar="🤖"):
        message_placeholder = st.empty()
        full_response = ""
        
        try:
            for chunk in st.session_state.agent.execute_stream(prompt):
                full_response += chunk
                message_placeholder.markdown(full_response + "▌")
            
            message_placeholder.markdown(full_response)
            st.session_state.messages.append({"role": "assistant", "content": full_response})
            
        except Exception as e:
            error_msg = f"抱歉，系统暂时无法处理您的请求：{str(e)}"
            message_placeholder.markdown(f"⚠️ {error_msg}")
            st.session_state.messages.append({"role": "assistant", "content": error_msg})

# # 侧边栏 - 快捷问题
# with st.sidebar:
#     st.title("💡 快捷问题")
#     st.markdown("---")
    
#     quick_questions = [
#         "扫地机器人怎么使用？",
#         "故障代码E01是什么意思？",
#         "如何更换边刷？",
#         "机器人找不到充电座怎么办？"
#     ]
    
#     for q in quick_questions:
#         if st.button(q, key=q, use_container_width=True):
#             st.session_state.messages.append({"role": "user", "content": q})
#             st.rerun()

# 页脚
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666;'>"
    "扫地机器人客服系统 | 基于RAG技术构建"
    "</div>",
    unsafe_allow_html=True
)
