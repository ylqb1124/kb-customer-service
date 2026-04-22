#!/bin/bash
# 启动Streamlit应用脚本

echo "🚀 启动扫地机器人客服系统..."
echo "📊 端口: 6008"
echo "📍 地址: http://127.0.0.1:6008"
echo ""

# 检查是否安装了streamlit
if ! python -c "import streamlit" 2>/dev/null; then
    echo "📦 安装Streamlit..."
    pip install streamlit
fi

# 启动应用
streamlit run app.py --server.port 6008 --server.address 127.0.0.1
