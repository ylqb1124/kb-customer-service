#!/bin/bash

# RAGAS评估框架 - 一键安装和运行脚本

set -e

echo "======================================================================"
echo "🚀 RAGAS RAG评估框架 - 一键安装"
echo "======================================================================"
echo ""

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 检查Python
echo -e "${BLUE}检查Python环境...${NC}"
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ Python3未安装${NC}"
    exit 1
fi
PYTHON_VERSION=$(python3 --version)
echo -e "${GREEN}✅ $PYTHON_VERSION${NC}"
echo ""

# 检查pip
echo -e "${BLUE}检查pip...${NC}"
if ! command -v pip3 &> /dev/null; then
    echo -e "${RED}❌ pip3未安装${NC}"
    exit 1
fi
PIP_VERSION=$(pip3 --version)
echo -e "${GREEN}✅ $PIP_VERSION${NC}"
echo ""

# 创建虚拟环境（可选）
read -p "是否创建虚拟环境? (y/n) [默认: y]: " CREATE_VENV
CREATE_VENV=${CREATE_VENV:-y}

if [ "$CREATE_VENV" = "y" ]; then
    echo -e "${BLUE}创建虚拟环境...${NC}"
    if [ ! -d "venv" ]; then
        python3 -m venv venv
        echo -e "${GREEN}✅ 虚拟环境创建成功${NC}"
    else
        echo -e "${YELLOW}⚠️  虚拟环境已存在${NC}"
    fi
    
    # 激活虚拟环境
    source venv/bin/activate
    echo -e "${GREEN}✅ 虚拟环境已激活${NC}"
fi
echo ""

# 升级pip
echo -e "${BLUE}升级pip...${NC}"
pip3 install --upgrade pip setuptools wheel > /dev/null 2>&1
echo -e "${GREEN}✅ pip已升级${NC}"
echo ""

# 安装依赖
echo -e "${BLUE}安装依赖包...${NC}"
echo "⏳ 这可能需要几分钟..."

if [ -f "requirements.txt" ]; then
    pip3 install -r requirements.txt
    echo -e "${GREEN}✅ 依赖安装完成${NC}"
else
    echo -e "${YELLOW}⚠️  requirements.txt未找到，手动安装RAGAS${NC}"
    pip3 install ragas==0.1.15 datasets pandas numpy
    echo -e "${GREEN}✅ RAGAS已安装${NC}"
fi
echo ""

# 验证RAGAS安装
echo -e "${BLUE}验证RAGAS安装...${NC}"
python3 -c "
import ragas
print(f'RAGAS版本: {ragas.__version__}')
from ragas.metrics import faithfulness, answer_relevance, context_relevance
print('✅ 核心指标加载成功')
" && echo -e "${GREEN}✅ 验证通过${NC}" || echo -e "${RED}❌ 验证失败${NC}"
echo ""

# 创建必要的目录
echo -e "${BLUE}创建评估目录...${NC}"
python3 config/eval_config.py > /dev/null 2>&1
echo -e "${GREEN}✅ 目录创建完成${NC}"
echo ""

# 询问是否运行评估
echo -e "${YELLOW}准备工作完成！${NC}"
echo ""
read -p "是否现在运行评估? (y/n) [默认: y]: " RUN_EVAL
RUN_EVAL=${RUN_EVAL:-y}

if [ "$RUN_EVAL" = "y" ]; then
    echo ""
    echo "======================================================================"
    echo "📊 开始运行RAG评估"
    echo "======================================================================"
    echo ""
    python3 rag_evaluator.py
else
    echo ""
    echo -e "${GREEN}✅ 安装完成！${NC}"
    echo ""
    echo "后续操作："
    echo "  1. 查看文档: cat RAGAS_SETUP.md"
    echo "  2. 运行评估: python3 rag_evaluator.py"
    echo "  3. 检查结果: ls results/reports/"
    echo ""
fi

echo ""
echo "======================================================================"
echo -e "${GREEN}✅ 所有操作完成！${NC}"
echo "======================================================================"
