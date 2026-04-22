# /home/yl/remote-service/kb-customer-service/evaluation/scripts/run_evaluation.py
#!/usr/bin/env python3
"""
运行评估脚本
"""
import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from evaluation.rag_evaluator import main

if __name__ == "__main__":
    main()