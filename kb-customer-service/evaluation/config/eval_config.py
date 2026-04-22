# /home/yl/remote-service/kb-customer-service/evaluation/config/eval_config.py
"""
RAG评估配置 - 支持RAGAS 0.1.x
"""
import os
from pathlib import Path
from typing import Dict, Any
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.config_loader import loader

# 基础路径
BASE_DIR = Path(__file__).parent.parent
PROJECT_DIR = BASE_DIR.parent

# 评估配置
EVAL_CONFIG = {
    # 路径配置
    "paths": {
        "data_dir": str(BASE_DIR / "data"),
        "results_dir": str(BASE_DIR / "results"),
        "reports_dir": str(BASE_DIR / "results/reports"),
        "plots_dir": str(BASE_DIR / "results/plots"),
    },

    # 模型配置
    "models": {
        "vllm_endpoint": loader.get("vllm_endpoint"),
        "model_name": loader.get("model_name", "customer_service"),
        "embedding_model": loader.get("embedding_model"),

        # RAGAS评估器的LLM配置（新版本RAGAS需要）
        "llm_config": {
            # 这里可以设置模型密钥
            "model": "gpt-3.5-turbo",  # 可配置为其他模型
            "temperature": 0.0,
            "timeout": 60,
        }
    },

    # 知识库配置
    "knowledge_base": {
        "db_path": loader.get("knowledge_base_path"),
        "collection_name": loader.get("collection_name", "customer_service_kb"),
    },

    # 评估指标配置
    "metrics": {
        "faithfulness": True,           # 忠实度 - 答案是否忠实于检索文档
        "answer_relevance": True,       # 答案相关性 - 答案是否回答了问题
        "context_relevance": True,      # 上下文相关性 - 检索文档是否相关
        "context_recall": True,         # 上下文召回 - 是否检索到所有相关文档
        "context_precision": True,      # 上下文精确度 - 检索文档中有多少是相关的
        "answer_similarity": False,     # 答案相似度 - 与参考答案的相似度（可选）
        "answer_correctness": False,    # 答案正确性 - 答案是否正确（可选）
    },

    # 评估参数
    "parameters": {
        "sample_size": 50,              # 评估样本数量
        "top_k": 3,                     # 检索top_k文档
        "temperature": 0.0,             # 评估时温度
        "max_tokens": 500,              # 最大生成长度
        "batch_size": 5,                # 批量处理大小
        "timeout": 60,                  # 请求超时时间（秒）
    },
    
    # 调试配置
    "debug": {
        "verbose": True,                # 是否输出详细日志
        "save_intermediate": True,      # 是否保存中间结果
        "mock_mode": False,             # 是否使用模拟数据（测试用）
    }
}

# 创建目录
def create_directories():
    """创建评估所需的目录"""
    for key, path in EVAL_CONFIG["paths"].items():
        Path(path).mkdir(parents=True, exist_ok=True)

    print("✅ 评估目录创建完成")

# 获取配置
def get_config() -> Dict[str, Any]:
    """获取评估配置"""
    return EVAL_CONFIG.copy()

# 验证配置
def validate_config() -> bool:
    """
    验证评估配置
    
    Returns:
        True if valid, False otherwise
    """
    errors = []
    
    # 检查必要的路径
    for key, path in EVAL_CONFIG["paths"].items():
        if not path:
            errors.append(f"路径未配置: {key}")
    
    # 检查知识库配置
    kb_config = EVAL_CONFIG.get("knowledge_base", {})
    if not kb_config.get("db_path"):
        errors.append("知识库数据库路径未配置")
    
    # 检查模型配置
    model_config = EVAL_CONFIG.get("models", {})
    if not model_config.get("vllm_endpoint"):
        print("⚠️  VLLM端点未配置，将使用默认值")
    
    if errors:
        print("❌ 配置验证失败:")
        for error in errors:
            print(f"   - {error}")
        return False
    
    print("✅ 配置验证通过")
    return True

if __name__ == "__main__":
    create_directories()
    validate_config()
