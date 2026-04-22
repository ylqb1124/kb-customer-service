# RAGAS 评估框架 - 优化版本

> 本指南用于在新版RAGAS框架下正常运行RAG系统评估

## 📋 目录
- [快速开始](#快速开始)
- [推荐版本](#推荐版本)
- [安装步骤](#安装步骤)
- [配置说明](#配置说明)
- [运行评估](#运行评估)
- [常见问题](#常见问题)

---

## 快速开始

### 最简单的方式（推荐）

```bash
# 1. 进入评估目录
cd evaluation

# 2. 安装依赖
pip install -r requirements.txt

# 3. 运行评估（无需Agent，使用模拟数据）
python rag_evaluator.py
```

---

## 推荐版本

### 📌 稳定版本（**强烈推荐**）
- **RAGAS**: 0.1.15
- **原因**: 
  - 功能完整、API稳定
  - 无需复杂配置
  - 文档完善
  - 生产环境验证充分

```bash
pip install ragas==0.1.15
```

### 🆕 最新版本（实验性）
- **RAGAS**: 0.2.0+
- **优点**: 新特性、更好的性能
- **缺点**: API变更较大，需要额外配置

---

## 安装步骤

### 1. 基础安装

```bash
# 使用推荐版本（强烈推荐）
pip install ragas==0.1.15

# 或使用最新版本
pip install ragas
```

### 2. 完整安装（包含所有依赖）

```bash
# 从requirements.txt安装
pip install -r requirements.txt
```

### 3. 验证安装

```python
python -c "
import ragas
print(f'RAGAS版本: {ragas.__version__}')

# 检查核心指标
from ragas.metrics import faithfulness, answer_relevance, context_relevance
print('✅ 核心指标加载成功')
"
```

---

## 配置说明

### 📁 配置文件位置
- `config/eval_config.py` - 主配置文件

### 🔑 主要配置项

#### 1. 知识库配置
```python
"knowledge_base": {
    "db_path": str(PROJECT_DIR / "knowledge" / "db"),
    "collection_name": "customer_service_kb",
}
```

#### 2. 模型配置
```python
"models": {
    # VLLM服务配置
    "vllm_endpoint": "http://localhost:6006/v1",
    "model_name": "customer_service",
    
    # 嵌入模型
    "embedding_model": "BAAI/bge-small-zh-v1.5",
    
    # RAGAS评估LLM（可选，使用本地模型时不需要）
    "llm_config": {
        "api_key": os.getenv("OPENAI_API_KEY", ""),
        "model": "gpt-3.5-turbo",
    }
}
```

#### 3. 评估指标配置
```python
"metrics": {
    "faithfulness": True,           # 忠实度（推荐）
    "answer_relevance": True,       # 答案相关性（推荐）
    "context_relevance": True,      # 上下文相关性（推荐）
    "context_recall": True,         # 上下文召回（推荐）
    "context_precision": True,      # 上下文精确度（推荐）
    "answer_similarity": False,     # 答案相似度（可选）
    "answer_correctness": False,    # 答案正确性（可选）
}
```

#### 4. 评估参数
```python
"parameters": {
    "sample_size": 50,          # 测试样本数量
    "top_k": 3,                 # 检索前K个文档
    "batch_size": 5,            # 批量处理大小
    "temperature": 0.0,         # 生成温度
    "max_tokens": 500,          # 最大生成长度
}
```

### 🌍 环境变量

```bash
# 设置VLLM服务地址
export VLLM_ENDPOINT="http://localhost:6006/v1"

# 设置模型名称
export MODEL_NAME="customer_service"

# 设置嵌入模型
export EMBEDDING_MODEL="BAAI/bge-small-zh-v1.5"

# 设置评估模型（如使用OpenAI API）
export OPENAI_API_KEY="sk-..."
export EVAL_MODEL="gpt-3.5-turbo"
```

---

## 运行评估

### 1. 离线评估（推荐用于测试）

直接运行，无需启动RAG Agent：

```bash
python rag_evaluator.py
```

**优势**:
- ✅ 无需启动Agent服务
- ✅ 快速测试和验证
- ✅ 使用模拟数据评估指标
- ✅ 生成完整的评估报告

### 2. 在线评估（需要Agent）

如果配置了RAG Agent服务：

```bash
# 启动VLLM服务
# python core/vllm_rag_agent.py

# 然后运行评估
python rag_evaluator.py
```

### 3. 运行测试脚本

```bash
python scripts/run_evaluation.py
```

### 4. 创建测试数据集

```bash
python data/test_dataset.py
```

---

## 输出说明

### 📊 评估报告

运行完成后，在 `results/` 目录生成：

```
results/
├── reports/
│   └── rag_evaluation_report_YYYYMMDD_HHMMSS.json    # 完整评估报告
├── responses_YYYYMMDD_HHMMSS.json                    # 原始响应数据
├── ragas_scores_YYYYMMDD_HHMMSS.json                 # 详细RAGAS分数
└── evaluation_stats_YYYYMMDD_HHMMSS.csv              # 统计数据表
```

### 📋 报告内容

```json
{
  "metadata": {
    "timestamp": "2024-04-22T10:30:00",
    "evaluation_date": "2024-04-22",
    "ragas_version": "0.1.15"
  },
  "summary": {
    "total_questions": 10,
    "success_rate": 0.95,
    "ragas_metrics_count": 5
  },
  "ragas_scores": {
    "faithfulness": 0.82,
    "answer_relevance": 0.87,
    "context_relevance": 0.90,
    "context_recall": 0.75,
    "context_precision": 0.88
  },
  "custom_metrics": {
    "avg_retrieved_docs": 3.2,
    "avg_answer_length": 245,
    "success_rate": 0.95
  },
  "interpretation": {
    "faithfulness": "优秀 - 答案高度忠实于检索到的上下文"
  }
}
```

### 📈 指标解释

| 指标 | 含义 | 评分范围 | 评价标准 |
|------|------|---------|---------|
| **Faithfulness** | 答案忠实度 | 0-1 | ≥0.8: 优秀，≥0.6: 良好 |
| **Answer Relevance** | 答案相关性 | 0-1 | ≥0.8: 优秀，≥0.6: 良好 |
| **Context Relevance** | 检索相关性 | 0-1 | ≥0.8: 优秀，≥0.6: 良好 |
| **Context Recall** | 召回率 | 0-1 | ≥0.8: 优秀，≥0.6: 良好 |
| **Context Precision** | 精确度 | 0-1 | ≥0.8: 优秀，≥0.6: 良好 |

---

## 常见问题

### Q1: RAGAS导入失败

**错误信息**: `ModuleNotFoundError: No module named 'ragas'`

**解决方案**:
```bash
# 安装RAGAS
pip install ragas==0.1.15

# 验证
python -c "import ragas; print(ragas.__version__)"
```

### Q2: 指标加载失败

**错误信息**: `AttributeError: module 'ragas.metrics' has no attribute 'xxx'`

**原因**: RAGAS版本差异

**解决方案**:
```bash
# 降级到稳定版本
pip install ragas==0.1.15 --force-reinstall
```

### Q3: 数据集格式错误

**错误信息**: `ValueError: Field names mismatch`

**解决方案**:
```python
# 确保数据集格式正确
dataset_dict = {
    "question": [...],      # 问题列表
    "answer": [...],        # 答案列表
    "contexts": [[...], ...],  # 上下文列表的列表（重要！）
    "ground_truth": [...]   # 参考答案列表
}
```

### Q4: Agent连接失败

**错误信息**: `Connection refused: http://localhost:6006/v1`

**解决方案**:
```bash
# 方案1: 启动VLLM服务
python core/vllm_rag_agent.py

# 方案2: 使用离线模式（推荐）
# 直接运行，系统会自动使用模拟数据
python rag_evaluator.py
```

### Q5: 内存不足

**错误信息**: `CUDA out of memory` 或 `MemoryError`

**解决方案**:
```python
# 减少batch_size
"batch_size": 2,  # 从5改为2

# 减少样本量
"sample_size": 20,  # 从50改为20
```

### Q6: 评估速度慢

**优化方案**:
```python
# 1. 减少样本数量
"sample_size": 20

# 2. 增加batch大小
"batch_size": 10

# 3. 增加超时时间
"timeout": 120
```

---

## 最佳实践

### ✅ 推荐做法

1. **始终使用RAGAS 0.1.15**
   ```bash
   pip install ragas==0.1.15
   ```

2. **从离线模式开始测试**
   ```bash
   # 无需Agent，快速验证
   python rag_evaluator.py
   ```

3. **检查日志输出**
   - 查看指标是否正确加载
   - 确认样本是否成功处理

4. **逐步增加复杂性**
   - 先用小样本测试
   - 再用完整数据集评估

### ❌ 避免做法

1. ❌ 不要使用RAGAS 0.2.x（除非修改代码适配）
2. ❌ 不要同时改变多个参数
3. ❌ 不要忽视错误日志
4. ❌ 不要在内存不足时运行大样本

---

## 技术支持

### 日志位置
- 运行日志: 控制台输出
- 评估结果: `evaluation/results/reports/`

### 调试模式

```python
# 在 eval_config.py 中启用
"debug": {
    "verbose": True,           # 详细日志
    "save_intermediate": True, # 保存中间结果
}
```

### 常用命令

```bash
# 查看RAGAS版本
pip show ragas

# 更新RAGAS（不推荐，可能导致兼容性问题）
pip install --upgrade ragas

# 降级到稳定版本
pip install ragas==0.1.15 --force-reinstall

# 测试RAGAS安装
python -c "from ragas.metrics import faithfulness; print('✅ 安装成功')"
```

---

## 更新日志

### v2.0 (2024-04-22)
- ✅ 支持RAGAS 0.1.15稳定版本
- ✅ 添加离线评估模式
- ✅ 改进错误处理
- ✅ 优化配置管理
- ✅ 完善文档

### v1.0 (初始版本)
- 基础评估框架
- RAGAS集成

---

**祝你使用愉快！** 🎉
