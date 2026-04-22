   
# /core/rag_summize.py

"""
rag 总结服务
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import json
import logging
from typing import List, Dict, Any, Optional

from config.config_loader import loader
from knowledge.hybridRetriever import HybridRetriever

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.prompts import PromptTemplate



# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 自定义可视化
def print_prompt(prompt):
    print("="*25)
    print(prompt.to_string())
    print("="*25)
    return prompt

class RagSummarize:

    def __init__(
        self,
        # 向量库路径
        knowledge_base_path: str = loader.get("knowledge_base_path"),
        # vLLM API端点
        vllm_endpoint: str = loader.get("vllm_endpoint"),
        # 本地embedding模型路径
        embedding_model_path: str = loader.get("embedding_model")
    ):
        # 初始化参数
        self.kb_path = knowledge_base_path
        self.vllm_endpoint = vllm_endpoint
        self.embedding_model_path = embedding_model_path

        # 初始化组件
        self._init_knowledge_base()
        self._init_llm_client()
        self._init_embedding_model()
        self._init_hybrid_retriever()
        self._init_prompt_templates()
        self.prompt_template = PromptTemplate.from_template(self.prompt_text)
        self.chain = self._init_chain()
        logger.info(f"✅ vLLM RAG客服Agent初始化完成")
        logger.info(f" 知识库: {self.kb_path}")
        logger.info(f" vLLM端点: {self.vllm_endpoint}")

    def _init_knowledge_base(self):
        """初始化知识库（Milvus Lite）"""
        try:
            from pymilvus import MilvusClient
            self.kb_client = MilvusClient(self.kb_path)
            self.collection_name = "customer_service_kb"

            # 检查集合是否存在
            if not self.kb_client.has_collection(collection_name=self.collection_name):
                raise ValueError(f"知识库集合不存在: {self.collection_name}")

            logger.info(f"✅ 知识库加载: {self.collection_name}")
            # 获取chunks，用于混合检索
            self.chunks = []
            res = self.kb_client.query(
                collection_name=self.collection_name,
                output_fields=["content", "metadata", "source_file"],
                limit=10000,  # Milvus限制limit范围在[1, 16384]之间
            )
            for idx, item in enumerate(res):
                self.chunks.append({
                    "id": item.get("id", idx),  # 使用Milvus返回的id，或者使用索引
                    "content": item["content"],
                    "metadata": json.loads(item["metadata"]),
                    "source_file": item["source_file"]
                })
            logger.info(f"✅ 从知识库加载了 {len(self.chunks)} 条数据")

        except ImportError:
            logger.error("❌ 需要安装 pymilvus: pip install pymilvus")
            raise
        except Exception as e:
            logger.error(f"❌ 知识库初始化失败: {e}")
            raise

    def _init_llm_client(self):
        """初始化vLLM API客户端"""
        try:
            from langchain_openai import ChatOpenAI

            self.model = ChatOpenAI(
                base_url=self.vllm_endpoint,
                api_key="not-needed", # vLLM不需要API key
                model="customer_service", # vLLM部署的服务名称
                temperature=0.7,
                max_tokens=512,  # 降低至512，为输入prompt留出空间
                timeout=30.0
            )

            # 测试连接
            test_response = self.model.invoke("test")

            logger.info(f"✅ vLLM连接成功: {self.vllm_endpoint}")

        except ImportError:
            logger.error("❌ 需要安装 langchain-openai: pip install langchain-openai")
            raise
        except Exception as e:
            logger.error(f"❌ vLLM连接失败: {e}")
            logger.info("💡 确保vLLM已启动: python -m vllm.entrypoints.openai.api_server --model ./Qwen/Qwen2.5-3B-Instruct --enable-lora --lora-modules customer_service=./lora/kf --port 8000")
            raise

    def _init_embedding_model(self):
        """初始化embedding模型（本地或远程）"""
        self.embedder = None

        if self.embedding_model_path and Path(self.embedding_model_path).exists():
            # 使用本地模型
            try:
                from sentence_transformers import SentenceTransformer
                self.embedder = SentenceTransformer(self.embedding_model_path)
                logger.info(f"✅ 本地embedding模型: {self.embedding_model_path}")
            except Exception as e:
                logger.warning(f"⚠️ 本地embedding模型加载失败: {e}")
                self.embedder = None

        if self.embedder is None:
            # 使用远程或自动下载
            try:
                from sentence_transformers import SentenceTransformer
                import os
                os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

                self.embedder = SentenceTransformer("BAAI/bge-small-zh-v1.5")
                logger.info("✅ 使用默认embedding模型: BAAI/bge-small-zh-v1.5")
            except Exception as e:
                logger.error(f"❌ embedding模型初始化失败: {e}")
                raise

    def _init_hybrid_retriever(self):
        """初始化混合检索器"""
        self.retriever = HybridRetriever(chunks=self.chunks, embedder=self.embedder)

    def _init_prompt_templates(self):
        """获取提示词文本"""
        # 从core/prompts目录加载提示词
        try:
            with open(loader.get("rag_summize_prompt"), "r", encoding="utf-8") as f:
                self.prompt_text = f.read()
            logger.info("✅ 提示词模板加载成功")
        except FileNotFoundError:
            logger.error("❌ 提示词文件未找到")
            raise
        except Exception as e:
            logger.error(f"❌ 提示词模板加载失败: {e}")
            raise

    def _init_chain(self):
        chain = self.prompt_template | RunnableLambda(print_prompt) | self.model | StrOutputParser()
        return chain

    def retriever_docs(self, query: str, top_k: int = 8) -> List[Dict[str, Any]]:
        """检索相关知识"""
        try:
            results = self.retriever.hybrid_search(self.kb_client, query, self.collection_name, top_k=top_k)
            logger.info(f"✅ 检索到 {len(results)} 条相关知识")
            return results
        except Exception as e:
            logger.error(f"❌ 检索失败: {e}")
            return []

    def rag_summarize(self, query: str) -> str:
        """执行RAG总结"""
        try:
            docs = self.retriever_docs(query)
            if not docs:
                return "抱歉，我没有找到相关的知识来回答您的问题。"

            context = ""
            counter = 0
            for doc in docs:
                counter += 1
                context += f"【知识{counter}】:参考资料: {doc['content']}\n来源: {doc['source_file']}\n重排序分数: {doc['rerank_score']}\n\n"

            return self.chain.invoke({"input": query, "context": context})
        except Exception as e:
            logger.error(f"❌ RAG总结失败: {e}")
            return "抱歉，处理您的请求时发生了错误。"
    