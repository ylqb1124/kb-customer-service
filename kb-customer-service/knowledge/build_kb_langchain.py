# build_kb_langchain.py

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
import json
import hashlib
from typing import List, Dict, Any
import logging
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

from hybridRetriever import HybridRetriever
from config.config_loader import loader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ========== LangChain文档处理 ==========
def load_documents(docs_dir: Path) -> List[Dict[str, Any]]:
    """使用LangChain加载文档"""
    from langchain_community.document_loaders import (
        PyPDFLoader,
        TextLoader,
        DirectoryLoader
    )

    all_docs = []

    # 加载PDF文件
    try:
        pdf_loader = DirectoryLoader(
            str(docs_dir),
            glob="**/*.pdf",
            loader_cls=PyPDFLoader,
            show_progress=True
        )
        pdf_docs = pdf_loader.load()
        all_docs.extend(pdf_docs)
        logger.info(f"加载 {len(pdf_docs)} 个PDF文档")
    except Exception as e:
        logger.error(f"PDF加载失败: {e}")

    # 加载TXT文件
    try:
        txt_loader = DirectoryLoader(
            str(docs_dir),
            glob="**/*.txt",
            loader_cls=TextLoader,
            show_progress=True
        )
        txt_docs = txt_loader.load()
        all_docs.extend(txt_docs)
        logger.info(f"加载 {len(txt_docs)} 个TXT文档")
    except Exception as e:
        logger.error(f"TXT加载失败: {e}")

    return all_docs

def split_documents(docs: List, chunk_size: int = 500, overlap: int = 50) -> List[Dict[str, Any]]:
    """使用递归字符分割器"""
    
    # 配置分割器
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len,
        separators=[
            "\n\n", # 段落
            "\n", # 换行
            "。", # 中文句子
            "！", # 中文感叹
            "？", # 中文问号
            "；", # 中文分号
            ".", # 英文句号
            "!", # 英文感叹
            "?", # 英文问号
            ";", # 英文分号
            " ", # 空格
            "" # 最后按字符分割
        ]
    )

    # 分割文档 chunks = List[Dict[str, Any]]
    chunks = text_splitter.split_documents(docs)

    # 转换为标准化格式
    processed_chunks = []
    for i, chunk in enumerate(chunks):
        # 生成唯一ID（基于内容和索引）
        chunk_id = f"{hashlib.md5(chunk.metadata.get('source', '').encode()).hexdigest()[:8]}_{i}"

        # 构建metadata
        metadata = {            
            "source": Path(chunk.metadata.get('source', 'unknown')).name,
            "file_path": chunk.metadata.get('source', ''),
            "page": chunk.metadata.get('page', 0),
            "chunk_index": i,
            **chunk.metadata # 可能包含其他原始metadata字段
        }

        processed_chunks.append({
            "id": chunk_id,
            "content": chunk.page_content,
            "metadata": metadata,
            "source_file": Path(metadata["source"]).name
        })

    # 如果"./documents"目录下没有文件，就将chunks保存到本地JSON文件，方便调试
    if not any(Path(loader.get("documents_path")).iterdir()):
        with open(loader.get("documents_path") + "/chunks.json", "w", encoding="utf-8") as f:
            json.dump(processed_chunks, f, ensure_ascii=False, indent=2)
        logger.info("已将chunks保存到 " + loader.get("documents_path") + "/chunks.json 以供调试")

    logger.info(f"分割完成: {len(chunks)} 个chunks")

    return processed_chunks

# ========== 向量化（bge-small-zh-v1.5） ==========
class EmbeddingEngine:
    """向量化引擎"""
    def __init__(self, model_path: str = loader.get("embedding_model")):
        logger.info("加载embedding模型...")
        self.model = SentenceTransformer(model_path)
        self.dim = self.model.get_embedding_dimension()
        logger.info(f"向量维度: {self.dim}")    # 512

    def encode_documents(self, texts: List[str]) -> List[List[float]]:
        """向量化文档"""
        texts_with_prefix = [f"为这个句子生成表示以用于检索相关文章: {text}" for text in texts]
        return self.model.encode(
            texts_with_prefix,
            normalize_embeddings=True,
            show_progress_bar=True
        )

    def encode_queries(self, queries: List[str]) -> List[List[float]]:
        """查询向量化（搜索用）"""
        queries_with_prefix = [f"为这个句子生成表示以用于检索相关文章：{query}" for query in queries]
        return self.model.encode(
            queries_with_prefix,
            normalize_embeddings=True
        )

    def encode(self, query: str) -> List[float]:
        """编码单个查询"""
        return self.encode_queries([query])[0]

# ========== Milvus Lite存储 ==========
class MilvusLiteStore:
    """Milvus Lite存储"""
    def __init__(self, db_path: str = loader.get("knowledge_base_path")):
        from pymilvus import MilvusClient

        self.db_path = db_path
        self.client = MilvusClient(self.db_path)
        self.collection_name = "customer_service_kb"
        self.dimension = 512 # BGE-small默认维度

    def create_collection(self, recreate: bool = True):
        """recreate=True表示如果集合已存在则删除重建"""
        from pymilvus import CollectionSchema, FieldSchema, DataType

        if self.client.has_collection(collection_name=self.collection_name):
            if recreate:
                logger.info(f"删除已有集合: {self.collection_name}")
                self.client.drop_collection(collection_name=self.collection_name)
            else:
                logger.info(f"集合已存在: {self.collection_name}")
                return

        # 定义schema，指定id为string类型
        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=100),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=self.dimension),
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="metadata", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="source_file", dtype=DataType.VARCHAR, max_length=255),
            FieldSchema(name="chunk_index", dtype=DataType.INT64)
        ]
        schema = CollectionSchema(fields=fields, description="Customer Service Knowledge Base")

        # 在向量字段上创建索引
        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="vector",
            index_type="AUTOINDEX"
        )
        
        self.client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params
        )
        logger.info(f"创建集合成功: {self.collection_name}")
        
        
        

    def insert_chunks(self, chunks: List[Dict[str, Any]], vectors: List[List[float]]):
        """插入chunks和对应的向量"""

        if len(chunks) != len(vectors):
            raise ValueError("chunks和vectors数量不匹配")

        data = []
        for chunk, vector in zip(chunks, vectors):
            data.append({
                "id": chunk["id"],
                "vector": vector,
                "content": chunk["content"],
                "metadata": json.dumps(chunk["metadata"], ensure_ascii=False),
                "source_file": chunk["source_file"],
                "chunk_index": chunk["metadata"]["chunk_index"]
            })

        res = self.client.insert(
            collection_name=self.collection_name,
            data=data
        )

        logger.info(f"插入 {res['insert_count']} 个chunks")
        return res

# ========== 存储流程 ==========
def create():
    """主构建函数"""
    print("🧠 开始构建知识库 (LangChain + Milvus Lite)...")
    print("=" * 60)

    # 配置
    docs_dir = loader.get("knowledge_source_path")
    db_path = loader.get("knowledge_base_path")

    # 1. 检查文档目录
    if not docs_dir:
        print(f"❌ 文档目录为空: {docs_dir}")
        print("请将PDF/TXT文件放入 documents/ 目录")
        return

    # 2. 使用LangChain加载文档
    print(f"📄 加载文档...")
    docs = load_documents(docs_dir)

    if not docs:
        print("❌ 未加载到任何文档")
        return

    print(f"✅ 加载 {len(docs)} 个文档")

    # 3. 使用递归字符分割器
    print(f"\n✂️ 分割文档...")
    chunks = split_documents(docs, chunk_size=512, overlap=100)

    if not chunks:
        print("❌ 分割失败")
        return

    print(f"✅ 分割完成: {len(chunks)} 个chunks")

    # 4. 向量化
    print(f"\n🔢 向量化chunks...")
    try:
        embedder = EmbeddingEngine()
        texts = [chunk["content"] for chunk in chunks]
        vectors = embedder.encode_documents(texts)
        print(f"✅ 向量化完成 (维度: {embedder.dim})")
    except Exception as e:
        print(f"❌ 向量化失败: {e}")

    # 5. 存储到Milvus Lite
    print(f"\n💾 存储到Milvus Lite...")
    try:
        store = MilvusLiteStore(db_path=db_path)
        store.create_collection(recreate=True)
        store.insert_chunks(chunks, vectors)
        print(f"✅ 存储完成: {len(chunks)} 个chunks")
    except Exception as e:
        print(f"❌ 存储失败: {e}")
    
# 检索测试
def test_retrieval(query: str):
    print(f"\n🔍 测试检索: '{query}'")
    try:
        # 1. 初始化embedder
        embedder = EmbeddingEngine()
        
        # 2. 加载Milvus存储
        store = MilvusLiteStore(db_path= loader.get("knowledge_base_path"))
        # 3. 加载所有chunks用于BM25（实际应用中可以优化为只加载必要字段）
        # 为了演示，我们从JSON文件读取chunks
        chunks_file = Path(loader.get("documents_path")) / "chunks.json"
        if not chunks_file.exists():
            print("❌ chunks.json文件不存在，请先运行create()构建知识库")
            return
        
        with open(chunks_file, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        
        # 4. 初始化混合检索器
        retriever = HybridRetriever(chunks, embedder)
        
        # 5. 执行混合检索
        results = retriever.hybrid_search(store, query, store.collection_name, top_k=8)
        
        print(f"✅ 检索完成，找到 {len(results)} 个相关chunks:")
        for i, res in enumerate(results, 1):
            print(f"\n{'='*80}")
            print(f"Result {i}:")
            print(f"  ID: {res.get('id', 'N/A')}")
            print(f"  RRF Score: {res.get('rrf_score', 0):.4f}")
            print(f"  Vector Score: {res.get('vector_score', 0):.4f}")
            print(f"  BM25 Score: {res.get('bm25_score', 0):.4f}")
            print(f"  Rerank Score: {res.get('rerank_score', 0):.4f}")
            print(f"  Sources: {', '.join(res.get('sources', []))}")
            print(f"  File: {res.get('source_file', 'N/A')}")
            print(f"  Content: {res['content'][:400]}...")
    except Exception as e:
        print(f"❌ 检索失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # create()
    test_retrieval("机器人如何保养")