
# /knowledge/hybridRetriever.py
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import os
import json
import hashlib
from typing import List, Dict, Any
import logging
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from config.config_loader import loader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HybridRetriever:
    """混合检索器(向量检索 + BM25 + RRF + Cross-Encoder精排)"""
    
    def __init__(self, chunks: List[Dict[str, Any]], embedder, 
                 cross_encoder_model: str = loader.get("cross_encoder_model")):
        """
        初始化混合检索器
        Args:
            chunks: 所有的chunk数据
            embedder: 向量化引擎
            cross_encoder_model: 交叉编码器模型
        """
        self.chunks = chunks
        self.embedder = embedder
        
        # 初始化BM25
        self.corpus = [chunk["content"] for chunk in chunks]
        self.bm25 = BM25Okapi(
            [chunk["content"].split() for chunk in chunks]
        )
        logger.info("初始化BM25引擎完成")
        
        # 初始化Cross-Encoder
        try:
            self.cross_encoder = CrossEncoder(cross_encoder_model)
            logger.info(f"加载Cross-Encoder模型: {cross_encoder_model}")
        except Exception as e:
            logger.warning(f"Cross-Encoder加载失败: {e}，将跳过精排")
            self.cross_encoder = None
    
    def vector_search(self, store, query_vector: List[float], collection_name: str,
                      top_k: int = 8) -> List[Dict[str, Any]]:
        """向量检索"""
        # 兼容两种调用方式：MilvusLiteStore 或 MilvusClient
        client = store.client if hasattr(store, 'client') else store
        
        res = client.search(
            collection_name=collection_name,
            data=[query_vector],
            limit=top_k,
            output_fields=["content", "metadata", "source_file"]
        )

        results = []
        for hit in res[0]:
            results.append({
                "id": hit["id"],
                "score": hit["distance"],
                "content": hit["entity"]["content"],
                "metadata": json.loads(hit["entity"]["metadata"]),
                "source_file": hit["entity"]["source_file"]
            })

        return results

    def bm25_search(self, query: str, top_k: int = 8) -> List[Dict[str, Any]]:
        """BM25关键词检索"""
        query_tokens = query.split()
        scores = self.bm25.get_scores(query_tokens)
        
        # 获取top_k的索引
        top_indices = sorted(
            range(len(scores)), 
            key=lambda i: scores[i], 
            reverse=True
        )[:top_k]
        
        results = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            results.append({
                "id": chunk["id"],
                "score": float(scores[idx]),
                "content": chunk["content"],
                "metadata": chunk["metadata"],
                "source_file": chunk["source_file"]
            })
        
        return results
    
    def rrf_fusion(self, vector_results: List[Dict], bm25_results: List[Dict], 
                   k: float = 60.0) -> Dict[str, Dict]:
        """
        RRF (Reciprocal Rank Fusion) 融合两种检索结果
        
        RRF公式: score = 1 / (k + rank)
        Args:
            vector_results: 向量检索结果
            bm25_results: BM25检索结果
            k: 平滑系数，默认60
        
        Returns:
            融合后的结果字典 {doc_id: {score, ..., sources: [vector, bm25]}}
        """
        fused_scores = {}
        
        # 处理向量检索结果
        for rank, result in enumerate(vector_results, 1):
            doc_id = result["id"]
            rrf_score = 1 / (k + rank)
            
            if doc_id not in fused_scores:
                fused_scores[doc_id] = {
                    "rrf_score": 0,
                    "vector_score": result["score"],
                    "bm25_score": 0,
                    "sources": [],
                    **result
                }
            
            fused_scores[doc_id]["rrf_score"] += rrf_score
            if "vector" not in fused_scores[doc_id]["sources"]:
                fused_scores[doc_id]["sources"].append("vector")
        
        # 处理BM25结果
        for rank, result in enumerate(bm25_results, 1):
            doc_id = result["id"]
            rrf_score = 1 / (k + rank)
            
            if doc_id not in fused_scores:
                fused_scores[doc_id] = {
                    "rrf_score": 0,
                    "vector_score": 0,
                    "bm25_score": result["score"],
                    "sources": [],
                    **result
                }
            else:
                fused_scores[doc_id]["bm25_score"] = result["score"]
            
            fused_scores[doc_id]["rrf_score"] += rrf_score
            if "bm25" not in fused_scores[doc_id]["sources"]:
                fused_scores[doc_id]["sources"].append("bm25")
        
        # 按RRF分数排序
        sorted_results = sorted(
            fused_scores.items(),
            key=lambda x: x[1]["rrf_score"],
            reverse=True
        )
        
        return dict(sorted_results)
    
    def rerank_with_cross_encoder(self, query: str, fused_results: Dict,
                                  top_k: int = 5) -> List[Dict[str, Any]]:
        """
        使用Cross-Encoder进行精排
        Args:
            query: 查询文本
            fused_results: 融合后的结果
            top_k: 返回的top_k结果
        
        Returns:
            精排后的结果
        """
        if not self.cross_encoder:
            # 如果没有Cross-Encoder，直接返回融合结果的top_k
            results = list(fused_results.values())[:top_k]
            for r in results:
                r["rerank_score"] = r.get("rrf_score", 0)
            return results
        
        # 准备交叉编码器的输入
        query_doc_pairs = [
            (query, result["content"]) 
            for result in fused_results.values()
        ]
        
        # 获取Cross-Encoder分数
        cross_encoder_scores = self.cross_encoder.predict(query_doc_pairs)
        
        # 更新结果并排序
        results = list(fused_results.values())
        for i, result in enumerate(results):
            result["rerank_score"] = float(cross_encoder_scores[i])
        
        # 按Cross-Encoder分数排序
        results = sorted(
            results,
            key=lambda x: x["rerank_score"],
            reverse=True
        )[:top_k]
        
        return results
    
    def hybrid_search(self, store, query: str, collection_name: str,
                      top_k: int = 5) -> List[Dict[str, Any]]:
        """
        混合检索主函数
        
        流程：
        1. 向量检索 + BM25检索
        2. RRF融合
        3. Cross-Encoder精排
        
        Args:
            store: Milvus存储实例
            query: 查询文本
            collection_name: 集合名称
            top_k: 返回结果数
        
        Returns:
            精排后的检索结果
        """
        logger.info(f"开始混合检索: '{query}'")
        
        # 1. 向量检索
        query_vector = self.embedder.encode(query)
        query_vector = query_vector.tolist() if hasattr(query_vector, 'tolist') else query_vector
        vector_results = self.vector_search(store, query_vector, collection_name, top_k=20)
        logger.info(f"向量检索返回 {len(vector_results)} 个结果")
        
        # 2. BM25检索
        bm25_results = self.bm25_search(query, top_k=20)
        logger.info(f"BM25检索返回 {len(bm25_results)} 个结果")
        
        # 3. RRF融合
        fused_results = self.rrf_fusion(vector_results, bm25_results)
        logger.info(f"RRF融合后获得 {len(fused_results)} 个候选结果")
        
        # 4. Cross-Encoder精排
        final_results = self.rerank_with_cross_encoder(query, fused_results, top_k=top_k)
        logger.info(f"精排后返回 {len(final_results)} 个结果")
        
        return final_results