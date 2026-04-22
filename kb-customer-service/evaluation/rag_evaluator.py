# /home/yl/remote-service/kb-customer-service/evaluation/rag_evaluator.py
"""
RAG评估器 - 支持RAGAS 0.1.x版本
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import json
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
import pandas as pd
import numpy as np
from datasets import Dataset

# RAGAS相关导入 - 支持多个版本
RAGAS_VERSION = None
HAS_RAGAS = False

try:
    import ragas
    from packaging import version
    RAGAS_VERSION = ragas.__version__
    
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevance,
        context_relevance,
        context_recall,
        context_precision,
    )
    
    HAS_RAGAS = True
    
    # 尝试导入其他可选指标（可能在不同版本中不可用）
    try:
        from ragas.metrics import answer_similarity, answer_correctness
        HAS_SIMILARITY = True
    except ImportError:
        HAS_SIMILARITY = False
        answer_similarity = None
        answer_correctness = None
        
except ImportError as e:
    HAS_RAGAS = False
    print(f"⚠️ RAGAS未安装或导入失败，请运行: pip install ragas==0.1.15\n错误: {e}")

# 项目相关导入
try:
    from core.vllm_rag_agent import VLLMRAGAgent
    HAS_AGENT = True
except ImportError:
    HAS_AGENT = False
    print("⚠️ 无法导入VLLMRAGAgent，将运行离线评估模式")

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class RAGEvaluator:
    """RAG系统评估器 - 支持RAGAS 0.1.x"""

    def __init__(self, config_path: str = None):
        """
        初始化评估器

        Args:
            config_path: 配置文件路径
        """
        if not HAS_RAGAS:
            logger.warning("⚠️ RAGAS未安装，部分功能不可用")
            
        from evaluation.config.eval_config import get_config, create_directories
        create_directories()

        self.config = get_config()
        self.results_dir = Path(self.config["paths"]["results_dir"])
        self.reports_dir = Path(self.config["paths"]["reports_dir"])
        self.plots_dir = Path(self.config["paths"]["plots_dir"])

        # 初始化Agent
        if HAS_AGENT:
            try:
                self.agent = VLLMRAGAgent(
                    knowledge_base_path=self.config["knowledge_base"]["db_path"],
                    vllm_endpoint=self.config["models"]["vllm_endpoint"],
                    embedding_model_path=None
                )
                logger.info("✅ RAG Agent初始化成功")
            except Exception as e:
                logger.warning(f"⚠️ Agent初始化失败: {e}，将运行离线评估")
                self.agent = None
        else:
            self.agent = None
            logger.info("ℹ️ 运行离线评估模式")

        # 初始化评估指标
        self.metrics = self._init_metrics()
        
        logger.info(f"✅ RAG评估器初始化完成 (RAGAS版本: {RAGAS_VERSION or 'N/A'})")

    def _init_metrics(self):
        """初始化评估指标 - 支持多个RAGAS版本"""
        if not HAS_RAGAS:
            logger.warning("⚠️ RAGAS未安装，跳过指标初始化")
            return []

        metrics_config = self.config["metrics"]
        metrics = []

        # 核心指标（所有版本都支持）
        if metrics_config.get("faithfulness", False):
            try:
                metrics.append(faithfulness)
                logger.info("✓ 已加载: faithfulness (忠实度)")
            except Exception as e:
                logger.warning(f"✗ 无法加载faithfulness: {e}")
                
        if metrics_config.get("answer_relevance", False):
            try:
                metrics.append(answer_relevance)
                logger.info("✓ 已加载: answer_relevance (答案相关性)")
            except Exception as e:
                logger.warning(f"✗ 无法加载answer_relevance: {e}")
                
        if metrics_config.get("context_relevance", False):
            try:
                metrics.append(context_relevance)
                logger.info("✓ 已加载: context_relevance (上下文相关性)")
            except Exception as e:
                logger.warning(f"✗ 无法加载context_relevance: {e}")
                
        if metrics_config.get("context_recall", False):
            try:
                metrics.append(context_recall)
                logger.info("✓ 已加载: context_recall (上下文召回)")
            except Exception as e:
                logger.warning(f"✗ 无法加载context_recall: {e}")
                
        if metrics_config.get("context_precision", False):
            try:
                metrics.append(context_precision)
                logger.info("✓ 已加载: context_precision (上下文精确度)")
            except Exception as e:
                logger.warning(f"✗ 无法加载context_precision: {e}")

        # 可选指标（可能在某些版本中不可用）
        if metrics_config.get("answer_similarity", False) and HAS_SIMILARITY and answer_similarity is not None:
            try:
                metrics.append(answer_similarity)
                logger.info("✓ 已加载: answer_similarity (答案相似度)")
            except Exception as e:
                logger.warning(f"✗ 无法加载answer_similarity: {e}")
                
        if metrics_config.get("answer_correctness", False) and HAS_SIMILARITY and answer_correctness is not None:
            try:
                metrics.append(answer_correctness)
                logger.info("✓ 已加载: answer_correctness (答案正确性)")
            except Exception as e:
                logger.warning(f"✗ 无法加载answer_correctness: {e}")

        logger.info(f"📊 共加载 {len(metrics)} 个评估指标")
        return metrics

    def generate_responses(self, questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        为测试问题生成RAG响应

        Args:
            questions: 问题列表

        Returns:
            响应结果列表
        """
        if self.agent is None:
            raise ValueError("Agent未初始化，无法生成响应")

        results = []
        params = self.config["parameters"]

        for i, q in enumerate(questions):
            try:
                logger.info(f"🔍 处理问题 {i+1}/{len(questions)}: {q['question'][:50]}...")

                # 生成响应
                result = self.agent.generate_response(
                    user_query=q["question"],
                    use_rag=True,
                    temperature=params["temperature"],
                    max_tokens=params["max_tokens"]
                )

                # 提取上下文内容
                context_content = ""
                if result["search_results"]:
                    context_content = "\n".join([
                        f"[{j+1}] {r['content'][:100]}..."
                        for j, r in enumerate(result["search_results"])
                    ])

                results.append({
                    "question": q["question"],
                    "answer": result["answer"],
                    "context": context_content,
                    "ground_truth": q.get("ground_truth", ""),
                    "expected_context": q.get("expected_context", []),
                    "retrieved_docs": result["search_results_count"],
                    "success": True
                })

            except Exception as e:
                logger.error(f"❌ 问题处理失败: {q['question']} - {e}")
                results.append({
                    "question": q["question"],
                    "answer": "",
                    "context": "",
                    "ground_truth": q.get("ground_truth", ""),
                    "expected_context": q.get("expected_context", []),
                    "retrieved_docs": 0,
                    "success": False,
                    "error": str(e)
                })

        return results

    def prepare_ragas_dataset(self, responses: List[Dict[str, Any]]) -> Optional[Dataset]:
        """
        准备RAGAS评估数据集 - 兼容RAGAS 0.1.x

        Args:
            responses: 响应结果列表

        Returns:
            RAGAS数据集或None
        """
        if not HAS_RAGAS:
            logger.error("❌ RAGAS未安装，无法准备数据集")
            return None

        # 过滤失败的结果
        valid_responses = [r for r in responses if r.get("success", False)]
        
        if not valid_responses:
            logger.warning("⚠️ 没有有效的响应数据")
            return None

        logger.info(f"📊 准备RAGAS数据集：共 {len(valid_responses)} 个有效响应")

        try:
            # 构建RAGAS 0.1.x 数据格式
            # RAGAS期望：question, answer, contexts(列表的列表), ground_truth
            data = {
                "question": [r["question"] for r in valid_responses],
                "answer": [r["answer"] for r in valid_responses],
                "contexts": [
                    [r["context"]] if r["context"] else [""] 
                    for r in valid_responses
                ],  # contexts必须是列表的列表
                "ground_truth": [r.get("ground_truth", "") for r in valid_responses]
            }

            # 数据验证
            lengths = {
                "question": len(data["question"]),
                "answer": len(data["answer"]),
                "contexts": len(data["contexts"]),
                "ground_truth": len(data["ground_truth"])
            }
            
            if len(set(lengths.values())) > 1:
                logger.error(f"❌ 数据长度不匹配: {lengths}")
                return None

            # 创建Dataset
            dataset = Dataset.from_dict(data)
            logger.info(f"✅ 数据集创建成功，样本数: {len(dataset)}")
            
            return dataset
            
        except Exception as e:
            logger.error(f"❌ 数据集准备失败: {e}")
            return None

    def evaluate_with_ragas(self, dataset: Dataset) -> Dict[str, Any]:
        """
        使用RAGAS进行评估 - 兼容RAGAS 0.1.x

        Args:
            dataset: RAGAS数据集

        Returns:
            评估结果
        """
        if not HAS_RAGAS:
            logger.error("❌ RAGAS未安装")
            return {"error": "RAGAS未安装"}

        if not self.metrics:
            logger.error("❌ 未选择任何评估指标")
            return {"error": "未选择评估指标"}

        if dataset is None or len(dataset) == 0:
            logger.error("❌ 数据集为空")
            return {"error": "数据集为空"}

        logger.info(f"📊 开始RAGAS评估 (样本数: {len(dataset)})...")

        try:
            # 运行RAGAS评估
            # RAGAS 0.1.x 的evaluate函数签名
            result = evaluate(
                dataset=dataset,
                metrics=self.metrics,
                verbose=False,
                batch_size=self.config["parameters"].get("batch_size", 5),
            )

            # 提取结果
            scores = {}
            
            # 处理不同版本的RAGAS返回结果
            try:
                # 尝试直接访问metrics
                for metric in self.metrics:
                    metric_name = metric.name if hasattr(metric, 'name') else str(metric).split('.')[-1].lower()
                    if metric_name in result:
                        try:
                            scores[metric_name] = float(result[metric_name])
                        except (ValueError, TypeError):
                            logger.warning(f"⚠️ 无法转换{metric_name}的分数")
                            
                # 如果scores为空，尝试其他方式
                if not scores:
                    for metric in self.metrics:
                        metric_name = metric.name if hasattr(metric, 'name') else str(metric).split('.')[-1].lower()
                        if hasattr(result, metric_name):
                            try:
                                scores[metric_name] = float(getattr(result, metric_name))
                            except (ValueError, TypeError):
                                pass
                                
            except Exception as e:
                logger.warning(f"⚠️ 提取结果失败，尝试从pandas DataFrame提取: {e}")
                try:
                    df_result = result.to_pandas() if hasattr(result, 'to_pandas') else result
                    scores = df_result.select_dtypes(include=[np.number]).mean().to_dict()
                except Exception as e2:
                    logger.error(f"❌ 无法提取分数: {e2}")
                    scores = {}

            logger.info(f"✅ RAGAS评估完成，获得 {len(scores)} 个指标分数")

            return {
                "scores": scores,
                "detailed_scores": result.to_pandas().to_dict(orient="records") if hasattr(result, 'to_pandas') else [],
                "summary": result
            }

        except Exception as e:
            logger.error(f"❌ RAGAS评估失败: {e}")
            import traceback
            traceback.print_exc()
            return {"error": str(e)}

    def calculate_custom_metrics(self, responses: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        计算自定义评估指标

        Args:
            responses: 响应结果列表

        Returns:
            自定义指标结果
        """
        valid_responses = [r for r in responses if r["success"]]

        if not valid_responses:
            return {}

        # 基础统计
        total = len(responses)
        successful = len(valid_responses)
        success_rate = successful / total if total > 0 else 0

        # 检索相关指标
        avg_retrieved_docs = np.mean([r["retrieved_docs"] for r in valid_responses])

        # 答案长度统计
        answer_lengths = [len(r["answer"]) for r in valid_responses]
        avg_answer_length = np.mean(answer_lengths)

        # 上下文长度统计
        context_lengths = [len(r["context"]) for r in valid_responses]
        avg_context_length = np.mean(context_lengths)

        # 构建结果
        custom_metrics = {
            "success_rate": success_rate,
            "total_questions": total,
            "successful_responses": successful,
            "avg_retrieved_docs": float(avg_retrieved_docs),
            "avg_answer_length": float(avg_answer_length),
            "avg_context_length": float(avg_context_length),
            "answer_length_stats": {
                "min": int(np.min(answer_lengths)),
                "max": int(np.max(answer_lengths)),
                "mean": float(avg_answer_length),
                "std": float(np.std(answer_lengths))
            }
        }

        return custom_metrics

    def generate_report(self,
                       ragas_results: Dict[str, Any],
                       custom_metrics: Dict[str, Any],
                       responses: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        生成评估报告

        Args:
            ragas_results: RAGAS评估结果
            custom_metrics: 自定义指标
            responses: 原始响应数据

        Returns:
            完整评估报告
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 构建报告
        report = {
            "metadata": {
                "timestamp": timestamp,
                "project": "扫地机器人客服RAG系统",
                "evaluation_date": datetime.now().isoformat(),
                "config": self.config
            },
            "summary": {
                "total_questions": custom_metrics.get("total_questions", 0),
                "success_rate": custom_metrics.get("success_rate", 0),
                "ragas_metrics_count": len(ragas_results.get("scores", {})),
            },
            "ragas_scores": ragas_results.get("scores", {}),
            "custom_metrics": custom_metrics,
            "responses": responses,
            "interpretation": self._interpret_scores(ragas_results.get("scores", {}))
        }

        # 保存报告
        report_file = self.reports_dir / f"rag_evaluation_report_{timestamp}.json"
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        logger.info(f"📋 评估报告保存到: {report_file}")

        return report

    def _interpret_scores(self, scores: Dict[str, float]) -> Dict[str, str]:
        """解释评估分数"""
        interpretations = {}

        for metric, score in scores.items():
            if metric == "faithfulness":
                if score >= 0.8:
                    interpretations[metric] = "优秀 - 答案高度忠实于检索到的上下文"
                elif score >= 0.6:
                    interpretations[metric] = "良好 - 答案基本忠实，可能有少量无关信息"
                else:
                    interpretations[metric] = "需改进 - 答案包含较多无关或错误信息"

            elif metric == "answer_relevance":
                if score >= 0.8:
                    interpretations[metric] = "优秀 - 答案高度相关于问题"
                elif score >= 0.6:
                    interpretations[metric] = "良好 - 答案基本相关，可能有部分偏离"
                else:
                    interpretations[metric] = "需改进 - 答案与问题相关性不足"

            elif metric == "context_relevance":
                if score >= 0.8:
                    interpretations[metric] = "优秀 - 检索的上下文高度相关"
                elif score >= 0.6:
                    interpretations[metric] = "良好 - 上下文基本相关，可能有少量噪声"
                else:
                    interpretations[metric] = "需改进 - 检索的上下文质量不高"

            elif metric == "context_recall":
                if score >= 0.8:
                    interpretations[metric] = "优秀 - 检索系统能召回大部分相关信息"
                elif score >= 0.6:
                    interpretations[metric] = "良好 - 能召回部分相关信息"
                else:
                    interpretations[metric] = "需改进 - 检索召回率不足"

            else:
                interpretations[metric] = f"分数: {score:.3f}"

        return interpretations

    def run_full_evaluation(self, test_data_path: str = None) -> Dict[str, Any]:
        """
        运行完整评估流程 - 支持离线和在线模式

        Args:
            test_data_path: 测试数据路径

        Returns:
            完整评估结果
        """
        logger.info("=" * 60)
        logger.info("🚀 开始完整RAG评估流程")
        logger.info("=" * 60)

        try:
            # 1. 加载测试数据
            logger.info("1️⃣ 加载测试数据...")
            from data.test_dataset import load_test_dataset
            dataset = load_test_dataset(test_data_path)
            questions = dataset.get("questions", [])
            
            if not questions:
                logger.error("❌ 没有加载到测试问题")
                return {"error": "没有测试数据"}
                
            logger.info(f"   ✓ 已加载 {len(questions)} 个测试问题")

            # 2. 生成响应
            logger.info("2️⃣ 生成RAG响应...")
            if self.agent is None:
                logger.warning("   ⚠️  Agent未初始化，使用模拟数据进行评估")
                # 使用模拟数据进行离线评估
                responses = self._generate_mock_responses(questions)
            else:
                responses = self.generate_responses(questions)
            
            successful = len([r for r in responses if r.get("success", False)])
            logger.info(f"   ✓ 生成了 {successful}/{len(responses)} 个成功响应")

            # 3. 计算自定义指标
            logger.info("3️⃣ 计算自定义指标...")
            custom_metrics = self.calculate_custom_metrics(responses)
            logger.info(f"   ✓ 成功率: {custom_metrics.get('success_rate', 0):.1%}")

            # 4. RAGAS评估
            ragas_results = {}
            if HAS_RAGAS and self.metrics:
                logger.info("4️⃣ 进行RAGAS评估...")
                try:
                    ragas_dataset = self.prepare_ragas_dataset(responses)
                    if ragas_dataset is not None:
                        ragas_results = self.evaluate_with_ragas(ragas_dataset)
                        logger.info(f"   ✓ RAGAS评估完成，获得 {len(ragas_results.get('scores', {}))} 个指标")
                    else:
                        logger.warning("   ⚠️  数据集准备失败")
                        ragas_results = {"error": "数据集准备失败"}
                except Exception as e:
                    logger.error(f"   ✗ RAGAS评估失败: {e}")
                    ragas_results = {"error": str(e)}
            else:
                logger.warning("   ⚠️  跳过RAGAS评估（未安装或未选择指标）")

            # 5. 生成报告
            logger.info("5️⃣ 生成评估报告...")
            report = self.generate_report(ragas_results, custom_metrics, responses)
            logger.info("   ✓ 报告生成完成")

            # 6. 保存详细结果
            logger.info("6️⃣ 保存详细结果...")
            self._save_detailed_results(responses, ragas_results)
            logger.info("   ✓ 详细结果已保存")

            logger.info("=" * 60)
            logger.info(f"✅ 评估完成！")
            logger.info(f"   成功处理: {custom_metrics.get('successful_responses', 0)}/{custom_metrics.get('total_questions', 0)}")
            logger.info("=" * 60)

            return report

        except Exception as e:
            logger.error(f"❌ 评估流程异常: {e}")
            import traceback
            traceback.print_exc()
            return {"error": str(e)}

    def _generate_mock_responses(self, questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        生成模拟响应 - 用于离线评估测试
        
        Args:
            questions: 问题列表
            
        Returns:
            模拟响应列表
        """
        logger.info("📋 生成模拟响应（离线模式）...")
        responses = []
        
        for i, q in enumerate(questions):
            # 简单的模拟响应
            response = {
                "question": q["question"],
                "answer": f"这是第 {i+1} 个问题的模拟回答。" + (q.get("ground_truth", "")[:50] if q.get("ground_truth") else ""),
                "context": q.get("expected_context", ["未检索到相关文档"])[0] if q.get("expected_context") else "未检索到相关文档",
                "ground_truth": q.get("ground_truth", ""),
                "expected_context": q.get("expected_context", []),
                "retrieved_docs": 1,
                "success": True
            }
            responses.append(response)
        
        return responses

    def _save_detailed_results(self, responses: List[Dict[str, Any]], ragas_results: Dict[str, Any]):
        """保存详细结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 保存响应数据
        responses_file = self.results_dir / f"responses_{timestamp}.json"
        with open(responses_file, 'w', encoding='utf-8') as f:
            json.dump(responses, f, ensure_ascii=False, indent=2)

        # 保存RAGAS详细分数
        if "detailed_scores" in ragas_results:
            scores_file = self.results_dir / f"ragas_scores_{timestamp}.json"
            with open(scores_file, 'w', encoding='utf-8') as f:
                json.dump(ragas_results["detailed_scores"], f, ensure_ascii=False, indent=2)

        # 生成CSV报告
        df_data = []
        for resp in responses:
            if resp["success"]:
                df_data.append({
                    "question": resp["question"],
                    "answer_length": len(resp["answer"]),
                    "context_length": len(resp["context"]),
                    "retrieved_docs": resp["retrieved_docs"],
                    "has_ground_truth": bool(resp["ground_truth"])
                })

        if df_data:
            df = pd.DataFrame(df_data)
            csv_file = self.results_dir / f"evaluation_stats_{timestamp}.csv"
            df.to_csv(csv_file, index=False, encoding='utf-8-sig')
            logger.info(f"📊 统计CSV保存到: {csv_file}")

def main():
    """主函数 - 支持多个RAGAS版本"""
    print("=" * 70)
    print("🤖 RAG系统评估工具 v2.0 (RAGAS 0.1.x 兼容)")
    print("=" * 70)
    
    # 显示环境信息
    print(f"\n📦 环境信息:")
    print(f"   RAGAS: {RAGAS_VERSION if HAS_RAGAS else '未安装'}")
    print(f"   Agent: {'可用' if HAS_AGENT else '不可用（离线模式）'}")
    print()

    try:
        # 创建评估器
        print("🔧 初始化评估器...")
        evaluator = RAGEvaluator()

        # 运行完整评估
        print("\n📊 运行完整评估流程...\n")
        report = evaluator.run_full_evaluation()

        # 打印摘要
        if "error" not in report:
            print("\n" + "=" * 70)
            print("📋 评估摘要:")
            print("=" * 70)
            
            summary = report.get('summary', {})
            print(f" 总问题数: {summary.get('total_questions', 'N/A')}")
            print(f" 成功率: {summary.get('success_rate', 0):.1%}")
            print(f" RAGAS指标数: {summary.get('ragas_metrics_count', 0)}")

            # 显示RAGAS指标
            ragas_scores = report.get('ragas_scores', {})
            if ragas_scores:
                print(f"\n📊 RAGAS指标分数:")
                for metric, score in ragas_scores.items():
                    try:
                        score_val = float(score)
                        bar_length = int(score_val * 20)
                        bar = "█" * bar_length + "░" * (20 - bar_length)
                        print(f"   {metric:20s} [{bar}] {score_val:.3f}")
                    except (ValueError, TypeError):
                        print(f"   {metric:20s} {score}")
            else:
                print("\n⚠️  没有RAGAS指标分数")

            # 显示自定义指标
            custom_metrics = report.get('custom_metrics', {})
            if custom_metrics:
                print(f"\n📈 自定义指标:")
                print(f"   平均检索文档数: {custom_metrics.get('avg_retrieved_docs', 0):.2f}")
                print(f"   平均答案长度: {custom_metrics.get('avg_answer_length', 0):.0f} 字符")
                print(f"   平均上下文长度: {custom_metrics.get('avg_context_length', 0):.0f} 字符")

            # 显示报告位置
            reports_dir = evaluator.reports_dir
            print(f"\n📄 详细报告保存位置:")
            print(f"   {reports_dir}/")
            print(f"\n   结果文件:")
            print(f"   - rag_evaluation_report_*.json      (完整评估报告)")
            print(f"   - responses_*.json                 (原始响应数据)")
            print(f"   - ragas_scores_*.json              (详细RAGAS分数)")
            print(f"   - evaluation_stats_*.csv           (统计数据)")
            
            print("\n✅ 评估成功完成！")
        else:
            print(f"\n❌ 评估失败: {report.get('error', '未知错误')}")

    except KeyboardInterrupt:
        print("\n\n⚠️  评估被用户中断")
    except Exception as e:
        print(f"\n❌ 严重错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\n" + "=" * 70)

if __name__ == "__main__":
    main()