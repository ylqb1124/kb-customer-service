#!/usr/bin/env python3
"""
RAGAS安装测试脚本
检查RAGAS框架是否正确安装并且所有核心组件可用
"""

import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

def print_header(text):
    """打印标题"""
    print(f"\n{'=' * 70}")
    print(f"🔍 {text}")
    print(f"{'=' * 70}\n")

def print_check(msg, status, details=""):
    """打印检查结果"""
    symbol = "✅" if status else "❌"
    print(f"{symbol} {msg}")
    if details:
        print(f"   {details}")

def test_ragas_version():
    """测试RAGAS版本"""
    print_header("RAGAS版本检查")
    
    try:
        import ragas
        version = ragas.__version__
        print_check("RAGAS已安装", True, f"版本: {version}")
        
        # 检查版本
        from packaging import version as pkg_version
        v = pkg_version.parse(version)
        
        if v >= pkg_version.parse("0.1.0") and v < pkg_version.parse("0.2.0"):
            print_check("版本兼容性", True, f"RAGAS {version} (推荐)")
        elif v >= pkg_version.parse("0.0.0"):
            print_check("版本兼容性", True, f"RAGAS {version} (可能需要适配)")
        else:
            print_check("版本兼容性", False, f"版本过旧")
        
        return True
    except ImportError as e:
        print_check("RAGAS已安装", False, f"错误: {e}")
        return False

def test_core_metrics():
    """测试核心指标"""
    print_header("核心指标检查")
    
    metrics = {
        "faithfulness": "忠实度",
        "answer_relevance": "答案相关性",
        "context_relevance": "上下文相关性",
        "context_recall": "上下文召回",
        "context_precision": "上下文精确度",
    }
    
    all_loaded = True
    
    try:
        from ragas import metrics as ragas_metrics
        
        for metric_name, metric_desc in metrics.items():
            try:
                metric_obj = getattr(ragas_metrics, metric_name)
                print_check(f"{metric_desc} ({metric_name})", True, f"名称: {metric_obj.name}")
            except AttributeError:
                print_check(f"{metric_desc} ({metric_name})", False, "未找到")
                all_loaded = False
                
    except ImportError as e:
        print_check("指标加载", False, f"错误: {e}")
        all_loaded = False
    
    return all_loaded

def test_optional_metrics():
    """测试可选指标"""
    print_header("可选指标检查")
    
    optional_metrics = {
        "answer_similarity": "答案相似度",
        "answer_correctness": "答案正确性",
    }
    
    try:
        from ragas import metrics as ragas_metrics
        
        for metric_name, metric_desc in optional_metrics.items():
            try:
                metric_obj = getattr(ragas_metrics, metric_name)
                print_check(f"{metric_desc} ({metric_name})", True)
            except AttributeError:
                print_check(f"{metric_desc} ({metric_name})", False, "未找到（可选）")
                
    except ImportError as e:
        print_check("可选指标加载", False, f"错误: {e}")
    
    return True

def test_dataset():
    """测试Dataset"""
    print_header("Dataset支持检查")
    
    try:
        from datasets import Dataset
        
        # 创建测试数据集
        test_data = {
            "question": ["测试问题"],
            "answer": ["测试回答"],
            "contexts": [["测试上下文"]],
            "ground_truth": ["测试参考答案"]
        }
        
        dataset = Dataset.from_dict(test_data)
        print_check("Dataset创建", True, f"样本数: {len(dataset)}")
        print_check("Dataset格式", True, f"字段: {', '.join(dataset.column_names)}")
        
        return True
    except Exception as e:
        print_check("Dataset支持", False, f"错误: {e}")
        return False

def test_dependencies():
    """测试依赖包"""
    print_header("依赖包检查")
    
    dependencies = {
        "numpy": "科学计算",
        "pandas": "数据处理",
        "datasets": "数据集",
    }
    
    all_found = True
    
    for package, desc in dependencies.items():
        try:
            mod = __import__(package)
            version = getattr(mod, '__version__', 'unknown')
            print_check(f"{desc} ({package})", True, f"版本: {version}")
        except ImportError:
            print_check(f"{desc} ({package})", False, "未安装")
            all_found = False
    
    return all_found

def test_evaluate_function():
    """测试evaluate函数"""
    print_header("evaluate函数检查")
    
    try:
        from ragas import evaluate
        print_check("evaluate函数导入", True, f"函数: {evaluate}")
        
        # 检查函数签名
        import inspect
        sig = inspect.signature(evaluate)
        params = list(sig.parameters.keys())
        print_check("函数参数", True, f"参数: {', '.join(params[:5])}...")
        
        return True
    except Exception as e:
        print_check("evaluate函数", False, f"错误: {e}")
        return False

def test_local_config():
    """测试本地配置"""
    print_header("本地配置检查")
    
    try:
        from config.eval_config import get_config, validate_config
        
        config = get_config()
        print_check("配置加载", True, f"路径: config/eval_config.py")
        
        # 检查关键配置
        if "paths" in config:
            print_check("路径配置", True, f"数据目录: {config['paths'].get('data_dir', 'N/A')}")
        
        if "models" in config:
            print_check("模型配置", True, f"VLLM端点: {config['models'].get('vllm_endpoint', 'N/A')}")
        
        if "metrics" in config:
            enabled_metrics = sum(1 for v in config['metrics'].values() if v)
            print_check("指标配置", True, f"启用 {enabled_metrics} 个指标")
        
        # 验证配置
        is_valid = validate_config()
        print_check("配置验证", is_valid)
        
        return True
    except Exception as e:
        print_check("本地配置", False, f"错误: {e}")
        return False

def run_mock_evaluation():
    """运行模拟评估"""
    print_header("模拟评估测试")
    
    try:
        from rag_evaluator import RAGEvaluator
        from config.eval_config import get_config
        
        print("初始化评估器...")
        evaluator = RAGEvaluator()
        print_check("评估器初始化", True)
        
        print("\n生成模拟数据...")
        test_questions = [
            {
                "question": "测试问题1?",
                "ground_truth": "测试答案1",
                "expected_context": ["测试上下文1"]
            },
            {
                "question": "测试问题2?",
                "ground_truth": "测试答案2",
                "expected_context": ["测试上下文2"]
            }
        ]
        
        responses = evaluator._generate_mock_responses(test_questions)
        print_check("模拟响应生成", True, f"生成 {len(responses)} 个响应")
        
        print("\n准备RAGAS数据集...")
        dataset = evaluator.prepare_ragas_dataset(responses)
        if dataset is not None:
            print_check("数据集准备", True, f"样本数: {len(dataset)}")
        else:
            print_check("数据集准备", False, "返回None")
            return False
        
        if len(evaluator.metrics) > 0:
            print("\n运行RAGAS评估...")
            results = evaluator.evaluate_with_ragas(dataset)
            
            if "error" not in results:
                scores = results.get("scores", {})
                print_check("RAGAS评估", True, f"获得 {len(scores)} 个指标分数")
                
                if scores:
                    print("\n  指标分数:")
                    for metric, score in scores.items():
                        print(f"    • {metric}: {score:.3f}")
            else:
                print_check("RAGAS评估", False, f"错误: {results.get('error')}")
                return False
        else:
            print_check("RAGAS指标", False, "未加载任何指标")
            return False
        
        return True
        
    except Exception as e:
        print_check("模拟评估测试", False, f"错误: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主测试函数"""
    print("\n" + "=" * 70)
    print("🧪 RAGAS RAG评估框架 - 安装验证")
    print("=" * 70)
    
    results = {}
    
    # 运行所有测试
    results["版本检查"] = test_ragas_version()
    results["核心指标"] = test_core_metrics()
    results["可选指标"] = test_optional_metrics()
    results["Dataset"] = test_dataset()
    results["依赖包"] = test_dependencies()
    results["evaluate函数"] = test_evaluate_function()
    results["本地配置"] = test_local_config()
    results["模拟评估"] = run_mock_evaluation()
    
    # 输出总结
    print_header("测试总结")
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, result in results.items():
        status = "✅ 通过" if result else "❌ 失败"
        print(f"  {status}: {test_name}")
    
    print(f"\n总体: {passed}/{total} 项测试通过")
    
    if passed == total:
        print("\n" + "=" * 70)
        print("🎉 所有测试通过！框架已准备就绪。")
        print("=" * 70)
        print("\n接下来可以运行:")
        print("  python3 rag_evaluator.py")
        print("\n查看文档:")
        print("  cat RAGAS_SETUP.md")
        print()
        return 0
    else:
        print("\n" + "=" * 70)
        print("⚠️  部分测试失败，请查看上面的错误信息")
        print("=" * 70)
        print("\n建议:")
        print("  1. 检查RAGAS是否正确安装: pip show ragas")
        print("  2. 重新安装依赖: pip install -r requirements.txt")
        print("  3. 参考RAGAS_SETUP.md中的常见问题")
        print()
        return 1

if __name__ == "__main__":
    sys.exit(main())
