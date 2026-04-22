# 快速测试环境是否安装了required的依赖

required = ["pymilvus", "langchain-community", "langchain-text-splitters"]
missing = []

for pkg in required:
    try:
        __import__(pkg.replace('-', '_'))
    except ImportError:
        missing.append(pkg)

if missing:
    logger.error(f"缺少依赖: {missing}")
    logger.info("安装: pip install pymilvus[model] langchain-community langchain-text-splitters")
    