# config/config_loader.py
import json
from pathlib import Path
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)

class ConfigLoader:
    """配置加载器"""

    def __init__(self):
        """初始化配置加载器"""
        self.config = {}
        # 项目根目录：config_loader.py 的父目录的父目录
        self.project_root = Path(__file__).parent.parent

    def load_json(self, config_file: str) -> Dict[str, Any]:
        """加载JSON配置"""
        try:
            # 如果是相对路径，则相对于当前文件所在目录
            if not Path(config_file).is_absolute():
                config_file = Path(__file__).parent / config_file
            with open(config_file, 'r', encoding='utf-8') as f:
                self.config = json.load(f)
                return self.config
        except Exception as e:
            logger.error(f"❌ JSON配置加载失败 {config_file}: {e}")
            raise

    def get(self, key: str, default: Any = None) -> Any:
        """获取配置值，自动解析以 / 开头的路径"""
        value = self.config.get(key, default)
        if value is None:
            return default
        
        # 如果是字符串且以 / 开头，则视为路径，解析为绝对路径
        if isinstance(value, str) and value.startswith("/"):
            return str(self.project_root / value.lstrip("/"))
        
        return value


loader = ConfigLoader()
loader.load_json("agent_config.json")

