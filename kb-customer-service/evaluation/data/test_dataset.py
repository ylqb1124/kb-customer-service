# /home/yl/remote-service/kb-customer-service/evaluation/data/test_dataset.py
"""
创建测试数据集
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
from typing import List, Dict, Any


# 测试数据（扫地机器人客服场景）
TEST_QUESTIONS = [
    {
        "question": "扫地机器人怎么使用？",
        "ground_truth": "开机后，按启动键开始清扫。可以通过APP设置清扫模式、预约清扫时间。首次使用建议先充电。",
        "expected_context": ["使用说明", "操作指南", "首次使用"]
    },
    {
        "question": "充电桩怎么安装？",
        "ground_truth": "充电桩应安装在平整地面，距离墙面至少30cm，避免阳光直射和潮湿环境。连接电源后，指示灯亮起表示正常。",
        "expected_context": ["安装位置", "注意事项", "电源连接"]
    },
    {
        "question": "故障代码E01是什么意思？",
        "ground_truth": "E01表示主刷缠绕或卡住。请关闭电源，清理主刷上的毛发和杂物，重启机器。",
        "expected_context": ["故障代码", "主刷清理", "重启方法"]
    },
    {
        "question": "扫地机器人可以扫地毯吗？",
        "ground_truth": "可以。大多数扫地机器人具有地毯增压模式，遇到地毯会自动增加吸力。建议使用防缠绕主刷。",
        "expected_context": ["地毯清扫", "增压模式", "主刷类型"]
    },
    {
        "question": "如何更换边刷？",
        "ground_truth": "关闭电源，逆时针旋转边刷即可取下。安装新边刷时，顺时针旋转直到卡紧。建议每3-6个月更换一次。",
        "expected_context": ["边刷更换", "维护周期", "操作步骤"]
    },
    {
        "question": "APP连接失败怎么办？",
        "ground_truth": "1.检查WiFi连接；2.重启机器和路由器；3.确保APP版本最新；4.重置网络设置（长按WiFi键5秒）。",
        "expected_context": ["网络连接", "故障排除", "APP设置"]
    },
    {
        "question": "扫地机器人多久清理一次尘盒？",
        "ground_truth": "建议每次清扫后清理尘盒，或当尘盒满时清理。长期不清理会影响吸力。",
        "expected_context": ["尘盒清理", "维护频率", "清洁建议"]
    },
    {
        "question": "机器人在充电座上找不到家怎么办？",
        "ground_truth": "1.确保充电座位置固定且周围1米无障碍物；2.清理充电座红外传感器；3.重启机器人重试。",
        "expected_context": ["充电座定位", "传感器清理", "故障排除"]
    },
    {
        "question": "扫地机器人能拖地吗？",
        "ground_truth": "部分型号支持拖地功能。需要安装水箱和拖布，设置合适的出水量。注意：地毯区域建议关闭拖地。",
        "expected_context": ["拖地功能", "水箱安装", "使用限制"]
    },
    {
        "question": "如何设置虚拟墙？",
        "ground_truth": "在APP地图编辑中，绘制虚拟墙区域。机器人将不会进入该区域。物理虚拟墙需放置在禁止进入区域前。",
        "expected_context": ["虚拟墙设置", "禁区管理", "APP操作"]
    }
]

def create_test_dataset(output_path: str = None):
    """
    创建测试数据集

    Args:
        output_path: 输出文件路径
    """
    if output_path is None:
        from  config.eval_config import get_config
        config = get_config()
        data_dir = config["paths"]["data_dir"]
        output_path = str(Path(data_dir) / "test_dataset.json")

    dataset = {
        "name": "扫地机器人客服测试集",
        "description": "用于评估RAG客服系统的测试问题",
        "version": "1.0",
        "questions": TEST_QUESTIONS
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    print(f"✅ 测试数据集创建完成: {output_path}")
    print(f" 问题数量: {len(TEST_QUESTIONS)}")

    return output_path

def load_test_dataset(file_path: str = None):
    """
    加载测试数据集

    Args:
        file_path: 数据集文件路径
    """
    if file_path is None:
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from config.eval_config import get_config
        config = get_config()
        data_dir = config["paths"]["data_dir"]
        file_path = str(Path(data_dir) / "test_dataset.json")

    with open(file_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    return dataset

if __name__ == "__main__":
    create_test_dataset()