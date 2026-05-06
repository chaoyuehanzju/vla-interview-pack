import sys
import torch
from datasets import load_dataset
import warnings

# 临时忽略某些无关警告
warnings.filterwarnings("ignore")

def test_lerobot_dataset():
    print("======================================")
    print("🚀 测试拉取真实的 LeRobot/PushT 数据集...")
    print("======================================")
    
    try:
        # 尝试拉取真实的 pusht 数据集
        dataset = load_dataset("lerobot/pusht", split="train", trust_remote_code=True)
        print(f"✅ 成功下载并加载 lerobot/pusht!")
        print(f"✅ 数据集字段: {dataset.column_names}")
        print(f"✅ 样本总数: {len(dataset)}")
        
        # 检查第一条数据
        sample = dataset[0]
        print(f"✅ 第一条数据的 state 维度: {len(sample['observation.state'])}")
        print(f"✅ 第一条数据的 action 维度: {len(sample['action'])}")
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        print("\n提示: 如果出现网络错误，请确保终端已经配置好代理，例如:")
        print("http_proxy=http://127.0.0.1:7897 https_proxy=http://127.0.0.1:7897 python scripts/test_lerobot_dataset.py")
        sys.exit(1)

if __name__ == "__main__":
    test_lerobot_dataset()
