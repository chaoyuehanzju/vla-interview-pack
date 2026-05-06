"""
PushT 环境基础验证脚本

依赖: pip install gym-pusht
"""
import sys

try:
    import gymnasium as gym
    import gym_pusht
except ImportError:
    print("❌ gymnasium 或 gym_pusht 未安装。请运行:\n pip install gymnasium gym-pusht")
    sys.exit(1)

def test_pusht_env():
    # 创建 PushT 环境 (gymnasium API)
    env = gym.make('gym_pusht/PushT-v0')
    obs, info = env.reset()
    
    print("✅ PushT-v0 环境加载成功！")
    print(f"初始观察空间维度: {obs['image'].shape if 'image' in obs else type(obs)}")
    
    # 模拟输入几个 step (gymnasium API: 5-tuple)
    for _ in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
            
    print("✅ PushT 前向 step() 运行正常。")
    env.close()

if __name__ == "__main__":
    test_pusht_env()