"""
MuJoCo 安装与基础运行验证脚本
"""
import sys

try:
    import mujoco
    print(f"✅ MuJoCo 安装成功，当前版本: {mujoco.__version__}")
except ImportError:
    print("❌ MuJoCo 未安装，请运行: pip install mujoco")
    sys.exit(1)

def test_mujoco_basic():
    # 一个极简的 free-fall 球体验证
    xml = """
    <mujoco>
      <worldbody>
        <light name="top" pos="0 0 1" dir="0 0 -1" />
        <geom name="floor" type="plane" size="1 1 .05" rgba=".8 .9 .8 1"/>
        <body name="ball" pos="0 0 1">
          <joint name="ball_j" type="free"/>
          <geom name="ball_g" type="sphere" size=".1" rgba=".8 .1 .1 1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    
    # 避免在较旧版本的 mujoco API 中报错，这里只做最基础的加载测试
    try:
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_step(model, data)
        print("✅ MuJoCo 物理引擎加载XML及 Step() 运行正常。")
    except Exception as e:
        print(f"❌ MuJoCo 运行测试失败: {e}")
        raise

if __name__ == "__main__":
    test_mujoco_basic()
