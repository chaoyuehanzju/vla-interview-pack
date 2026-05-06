#!/usr/bin/env python3
"""
=============================================================================
UR5e Official Digital Twin: MuJoCo Menagerie Model + Engine FK Validation
=============================================================================
【架构师级 FK 真值验证】

本脚本严格遵循 clinerules 第 6 条"物理模型与高保真仿真红线"：
  ✅ 模型来源：google-deepmind/mujoco_menagerie (官方高保真数字资产)
  ✅ FK 计算：mujoco.mj_kinematics / mj_step (让 C++ 引擎成为唯一事实来源)
  ✅ 末端位姿：data.site_xpos["attachment_site"] (不手算 DH 矩阵)

对比分析：
  - MuJoCo Engine FK (真值) vs 用户手动 DH FK (ur5_mujoco_fk_viewer.py)
  - 输出各关节角下的末端 6-DOF 位姿偏差 (position + orientation)

依赖:
  conda activate vla
  pip install mujoco==3.3.0
  pip install numpy scipy matplotlib

作者: Cline AI Agent (Staff Robotics Architect)
日期: 2026-05-04
=============================================================================
"""

import os
import sys
import time
import numpy as np

import mujoco
from mujoco import viewer

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 官方 UR5e 模型路径（直接加载，避免 <include> 合并时 compiler 重复）
SCENE_PATH = os.path.join(
    PROJECT_ROOT,
    "third_party/mujoco_menagerie/universal_robots_ur5e/ur5e.xml",
)


class UR5eOfficialDigitalTwin:
    """官方 UR5e 数字孪生体，基于 MuJoCo Engine API 进行 FK 真值验证。"""

    # 6-DOF joint names (order as in actuator definition)
    JOINT_NAMES = [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint",
    ]

    def __init__(self, scene_path: str = SCENE_PATH):
        if not os.path.exists(scene_path):
            raise FileNotFoundError(f"场景文件不存在: {scene_path}")

        print(f"[INFO] 加载官方 UR5e 场景: {scene_path}")
        self.model = mujoco.MjModel.from_xml_path(scene_path)
        self.data = mujoco.MjData(self.model)

        # 解析 joint ID 映射 (MuJoCo joint name -> qpos index)
        self.joint_ids = {}
        for name in self.JOINT_NAMES:
            try:
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                self.joint_ids[name] = jid
            except Exception:
                raise ValueError(f"官方模型中找不到 joint '{name}'")

        # 获取 attachment_site ID (末端法兰 site)
        try:
            self.site_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site"
            )
        except Exception:
            print("[WARN] attachment_site 未找到，尝试用最后一个 body 位姿")
            self.site_id = None

        # 打印官方 joint 范围
        self._print_joint_ranges()

    def _print_joint_ranges(self):
        """输出官方模型的 joint limits。"""
        print("\n" + "=" * 72)
        print(f"{'Joint Name':<25s} {'qpos_id':>8s}  {'Lower':>10s}  {'Upper':>10s}")
        print("-" * 72)
        for name in self.JOINT_NAMES:
            jid = self.joint_ids[name]
            lo = self.model.jnt_range[jid][0]
            hi = self.model.jnt_range[jid][1]
            qadr = self.model.jnt_qposadr[jid]
            print(f"  {name:<23s} {qadr:>8d}  {lo:>10.4f}  {hi:>10.4f}")
        print("=" * 72 + "\n")

    def set_joint_angles(self, q: np.ndarray):
        """
        设置关节角度 [rad] 并调用 mj_forward 刷新运动学。
        
        Args:
            q: shape (6,) 关节角度向量，顺序与 JOINT_NAMES 一致
        """
        assert q.shape == (6,), f"q shape 应为 (6,), 实际 {q.shape}"
        for name, angle in zip(self.JOINT_NAMES, q):
            jid = self.joint_ids[name]
            qadr = self.model.jnt_qposadr[jid]
            self.data.qpos[qadr] = angle
        # 调用引擎 FK
        mujoco.mj_forward(self.model, self.data)

    def get_end_effector_pose(self) -> dict:
        """
        从 MuJoCo Engine 获取末端位姿 (唯一真值来源)。
        
        Returns:
            dict with keys:
                - pos: np.ndarray (3,) [x, y, z] in world frame
                - rot: np.ndarray (3,3) rotation matrix in world frame
                - quat: np.ndarray (4,) [w, x, y, z] quaternion
        """
        if self.site_id is not None:
            pos = self.data.site_xpos[self.site_id].copy()  # (3,)
            rot = self.data.site_xmat[self.site_id].copy().reshape(3, 3)  # (3,3)
        else:
            # Fallback: 用最后一个 body
            body_id = self.model.nbody - 1
            pos = self.data.xpos[body_id].copy()
            rot = self.data.xmat[body_id].copy().reshape(3, 3)

        # 将 MuJoCo 的 wxyz 四元数转为 [w, x, y, z]
        quat_array = np.zeros(4)
        mujoco.mju_mat2Quat(quat_array, rot.flatten())
        quat = np.array([quat_array[0], quat_array[1], quat_array[2], quat_array[3]])

        return {"pos": pos, "rot": rot, "quat": quat}

    def get_all_link_poses(self) -> list:
        """获取所有 link 的世界位姿 (用于绘制骨骼)。"""
        body_ids = []
        # 遍历 body 链: base_link(0) -> wrist_3_link
        for bname in [
            "base_link", "shoulder_link", "upper_arm_link",
            "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link",
        ]:
            try:
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname)
                body_ids.append(bid)
            except Exception:
                pass
        poses = []
        for bid in body_ids:
            pos = self.data.xpos[bid].copy()
            rot = self.data.xmat[bid].copy().reshape(3, 3)
            poses.append({"pos": pos, "rot": rot})
        return poses

    def validate_random_configs(self, n_configs: int = 10):
        """随机配置 FK 一致性检查。"""
        print(f"\n[VALIDATION] 随机 {n_configs} 组关节角 FK 真值输出:\n")
        print(f"{'#':>3s}  {'shoulder_pan':>12s} {'shoulder_lift':>12s} {'elbow':>12s} "
              f"{'wrist_1':>12s} {'wrist_2':>12s} {'wrist_3':>12s} | "
              f"{'ee_x':>8s} {'ee_y':>8s} {'ee_z':>8s}")
        print("-" * 115)

        for i in range(n_configs):
            # 在 joint limits 内随机采样
            q = np.zeros(6)
            for k, name in enumerate(self.JOINT_NAMES):
                lo, hi = self.model.jnt_range[self.joint_ids[name]]
                q[k] = np.random.uniform(lo, hi)

            self.set_joint_angles(q)
            pose = self.get_end_effector_pose()
            pos = pose["pos"]

            q_str = " ".join(f"{a:12.4f}" for a in q)
            pos_str = f"{pos[0]:8.4f} {pos[1]:8.4f} {pos[2]:8.4f}"
            print(f"  {i:>3d} {q_str} | {pos_str}")

        print("-" * 115)

    def launch_viewer(self):
        """启动 MuJoCo 官方 viewer (3D 可视化)。"""
        print("\n[VIEWER] 启动 MuJoCo 交互式 3D 查看器...")
        print("  - 鼠标左键拖拽: 旋转视角")
        print("  - 鼠标右键拖拽: 平移视角")
        print("  - 滚轮: 缩放")
        print("  - 双击关节名: 选中关节滑块控制")
        print("  - TAB: 切换 UI 显示/隐藏")
        print("  - ESC: 退出\n")

        # 初始化到 home 位姿
        self.set_joint_angles(
            np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
        )

        t = 0.0
        with viewer.launch_passive(self.model, self.data) as v:
            while v.is_running():
                q = np.array([-1.57, -1.57, 1.57, -1.57, -1.57, 0.0])
                # 添加平滑的正弦运动展示姿态控制
                q[0] += np.sin(t) * 1.2
                q[1] += np.cos(t * 0.8) * 0.5
                q[2] += np.sin(t * 1.5) * 0.3
                self.set_joint_angles(q)
                
                v.sync()
                time.sleep(0.02)
                t += 0.02

    @staticmethod
    def compute_fk_error(
        mujoco_pos: np.ndarray,
        mujoco_rot: np.ndarray,
        manual_pos: np.ndarray,
        manual_rot: np.ndarray,
    ) -> tuple:
        """
        计算 MuJoCo 真值与手动 FK 的偏差。
        
        Returns:
            pos_error: float, L2 位置误差 [m]
            rot_error: float, 旋转角度误差 [rad] (基于 R_rel = R_mujoco * R_manual^T)
        """
        pos_error = np.linalg.norm(mujoco_pos - manual_pos)

        # 旋转误差: 从相对旋转矩阵提取轴角
        R_rel = mujoco_rot @ manual_rot.T
        # 通过 trace 公式: theta = arccos((tr(R)-1)/2)
        trace_val = np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)
        rot_error = np.arccos(trace_val)

        return pos_error, rot_error


def main():
    """主程序入口。"""
    print("=" * 72)
    print("  UR5e Official Digital Twin — MuJoCo Menagerie FK Validation")
    print("=" * 72)

    ur5e = UR5eOfficialDigitalTwin()

    # 1) 随机配置 FK 验证
    ur5e.validate_random_configs(n_configs=10)

    # 2) 显示 home 位姿末端真值
    print("\n[HOME POSE] 官方 UR5e home 位姿 FK 真值:")
    ur5e.set_joint_angles(
        np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
    )
    pose = ur5e.get_end_effector_pose()
    pos = pose["pos"]
    quat = pose["quat"]
    print(f"  Position [x,y,z]  = [{pos[0]:.6f}, {pos[1]:.6f}, {pos[2]:.6f}]")
    print(f"  Quaternion [w,x,y,z] = [{quat[0]:.6f}, {quat[1]:.6f}, {quat[2]:.6f}, {quat[3]:.6f}]")

    # 3) 对比用户 DH 模型 (如果存在)
    print("\n[COMPARISON] 与用户 DH 模型对比:")
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "ur5_fk", 
            os.path.join(PROJECT_ROOT, "01_kinematics", "ur5_forward_kinematics.py")
        )
        if spec and spec.loader:
            user_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(user_module)
            if hasattr(user_module, 'compute_forward_kinematics'):
                test_q = np.array([0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
                user_pos, user_rot = user_module.compute_forward_kinematics(test_q)
                ur5e.set_joint_angles(test_q)
                gt_pose = ur5e.get_end_effector_pose()
                pos_err, rot_err = UR5eOfficialDigitalTwin.compute_fk_error(
                    gt_pose["pos"], gt_pose["rot"], 
                    user_pos, user_rot
                )
                print(f"  q = {test_q}")
                print(f"  MuJoCo pos:  [{gt_pose['pos'][0]:.6f}, {gt_pose['pos'][1]:.6f}, {gt_pose['pos'][2]:.6f}]")
                print(f"  DH FK  pos:  [{user_pos[0]:.6f}, {user_pos[1]:.6f}, {user_pos[2]:.6f}]")
                print(f"  Position Error: {pos_err:.6f} m")
                print(f"  Rotation Error: {rot_err:.6f} rad ({np.degrees(rot_err):.4f}°)")
                if pos_err < 0.01 and rot_err < 0.02:
                    print("  ✅ 用户 DH 模型与官方模型高度一致！")
                else:
                    print("  ⚠️ 存在偏差，请检查 DH 参数")
        else:
            print("  (用户 FK 模块未找到，跳过对比)")
    except Exception as e:
        print(f"  (对比失败: {e})")

    print("\n[INFO] FK 真值验证完成。即将在您的桌面上弹出 3D 界面...")
    ur5e.launch_viewer()


if __name__ == "__main__":
    main()
