#!/usr/bin/env python3
"""
RRT 路径规划仿真脚本
=====================
在 UR5 关节空间中实现 RRT 和 RRT* 算法，并在 MuJoCo 中可视化。

演示: 关节空间RRT -> 碰撞检测 -> 路径平滑 -> 执行
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import time
from collections import namedtuple

try:
    import mujoco
    import mujoco.viewer
    HAS_MUJOCO = True
except ImportError:
    HAS_MUJOCO = False

from simulate_kinematics import (
    JOINT_LIMITS, MUJOCO_ACTUATORS, OFFICIAL_UR5E_XML, ur5_forward_kinematics,
)


MUJOCO_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]


# 简单的球体障碍物定义
Obstacle = namedtuple('Obstacle', ['center', 'radius'])


class UR5CollisionChecker:
    """UR5 碰撞检测器 (简化版，使用球体包围盒)"""
    
    def __init__(self, obstacles=None):
        """
        参数:
            obstacles: 障碍物列表，每个障碍物为 {'center': [x,y,z], 'radius': r}
        """
        self.obstacles = obstacles or []
        
        # UR5 简化碰撞球体 (相对于基座)
        self.link_radii = [
            0.07,  # base - 不检查
            0.06,  # shoulder
            0.05,  # upper arm
            0.04,  # forearm
            0.03,  # wrist1
            0.03,  # wrist2
            0.02,  # wrist3
        ]
    
    def check_collision(self, q):
        """
        检查给定关节角度下是否发生碰撞。
        
        返回: (is_collision, details)
        """
        # 获取所有关节位置
        T = np.eye(4)
        positions = [T[:3, 3].copy()]
        
        a = np.array([0, -0.425, -0.39225, 0, 0, 0])
        alpha = np.array([np.pi/2, 0, 0, np.pi/2, -np.pi/2, 0])
        d = np.array([0.089159, 0, 0, 0.10915, 0.09465, 0.0823])
        
        for i in range(6):
            ct, st = np.cos(q[i]), np.sin(q[i])
            ca, sa = np.cos(alpha[i]), np.sin(alpha[i])
            T_i = np.array([
                [ct, -st*ca,  st*sa, a[i]*ct],
                [st,  ct*ca, -ct*sa, a[i]*st],
                [0,   sa,     ca,    d[i]   ],
                [0,   0,      0,     1      ],
            ])
            T = T @ T_i
            positions.append(T[:3, 3].copy())
        
        # 检查每个连杆与障碍物
        for obs in self.obstacles:
            obs_center = np.array(obs.center)
            obs_radius = obs.radius
            
            for i in range(len(positions)):
                link_radius = self.link_radii[i]
                dist = np.linalg.norm(positions[i] - obs_center)
                if dist < (obs_radius + link_radius):
                    return True, f"连杆{i}与障碍物碰撞 (dist={dist:.3f})"
        
        # 检查自碰撞 (简化: 相邻连杆跳过)
        for i in range(len(positions)):
            for j in range(i+2, len(positions)):
                dist = np.linalg.norm(positions[i] - positions[j])
                min_dist = self.link_radii[i] + self.link_radii[j]
                if dist < min_dist * 0.8:  # 80% 安全裕度
                    return True, f"自碰撞: 连杆{i}-{j} (dist={dist:.3f})"
        
        return False, "安全"


class RRTPlanner:
    """RRT 路径规划器 (关节空间)"""
    
    def __init__(self, collision_checker, joint_limits=None):
        self.cc = collision_checker
        self.limits = joint_limits or JOINT_LIMITS
        self.nodes = []  # list of q vectors
        self.parents = []  # parent indices
        self.costs = []  # cost from start
    
    def _random_config(self):
        """生成随机关节配置 (带偏置)"""
        q_rand = np.zeros(6)
        for i in range(6):
            q_rand[i] = np.random.uniform(self.limits[i, 0], self.limits[i, 1])
        return q_rand
    
    def _nearest_neighbor(self, q):
        """找到最近的节点"""
        distances = [np.linalg.norm(q - node) for node in self.nodes]
        return np.argmin(distances)
    
    def _steer(self, q_from, q_to, step_size=0.3):
        """从 q_from 向 q_to 方向步进"""
        direction = q_to - q_from
        dist = np.linalg.norm(direction)
        if dist <= step_size:
            return q_to.copy()
        return q_from + (direction / dist) * step_size
    
    def _extend(self, q_rand, step_size=0.3):
        """RRT 扩展一步"""
        nearest_idx = self._nearest_neighbor(q_rand)
        q_new = self._steer(self.nodes[nearest_idx], q_rand, step_size)
        
        # 碰撞检测
        is_collision, _ = self.cc.check_collision(q_new)
        if is_collision:
            return None
        
        self.nodes.append(q_new)
        self.parents.append(nearest_idx)
        return len(self.nodes) - 1
    
    def plan(self, q_start, q_goal, max_iter=2000, step_size=0.3,
             goal_sample_rate=0.05, goal_tolerance=0.2):
        """
        RRT 路径规划。
        
        返回:
            path: 从起点到终点的关节角度列表
            success: 是否找到路径
        """
        self.nodes = [q_start.copy()]
        self.parents = [-1]
        
        goal_reached = False
        goal_node_idx = -1
        
        for iteration in range(max_iter):
            # 带目标偏置的采样
            if np.random.random() < goal_sample_rate:
                q_rand = q_goal.copy()
            else:
                q_rand = self._random_config()
            
            new_idx = self._extend(q_rand, step_size)
            
            if new_idx is not None:
                # 检查是否到达目标
                if np.linalg.norm(self.nodes[new_idx] - q_goal) < goal_tolerance:
                    goal_reached = True
                    goal_node_idx = new_idx
                    break
        
        if goal_reached:
            # 回溯构建路径
            path = []
            idx = goal_node_idx
            while idx >= 0:
                path.append(self.nodes[idx].copy())
                idx = self.parents[idx]
            path.reverse()
            
            # 路径平滑 (简单移动平均)
            smooth_path = self._smooth_path(path)
            
            return smooth_path, True, iteration
        else:
            return [], False, iteration
    
    def _smooth_path(self, path, window=3):
        """路径平滑处理"""
        if len(path) <= window:
            return path
        
        smooth = []
        # 保持起点和终点
        smooth.append(path[0])
        
        for i in range(1, len(path) - 1):
            start_idx = max(0, i - window // 2)
            end_idx = min(len(path), i + window // 2 + 1)
            segment = np.array(path[start_idx:end_idx])
            avg = np.mean(segment, axis=0)
            
            # 检查平滑后的配置是否碰撞
            is_collision, _ = self.cc.check_collision(avg)
            if not is_collision:
                smooth.append(avg)
            else:
                smooth.append(path[i])
        
        smooth.append(path[-1])
        return smooth


class RRTStarPlanner(RRTPlanner):
    """RRT* 路径规划器 (渐进最优)"""
    
    def __init__(self, collision_checker, joint_limits=None, neighbor_radius=0.8):
        super().__init__(collision_checker, joint_limits)
        self.neighbor_radius = neighbor_radius
        self.costs = []
    
    def _near_neighbors(self, q_new_idx, radius):
        """返回半径内的邻近节点索引"""
        q_new = self.nodes[q_new_idx]
        neighbors = []
        for i in range(len(self.nodes) - 1):  # 排除新节点
            if np.linalg.norm(q_new - self.nodes[i]) < radius:
                neighbors.append(i)
        return neighbors
    
    def _cost(self, idx):
        """计算节点的累积代价"""
        cost = 0
        current = idx
        while self.parents[current] >= 0:
            cost += np.linalg.norm(
                self.nodes[current] - self.nodes[self.parents[current]]
            )
            current = self.parents[current]
        return cost
    
    def plan(self, q_start, q_goal, max_iter=2000, step_size=0.3,
             goal_sample_rate=0.05, goal_tolerance=0.2):
        """RRT* 规划 (带重连接)"""
        self.nodes = [q_start.copy()]
        self.parents = [-1]
        self.costs = [0.0]
        
        goal_node_idx = -1
        radius = self.neighbor_radius
        
        for iteration in range(max_iter):
            # 采样
            if np.random.random() < goal_sample_rate:
                q_rand = q_goal.copy()
            else:
                q_rand = self._random_config()
            
            # 最近邻
            nearest_idx = self._nearest_neighbor(q_rand)
            q_new = self._steer(self.nodes[nearest_idx], q_rand, step_size)
            
            # 碰撞检测
            is_collision, _ = self.cc.check_collision(q_new)
            if is_collision:
                continue
            
            # 添加新节点
            q_new_idx = len(self.nodes)
            self.nodes.append(q_new)
            
            # 寻找邻近节点
            neighbors = self._near_neighbors(q_new_idx, radius)
            
            # 选择最优父节点 (最小代价)
            best_parent = nearest_idx
            best_cost = self.costs[nearest_idx] + np.linalg.norm(
                q_new - self.nodes[nearest_idx]
            )
            
            for neighbor_idx in neighbors:
                potential_cost = self.costs[neighbor_idx] + np.linalg.norm(
                    q_new - self.nodes[neighbor_idx]
                )
                if potential_cost < best_cost:
                    # 检查连接路径上是否有碰撞
                    best_parent = neighbor_idx
                    best_cost = potential_cost
            
            self.parents.append(best_parent)
            self.costs.append(best_cost)
            
            # 重连接: 更新邻近节点的父节点
            for neighbor_idx in neighbors:
                potential_cost = best_cost + np.linalg.norm(
                    q_new - self.nodes[neighbor_idx]
                )
                if potential_cost < self.costs[neighbor_idx]:
                    # 更新父节点
                    self.parents[neighbor_idx] = q_new_idx
                    self.costs[neighbor_idx] = potential_cost
            
            # 检查是否到达目标
            if np.linalg.norm(q_new - q_goal) < goal_tolerance:
                goal_node_idx = q_new_idx
                break
        
        if goal_node_idx >= 0:
            # 回溯
            path = []
            idx = goal_node_idx
            while idx >= 0:
                path.append(self.nodes[idx].copy())
                idx = self.parents[idx]
            path.reverse()
            return self._smooth_path(path), True, iteration
        else:
            return [], False, iteration


def visualize_rrt(rrt, q_start, q_goal, path, obstacles, title="RRT Planning"):
    """可视化 RRT 规划结果"""
    fig = plt.figure(figsize=(18, 6))
    
    # 1. RRT 树 (取前 2 维或 PCA)
    ax1 = fig.add_subplot(1, 3, 1)
    nodes = np.array(rrt.nodes)
    if len(nodes) > 1:
        # 用 t-SNE 类似的简化: 取最大方差的 2 维
        # 这里简化为取 J1-J2 投影
        ax1.scatter(nodes[:, 0], nodes[:, 1], c='blue', s=2, alpha=0.3, label='RRT Tree')
        
        # 绘制边
        for i in range(1, len(rrt.parents)):
            if rrt.parents[i] >= 0:
                ax1.plot(
                    [nodes[i, 0], nodes[rrt.parents[i], 0]],
                    [nodes[i, 1], nodes[rrt.parents[i], 1]],
                    'b-', alpha=0.1, linewidth=0.5
                )
    
    ax1.scatter(*q_start[:2], c='g', s=100, marker='o', label='Start', zorder=5)
    ax1.scatter(*q_goal[:2], c='r', s=100, marker='*', label='Goal', zorder=5)
    
    if path:
        path_arr = np.array(path)
        ax1.plot(path_arr[:, 0], path_arr[:, 1], 'r-', linewidth=2.5, label='Path')
    
    ax1.set_xlabel('J1 (rad)')
    ax1.set_ylabel('J2 (rad)')
    ax1.set_title(f'{title}\nJ1-J2 Projection ({len(rrt.nodes)} nodes)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 关节轨迹
    ax2 = fig.add_subplot(1, 3, 2)
    if path:
        path_arr = np.array(path)
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
        for j in range(6):
            ax2.plot(np.degrees(path_arr[:, j]), color=colors[j], 
                    linewidth=1.5, label=f'J{j+1}')
        ax2.set_xlabel('Waypoint')
        ax2.set_ylabel('Joint Angle (deg)')
        ax2.set_title('Joint Trajectory')
        ax2.legend(ncol=3)
        ax2.grid(True, alpha=0.3)
    
    # 3. 末端执行器空间路径
    ax3 = fig.add_subplot(1, 3, 3, projection='3d')
    if path:
        ee_positions = []
        for q in path:
            T, _, _ = ur5_forward_kinematics(q)
            ee_positions.append(T[:3, 3])
        ee_positions = np.array(ee_positions)
        
        ax3.plot(ee_positions[:, 0], ee_positions[:, 1], ee_positions[:, 2], 
                'b-', linewidth=2, label='EE Path')
        ax3.scatter(*ee_positions[0], c='g', s=80, marker='o', label='Start')
        ax3.scatter(*ee_positions[-1], c='r', s=80, marker='*', label='Goal')
        
        # 障碍物
        for obs in obstacles:
            u = np.linspace(0, 2*np.pi, 20)
            v = np.linspace(0, np.pi, 20)
            x = obs.center[0] + obs.radius * np.outer(np.cos(u), np.sin(v))
            y = obs.center[1] + obs.radius * np.outer(np.sin(u), np.sin(v))
            z = obs.center[2] + obs.radius * np.outer(np.ones_like(u), np.cos(v))
            ax3.plot_surface(x, y, z, color='red', alpha=0.3)
    
    ax3.set_xlabel('X (m)')
    ax3.set_ylabel('Y (m)')
    ax3.set_zlabel('Z (m)')
    ax3.set_title('End-Effector Space')
    ax3.legend()
    
    plt.tight_layout()
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs')
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'rrt_planning.png'), dpi=150, bbox_inches='tight')
    plt.show()


def demo_rrt_mujoco(scene_path=None):
    """在 MuJoCo 中执行 RRT 规划结果"""
    if not HAS_MUJOCO:
        return
    
    if scene_path is None:
        scene_path = OFFICIAL_UR5E_XML
    
    if not os.path.exists(scene_path):
        print(f"❌ 场景文件不存在: {scene_path}")
        return
    
    print(f"\n🚀 在 MuJoCo 中执行 RRT 路径...")
    
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)
    
    # 添加障碍物 (通过直接修改)
    # MuJoCo 标准方式是在 XML 中定义，这里简化处理
    
    # 目标关节配置
    q_start = np.array([0.0, -1.2, 1.5, -1.5, -1.5, 0.0])
    q_goal = np.array([1.0, -1.0, 1.0, -0.5, -1.0, 0.5])
    
    # 障碍物
    obstacles = [
        Obstacle(np.array([0.3, 0.2, 0.3]), 0.1),
        Obstacle(np.array([0.1, -0.3, 0.2]), 0.08),
    ]
    
    cc = UR5CollisionChecker(obstacles)
    rrt = RRTStarPlanner(cc)
    
    print("规划中...")
    path, success, iterations = rrt.plan(q_start, q_goal, max_iter=3000)
    
    if not success:
        print("❌ 规划失败")
        return
    
    print(f"✅ 路径找到: {len(path)} 个路标点 (迭代 {iterations} 次)")
    
    # 执行路径
    with mujoco.viewer.launch_passive(model, data) as viewer:
        path_idx = 0
        path_timer = 0
        
        while viewer.is_running() and path_idx < len(path):
            target = path[path_idx]
            
            # 发送控制命令
            for j in range(6):
                actuator_id = model.actuator(MUJOCO_ACTUATORS[j]).id
                data.ctrl[actuator_id] = target[j]
            
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(model.opt.timestep)
            
            # 检查是否接近目标
            current_q = np.array([data.joint(MUJOCO_JOINTS[j]).qpos[0] for j in range(6)])
            if np.linalg.norm(current_q - target) < 0.05:
                path_idx += 1
                if path_idx % 20 == 0:
                    print(f"  进度: {path_idx}/{len(path)}")


def main():
    """主函数"""
    print("="*70)
    print("  UR5 关节空间 RRT/RRT* 路径规划")
    print("="*70)
    
    # 定义障碍物
    obstacles = [
        Obstacle(np.array([0.3, 0.2, 0.3]), 0.12),
        Obstacle(np.array([0.1, -0.3, 0.25]), 0.08),
        Obstacle(np.array([-0.2, 0.1, 0.2]), 0.06),
    ]
    
    print(f"\n障碍物: {len(obstacles)} 个")
    for i, obs in enumerate(obstacles):
        print(f"  障碍物{i+1}: center={obs.center}, radius={obs.radius:.2f}m")
    
    # 碰撞检测器
    cc = UR5CollisionChecker(obstacles)
    
    # 起点和终点
    q_start = np.array([0.0, -1.2, 1.5, -1.5, -1.5, 0.0])
    q_goal = np.array([1.0, -1.0, 1.0, -0.5, -1.0, 0.5])
    
    print(f"\n起点 (deg): {np.degrees(q_start)}")
    print(f"终点 (deg): {np.degrees(q_goal)}")
    
    # RRT 规划
    print(f"\n--- RRT 基础规划 ---")
    rrt_basic = RRTPlanner(cc)
    path_basic, success, iters = rrt_basic.plan(q_start, q_goal, max_iter=2000)
    print(f"结果: {'✅ 成功' if success else '❌ 失败'} ({iters} 次迭代, {len(path_basic)} 个路标点)")
    
    # RRT* 规划
    print(f"\n--- RRT* 渐进最优规划 ---")
    rrt_star = RRTStarPlanner(cc, neighbor_radius=0.6)
    path_star, success, iters = rrt_star.plan(q_start, q_goal, max_iter=3000)
    print(f"结果: {'✅ 成功' if success else '❌ 失败'} ({iters} 次迭代, {len(path_star)} 个路标点)")
    
    # 可视化
    if path_star:
        visualize_rrt(rrt_star, q_start, q_goal, path_star, obstacles, "RRT* Planning")
    
    # MuJoCo 可视化
    if '--view' in sys.argv:
        demo_rrt_mujoco()
    else:
        print(f"\n💡 运行可视化: python scripts/simulate_rrt.py --view")


if __name__ == "__main__":
    main()
