#!/usr/bin/env python3
"""
RRT (Rapidly-exploring Random Tree) 路径规划算法实现

经典采样基路径规划算法，适用于高维构型空间。
包括: 基础 RRT, RRT*, 双向 RRT (RRT-Connect)

面试要点:
- RRT: 随机采样+树扩展，概率完备
- RRT*: 渐进最优，通过重连(rewire)优化路径
- RRT-Connect: 两棵树交替扩展，收敛更快
"""
import numpy as np
from typing import List, Tuple, Optional, Callable
from dataclasses import dataclass
import heapq
import json
from pathlib import Path


@dataclass
class Node:
    """RRT 树节点"""
    config: np.ndarray       # 构型向量 (dof,)
    parent: Optional["Node"] = None
    cost: float = 0.0        # 从根节点到当前节点的累计代价

    def path_to_root(self) -> List[np.ndarray]:
        """回溯到根节点的路径"""
        path = []
        node = self
        while node is not None:
            path.append(node.config.copy())
            node = node.parent
        return path[::-1]  # 反转: 根→当前


class RRTPlanner:
    """RRT 路径规划器

    适用于 2D~7D 构型空间（如机械臂关节空间）
    """

    def __init__(
        self,
        state_bounds: np.ndarray,         # (dof, 2) [[min, max], ...]
        collision_checker: Callable[[np.ndarray], bool],  # True = 碰撞
        step_size: float = 0.1,           # 每次扩展步长
        max_iterations: int = 5000,       # 最大迭代次数
        goal_threshold: float = 0.05,     # 到达目标的距离阈值
        seed: Optional[int] = None,
    ):
        self.bounds = np.asarray(state_bounds)
        self.dof = len(state_bounds)
        self.collision_checker = collision_checker
        self.step_size = step_size
        self.max_iterations = max_iterations
        self.goal_threshold = goal_threshold
        self.rng = np.random.RandomState(seed)

    def _sample(self) -> np.ndarray:
        """在构型空间中均匀采样"""
        return self.rng.uniform(
            low=self.bounds[:, 0],
            high=self.bounds[:, 1],
        )

    def _nearest(self, nodes: List[Node], target: np.ndarray) -> Node:
        """找到树中离目标最近的节点"""
        distances = [np.linalg.norm(n.config - target) for n in nodes]
        return nodes[np.argmin(distances)]

    def _steer(self, from_config: np.ndarray, to_config: np.ndarray) -> np.ndarray:
        """从 from_config 向 to_config 方向扩展一个步长"""
        direction = to_config - from_config
        dist = np.linalg.norm(direction)
        if dist < self.step_size:
            return to_config.copy()
        return from_config + (direction / dist) * self.step_size

    def _is_collision_free(self, config: np.ndarray) -> bool:
        """检查构型是否无碰撞（含边界检查）"""
        if np.any(config < self.bounds[:, 0]) or np.any(config > self.bounds[:, 1]):
            return False
        return not self.collision_checker(config)

    def plan(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        goal_bias: float = 0.05,
    ) -> Optional[List[np.ndarray]]:
        """RRT 路径规划

        Args:
            start: 起始构型 (dof,)
            goal: 目标构型 (dof,)
            goal_bias: 偏向目标采样的概率

        Returns:
            成功: 构型路径列表 [start, ..., goal]
            失败: None
        """
        start = np.asarray(start, dtype=np.float64)
        goal = np.asarray(goal, dtype=np.float64)

        if not self._is_collision_free(start):
            print("RRT: 起点在碰撞中")
            return None
        if not self._is_collision_free(goal):
            print("RRT: 目标点在碰撞中")
            return None

        root = Node(config=start)
        nodes = [root]

        for _ in range(self.max_iterations):
            # 采样 (带目标偏置)
            if self.rng.rand() < goal_bias:
                sample = goal.copy()
            else:
                sample = self._sample()

            # 找最近节点
            nearest = self._nearest(nodes, sample)

            # 扩展
            new_config = self._steer(nearest.config, sample)

            # 碰撞检测
            if not self._is_collision_free(new_config):
                continue

            # 添加到树
            new_node = Node(
                config=new_config,
                parent=nearest,
                cost=nearest.cost + np.linalg.norm(new_config - nearest.config),
            )
            nodes.append(new_node)

            # 目标检测
            if np.linalg.norm(new_config - goal) < self.goal_threshold:
                # 连接到目标
                goal_node = Node(config=goal, parent=new_node)
                return goal_node.path_to_root()

        print(f"RRT: 在 {self.max_iterations} 次迭代内未找到路径")
        return None


class RRTStarPlanner(RRTPlanner):
    """RRT* 路径规划器 - 渐进最优

    在 RRT 基础上增加了重连(rewire)步骤，以渐近方式找到最优路径。
    """

    def __init__(
        self,
        state_bounds: Optional[np.ndarray] = None,
        collision_checker: Optional[Callable[[np.ndarray], bool]] = None,
        step_size: float = 0.1,
        max_iterations: int = 5000,
        goal_threshold: float = 0.05,
        seed: Optional[int] = None,
        neighbor_radius: float = 0.5,
    ):
        """创建 RRT* 规划器。

        Args:
            state_bounds: 构型空间边界 (dof, 2)。也兼容 JSON 配置路径。
            collision_checker: 碰撞检测函数，返回 True 表示碰撞。
            step_size: 单次扩展步长。
            max_iterations: 最大采样迭代次数。
            goal_threshold: 目标距离阈值。
            seed: 随机种子。
            neighbor_radius: RRT* 重连邻域半径。
        """
        if isinstance(state_bounds, (str, Path)):
            config_path = Path(state_bounds)
            with config_path.open("r", encoding="utf-8") as f:
                config = json.load(f)
            if "state_bounds" in config:
                state_bounds = np.asarray(config["state_bounds"], dtype=np.float64)
            elif "joint_limits" in config:
                state_bounds = np.asarray(
                    [
                        [joint["lower"], joint["upper"]]
                        for joint in config["joint_limits"]
                    ],
                    dtype=np.float64,
                )
            else:
                state_bounds = None
            step_size = config.get("step_size", step_size)
            max_iterations = config.get("max_iter", config.get("max_iterations", max_iterations))
            goal_threshold = config.get(
                "goal_tolerance",
                config.get("goal_threshold", goal_threshold),
            )
            neighbor_radius = config.get("neighbor_radius", neighbor_radius)
            seed = config.get("seed", seed)

        if state_bounds is None:
            state_bounds = np.array([[-np.pi, np.pi]] * 6, dtype=np.float64)
        if collision_checker is None:
            collision_checker = lambda _config: False

        super().__init__(
            state_bounds=state_bounds,
            collision_checker=collision_checker,
            step_size=step_size,
            max_iterations=max_iterations,
            goal_threshold=goal_threshold,
            seed=seed,
        )
        self.neighbor_radius = neighbor_radius

    def _near_nodes(self, nodes: List[Node], config: np.ndarray) -> List[Node]:
        """找到半径内的所有近邻节点"""
        return [n for n in nodes
                if np.linalg.norm(n.config - config) < self.neighbor_radius]

    def plan(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        goal_bias: float = 0.05,
    ) -> Optional[List[np.ndarray]]:
        """RRT* 路径规划"""
        start = np.asarray(start, dtype=np.float64)
        goal = np.asarray(goal, dtype=np.float64)

        if not self._is_collision_free(start) or not self._is_collision_free(goal):
            return None

        root = Node(config=start)
        nodes = [root]
        best_goal_node: Optional[Node] = None

        for _ in range(self.max_iterations):
            sample = goal.copy() if self.rng.rand() < goal_bias else self._sample()
            nearest = self._nearest(nodes, sample)
            new_config = self._steer(nearest.config, sample)

            if not self._is_collision_free(new_config):
                continue

            # 选择最优父节点 (从近邻中)
            neighbors = self._near_nodes(nodes, new_config)
            best_parent = nearest
            best_cost = nearest.cost + np.linalg.norm(new_config - nearest.config)

            for neighbor in neighbors:
                candidate_cost = neighbor.cost + np.linalg.norm(new_config - neighbor.config)
                if candidate_cost < best_cost and self._is_collision_free(new_config):
                    # 检查边的碰撞（简化：仅检查端点）
                    best_parent = neighbor
                    best_cost = candidate_cost

            new_node = Node(config=new_config, parent=best_parent, cost=best_cost)
            nodes.append(new_node)

            # 重连 (Rewire): 优化近邻节点的父指针
            for neighbor in neighbors:
                through_new_cost = new_node.cost + np.linalg.norm(neighbor.config - new_config)
                if through_new_cost < neighbor.cost:
                    neighbor.parent = new_node
                    neighbor.cost = through_new_cost

            # 目标检测
            dist_to_goal = np.linalg.norm(new_config - goal)
            if dist_to_goal < self.goal_threshold:
                goal_node = Node(config=goal, parent=new_node, cost=new_node.cost + dist_to_goal)
                if best_goal_node is None or goal_node.cost < best_goal_node.cost:
                    best_goal_node = goal_node

        if best_goal_node is None:
            print(f"RRT*: 在 {self.max_iterations} 次迭代内未找到路径")
            return None
        return best_goal_node.path_to_root()


# ── 2D 碰撞检测示例 ──

def circle_collision_checker(obstacles: List[Tuple[float, float, float]]):
    """生成 2D 圆形障碍物的碰撞检测函数

    Args:
        obstacles: [(cx, cy, radius), ...]

    Returns:
        callable: state[2] -> bool (True=碰撞)
    """
    def checker(state: np.ndarray) -> bool:
        x, y = state[0], state[1]
        for cx, cy, r in obstacles:
            if (x - cx)**2 + (y - cy)**2 < r**2:
                return True
        return False
    return checker


# ── 演示 ──

def demo_2d():
    """2D 障碍物环境中的 RRT / RRT* 演示"""
    import matplotlib.pyplot as plt

    # 构型空间: [x, y] ∈ [-5, 5]×[-5, 5]
    bounds = np.array([[-5.0, 5.0], [-5.0, 5.0]])
    obstacles = [(1.0, 1.0, 1.5), (-2.0, -1.0, 1.0), (2.0, -2.0, 1.2)]
    checker = circle_collision_checker(obstacles)

    start = np.array([-4.0, -4.0])
    goal = np.array([4.0, 4.0])

    # RRT
    rrt = RRTPlanner(bounds, checker, step_size=0.3, max_iterations=3000, seed=42)
    path_rrt = rrt.plan(start, goal)
    print(f"RRT 路径: {'成功' if path_rrt else '失败'}, 点数={len(path_rrt) if path_rrt else 0}")

    # RRT*
    rrt_star = RRTStarPlanner(bounds, checker, step_size=0.3, max_iterations=3000, neighbor_radius=0.8, seed=42)
    path_rrt_star = rrt_star.plan(start, goal)
    print(f"RRT* 路径: {'成功' if path_rrt_star else '失败'}, 点数={len(path_rrt_star) if path_rrt_star else 0}")

    # 可视化
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for ax, path, title in [(ax1, path_rrt, "RRT"), (ax2, path_rrt_star, "RRT*")]:
        # 障碍物
        for cx, cy, r in obstacles:
            circle = plt.Circle((cx, cy), r, color='red', alpha=0.3)
            ax.add_patch(circle)

        if path:
            path_arr = np.array(path)
            ax.plot(path_arr[:, 0], path_arr[:, 1], 'b-o', markersize=4, label='Path')
        ax.scatter(*start, c='green', s=100, marker='s', label='Start')
        ax.scatter(*goal, c='orange', s=100, marker='*', label='Goal')
        ax.set_xlim(-5, 5)
        ax.set_ylim(-5, 5)
        ax.set_aspect('equal')
        ax.grid(True)
        ax.legend()
        ax.set_title(title)

    plt.tight_layout()
    plt.savefig("outputs/rrt_demo.png", dpi=150)
    plt.close()
    print("可视化保存到 outputs/rrt_demo.png")


if __name__ == "__main__":
    demo_2d()
