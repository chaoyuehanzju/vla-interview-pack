#!/usr/bin/env python3
"""
可视化工具集 - 机器人数据/结果可视化

支持:
- 轨迹 3D 可视化 (matplotlib + trimesh)
- 训练曲线绘制 (loss, success_rate, reward)
- 仿真录像 (MuJoCo render → mp4)
- 点云可视化 (open3d)
- 位姿可视化 (6-DoF 坐标系)

面试要点:
- matplotlib 用于快速分析
- trimesh/pyrender 用于高质量渲染
- open3d 用于点云处理
"""

import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import json


class TrainingCurvePlotter:
    """训练曲线可视化

    Usage:
        plotter = TrainingCurvePlotter()
        plotter.add_curve("loss", losses, color="blue")
        plotter.add_curve("reward", rewards, color="green")
        plotter.save("outputs/training_curves.png")
    """

    def __init__(self, title: str = "Training Curves", figsize: tuple = (12, 6)):
        self.title = title
        self.figsize = figsize
        self.curves: Dict[str, Dict] = {}

    def add_curve(
        self,
        name: str,
        values: List[float],
        window: int = 10,
        color: str = "blue",
        style: str = "-",
        label: str = None,
    ):
        """添加一条曲线

        Args:
            name: 曲线名称
            values: 数值列表
            window: 平滑窗口大小
            color: 颜色
            style: 线型 ('-' 实线, '--' 虚线, ':' 点线)
            label: 图例标签
        """
        self.curves[name] = {
            "values": np.array(values),
            "window": window,
            "color": color,
            "style": style,
            "label": label or name,
        }

    def plot(self, save_path: str = None, show: bool = True):
        """绘制曲线"""
        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, len(self.curves), figsize=self.figsize)
            if len(self.curves) == 1:
                axes = [axes]
            fig.suptitle(self.title, fontsize=14)

            for ax, (name, curve) in zip(axes, self.curves.items()):
                values = curve["values"]
                x = np.arange(len(values))

                # 原始值
                ax.plot(x, values, alpha=0.2, color=curve["color"], linewidth=0.5)

                # 平滑值
                if curve["window"] > 1 and len(values) >= curve["window"]:
                    smoothed = np.convolve(
                        values, np.ones(curve["window"]) / curve["window"], mode="valid"
                    )
                    ax.plot(
                        x[curve["window"] - 1:], smoothed,
                        curve["style"],
                        color=curve["color"],
                        linewidth=2,
                        label=f"{curve['label']} (smoothed {curve['window']})",
                    )

                ax.set_xlabel("Step")
                ax.set_ylabel(name)
                ax.set_title(name)
                ax.legend()
                ax.grid(alpha=0.3)

            plt.tight_layout()

            if save_path:
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=150, bbox_inches="tight")
                print(f"Saved to {save_path}")

            if show:
                plt.show()
            else:
                plt.close()

        except ImportError:
            print("⚠ matplotlib 未安装")
            print("  pip install matplotlib")

    def save(self, save_path: str):
        self.plot(save_path=save_path, show=False)


class TrajectoryVisualizer:
    """轨迹可视化 (2D/3D)

    支持:
    - 末端轨迹 3D 绘制
    - 关节角时序
    - 速度/加速度曲线
    - 多轨迹对比
    """

    def __init__(self, is_3d: bool = True):
        self.is_3d = is_3d
        self.trajectories: List[Dict] = []

    def add_trajectory(
        self,
        positions: np.ndarray,
        label: str = "trajectory",
        color: str = "blue",
        style: str = "-",
    ):
        """添加轨迹

        Args:
            positions: (N, 3) 或 (N, 2) 位置序列
            label: 图例标签
            color: 颜色
            style: 线型
        """
        self.trajectories.append({
            "positions": np.array(positions),
            "label": label,
            "color": color,
            "style": style,
        })

    def plot(self, save_path: str = None, show: bool = True):
        """绘制轨迹"""
        try:
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

            if self.is_3d:
                fig = plt.figure(figsize=(10, 8))
                ax = fig.add_subplot(111, projection="3d")
            else:
                fig, ax = plt.subplots(figsize=(10, 8))

            for traj in self.trajectories:
                pos = traj["positions"]
                if self.is_3d and pos.shape[1] >= 3:
                    ax.plot(
                        pos[:, 0], pos[:, 1], pos[:, 2],
                        traj["style"],
                        color=traj["color"],
                        label=traj["label"],
                        linewidth=2,
                    )
                    # 起点/终点标记
                    ax.scatter(*pos[0], color="green", s=100, marker="o", label="Start" if traj == self.trajectories[0] else "")
                    ax.scatter(*pos[-1], color="red", s=100, marker="*", label="End" if traj == self.trajectories[0] else "")
                    ax.set_xlabel("X (m)")
                    ax.set_ylabel("Y (m)")
                    ax.set_zlabel("Z (m)")
                else:
                    ax.plot(
                        pos[:, 0], pos[:, 1],
                        traj["style"],
                        color=traj["color"],
                        label=traj["label"],
                        linewidth=2,
                    )
                    ax.scatter(pos[0, 0], pos[0, 1], color="green", s=100, marker="o")
                    ax.scatter(pos[-1, 0], pos[-1, 1], color="red", s=100, marker="*")
                    ax.set_xlabel("X (m)")
                    ax.set_ylabel("Y (m)")

            ax.set_title("Trajectory Visualization")
            ax.legend()
            ax.grid(alpha=0.3)

            if save_path:
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=150, bbox_inches="tight")
                print(f"Saved to {save_path}")

            if show:
                plt.show()
            else:
                plt.close()

        except ImportError:
            print("⚠ matplotlib 未安装")
            print("  pip install matplotlib")


class PointCloudVisualizer:
    """点云可视化 (基于 open3d)

    Usage:
        viz = PointCloudVisualizer()
        viz.add_pointcloud(points, colors)
        viz.add_coordinate_frame(T)
        viz.show()
    """

    def __init__(self):
        self.geometries = []

    def add_pointcloud(
        self,
        points: np.ndarray,
        colors: np.ndarray = None,
        normals: np.ndarray = None,
    ):
        """添加点云

        Args:
            points: (N, 3) 点坐标
            colors: (N, 3) RGB 颜色 (0-1) 或 (3,) 全局颜色
            normals: (N, 3) 法向量 (可选)
        """
        self.geometries.append({
            "type": "pointcloud",
            "points": np.array(points),
            "colors": np.array(colors) if colors is not None else None,
            "normals": np.array(normals) if normals is not None else None,
        })

    def add_coordinate_frame(
        self,
        transform: np.ndarray = None,
        size: float = 0.1,
    ):
        """添加坐标系

        Args:
            transform: (4, 4) 齐次变换矩阵 (默认单位阵)
            size: 坐标轴长度
        """
        self.geometries.append({
            "type": "coordinate_frame",
            "transform": np.array(transform) if transform is not None else np.eye(4),
            "size": size,
        })

    def add_mesh(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        color: tuple = (0.7, 0.7, 0.7),
    ):
        """添加网格

        Args:
            vertices: (V, 3) 顶点
            faces: (F, 3) 面索引
            color: RGB 颜色 (0-1)
        """
        self.geometries.append({
            "type": "mesh",
            "vertices": np.array(vertices),
            "faces": np.array(faces, dtype=np.int32),
            "color": color,
        })

    def show(self, window_name: str = "PointCloud Viewer"):
        """显示可视化窗口"""
        try:
            import open3d as o3d

            o3d_geoms = []

            for geom in self.geometries:
                if geom["type"] == "pointcloud":
                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(geom["points"])
                    if geom["colors"] is not None:
                        colors = geom["colors"]
                        if colors.shape == (3,):
                            colors = np.tile(colors, (len(geom["points"]), 1))
                        pcd.colors = o3d.utility.Vector3dVector(colors)
                    if geom["normals"] is not None:
                        pcd.normals = o3d.utility.Vector3dVector(geom["normals"])
                    o3d_geoms.append(pcd)

                elif geom["type"] == "coordinate_frame":
                    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
                        size=geom["size"]
                    )
                    frame.transform(geom["transform"])
                    o3d_geoms.append(frame)

                elif geom["type"] == "mesh":
                    mesh = o3d.geometry.TriangleMesh()
                    mesh.vertices = o3d.utility.Vector3dVector(geom["vertices"])
                    mesh.triangles = o3d.utility.Vector3iVector(geom["faces"])
                    mesh.paint_uniform_color(geom["color"])
                    mesh.compute_vertex_normals()
                    o3d_geoms.append(mesh)

            o3d.visualization.draw_geometries(o3d_geoms, window_name=window_name)

        except ImportError:
            print("⚠ open3d 未安装")
            print("  pip install open3d")

    def save(self, save_path: str):
        """保存点云到文件"""
        try:
            import open3d as o3d

            for i, geom in enumerate(self.geometries):
                if geom["type"] == "pointcloud":
                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(geom["points"])
                    path = str(save_path).replace(".ply", f"_{i}.ply") if len(self.geometries) > 1 else save_path
                    o3d.io.write_point_cloud(path, pcd)
                    print(f"Saved point cloud to {path}")

        except ImportError:
            print("⚠ open3d 未安装")


class SimulationRecorder:
    """仿真录像记录器

    用于 MuJoCo 仿真的视频录制。

    Usage:
        recorder = SimulationRecorder("outputs/videos", fps=30)
        recorder.start()
        while not done:
            env.step(action)
            recorder.add_frame(env.render())
        recorder.save("episode_001.mp4")
    """

    def __init__(self, output_dir: str = "outputs/videos", fps: int = 30):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.frames: List[np.ndarray] = []
        self._recording = False

    def start(self):
        self.frames.clear()
        self._recording = True

    def add_frame(self, image: np.ndarray):
        """添加一帧

        Args:
            image: RGB 图像 (H, W, 3)
        """
        if self._recording:
            self.frames.append(np.array(image))

    def stop(self):
        self._recording = False

    def save(self, filename: str = "recording.mp4"):
        """保存视频"""
        if not self.frames:
            print("No frames to save")
            return

        save_path = self.output_dir / filename

        try:
            import cv2

            if len(self.frames) == 0:
                return

            h, w = self.frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(save_path), fourcc, self.fps, (w, h))

            for frame in self.frames:
                if frame.shape[:2] != (h, w):
                    frame = cv2.resize(frame, (w, h))
                if frame.dtype != np.uint8:
                    frame = (frame * 255).clip(0, 255).astype(np.uint8)
                # 确保 BGR 格式
                if frame.shape[-1] == 3:
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                writer.write(frame)

            writer.release()
            print(f"Video saved to {save_path} ({len(self.frames)} frames @ {self.fps}fps)")

        except ImportError:
            print("⚠ opencv-python 未安装")
            print("  pip install opencv-python")

            # Fallback: 保存为帧序列
            frames_dir = self.output_dir / save_path.stem
            frames_dir.mkdir(parents=True, exist_ok=True)
            for i, frame in enumerate(self.frames):
                np.save(frames_dir / f"frame_{i:06d}.npy", frame)
            print(f"Frames saved as numpy arrays to {frames_dir}")

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    @property
    def duration(self) -> float:
        return len(self.frames) / self.fps if self.fps > 0 else 0


class PoseVisualizer:
    """位姿可视化

    6-DoF 末端位姿的坐标系/箭头绘制。

    Usage:
        viz = PoseVisualizer()
        viz.add_pose(position, quaternion, label="ee")
        viz.add_pose(position, rotation_matrix, label="gripper")
        viz.plot()
    """

    def __init__(self, scale: float = 0.1):
        self.scale = scale
        self.poses: List[Dict] = []

    def add_pose(
        self,
        position: np.ndarray,
        orientation: np.ndarray,
        label: str = "",
        color: str = "blue",
    ):
        """添加位姿

        Args:
            position: (3,) 位置
            orientation: (3,3) 旋转矩阵 或 (4,) 四元数 [w,x,y,z]
            label: 标签
            color: 颜色
        """
        orientation = np.array(orientation)
        if orientation.shape == (4,):
            # 四元数 → 旋转矩阵
            from scipy.spatial.transform import Rotation
            orientation = Rotation.from_quat(orientation[[1, 2, 3, 0]]).as_matrix()

        self.poses.append({
            "position": np.array(position),
            "orientation": orientation,
            "label": label,
            "color": color,
        })

    def plot(self, save_path: str = None, show: bool = True):
        """绘制位姿"""
        try:
            import matplotlib.pyplot as plt

            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection="3d")

            for pose in self.poses:
                pos = pose["position"]
                R = pose["orientation"]

                # 绘制坐标轴
                for i, (c, axis_name) in enumerate(
                    zip(["red", "green", "blue"], ["X", "Y", "Z"])
                ):
                    direction = R[:, i] * self.scale
                    ax.quiver(
                        pos[0], pos[1], pos[2],
                        direction[0], direction[1], direction[2],
                        color=c, linewidth=2, arrow_length_ratio=0.3,
                        label=f"{axis_name}" if i == 0 and pose["label"] else "",
                    )

                # 标注
                if pose["label"]:
                    ax.text(pos[0], pos[1], pos[2], pose["label"], fontsize=10)

                # 点
                ax.scatter(*pos, color="black", s=50)

            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")
            ax.set_title("Pose Visualization")
            ax.set_box_aspect([1, 1, 1])

            # 去重图例
            handles, labels = ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            ax.legend(by_label.values(), by_label.keys())

            if save_path:
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=150, bbox_inches="tight")
                print(f"Saved to {save_path}")

            if show:
                plt.show()
            else:
                plt.close()

        except ImportError:
            print("⚠ matplotlib 未安装")
            print("  pip install matplotlib")


# ── 演示 ──

def demo_visualization():
    """综合演示"""
    print("=== Visualization Demo ===\n")

    # 1. 训练曲线
    print("1. Training Curves...")
    plotter = TrainingCurvePlotter("PPO Training on PushT")
    losses = np.random.randn(500) * 0.1 + 0.5 * np.exp(-np.arange(500) / 200)
    rewards = np.cumsum(np.random.randn(500) * 0.1) + np.arange(500) * 0.01
    plotter.add_curve("Loss", losses, color="red")
    plotter.add_curve("Reward", rewards, color="green")
    plotter.save("outputs/training_curves.png")

    # 2. 轨迹
    print("2. Trajectory...")
    t = np.linspace(0, 4 * np.pi, 200)
    traj = np.column_stack([
        np.sin(t),
        np.cos(t),
        t / (4 * np.pi) * 0.5,
    ])
    viz = TrajectoryVisualizer(is_3d=True)
    viz.add_trajectory(traj, label="Helix", color="purple")
    viz.plot(save_path="outputs/trajectory.png", show=False)

    # 3. 点云
    print("3. Point Cloud...")
    points = np.random.randn(1000, 3) * 0.2
    colors = (points - points.min(axis=0)) / (points.max(axis=0) - points.min(axis=0))
    pc = PointCloudVisualizer()
    pc.add_pointcloud(points, colors)
    pc.add_coordinate_frame(size=0.3)
    # pc.show()  # 取消注释以可视化

    # 4. 位姿
    print("4. Poses...")
    pose_viz = PoseVisualizer(scale=0.15)
    from scipy.spatial.transform import Rotation
    for i, angle in enumerate([0, np.pi / 4, np.pi / 2]):
        pos = np.array([i * 0.2, 0, 0])
        R = Rotation.from_euler("xyz", [angle, 0, 0]).as_matrix()
        pose_viz.add_pose(pos, R, f"pose_{i}")
    pose_viz.plot(save_path="outputs/poses.png", show=False)

    print("\n=== All demos saved to outputs/ ===")


if __name__ == "__main__":
    demo_visualization()