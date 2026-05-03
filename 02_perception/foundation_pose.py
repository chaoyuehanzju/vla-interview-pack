"""
FoundationPose 6D 位姿估计接口
统一框架处理未知物体的 6D 位姿估计，无需 CAD 模型

论文: https://arxiv.org/abs/2312.08344
代码: https://github.com/NVlabs/FoundationPose

需要先安装 FoundationPose：
  cd third_party/
  git clone https://github.com/NVlabs/FoundationPose.git
  cd FoundationPose
  pip install -e .
"""
import argparse
import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class Pose6D:
    """6D 位姿：3×3 旋转矩阵 + 3×1 平移向量"""
    R: np.ndarray  # shape (3,3) rotation matrix
    t: np.ndarray  # shape (3,) translation vector
    confidence: float = 1.0

    def to_matrix(self) -> np.ndarray:
        """转为 4×4 齐次变换矩阵"""
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = self.t
        return T

    @classmethod
    def from_matrix(cls, T: np.ndarray, confidence: float = 1.0) -> "Pose6D":
        return cls(R=T[:3, :3].copy(), t=T[:3, 3].copy(), confidence=confidence)

    def to_quaternion(self) -> np.ndarray:
        """旋转矩阵 → 四元数 [w, x, y, z]"""
        # 使用 scipy 或手动转换
        m = self.R
        trace = np.trace(m)
        if trace > 0:
            s = 2.0 * np.sqrt(trace + 1.0)
            w = 0.25 * s
            x = (m[2, 1] - m[1, 2]) / s
            y = (m[0, 2] - m[2, 0]) / s
            z = (m[1, 0] - m[0, 1]) / s
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
            w = (m[2, 1] - m[1, 2]) / s
            x = 0.25 * s
            y = (m[0, 1] + m[1, 0]) / s
            z = (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
            w = (m[0, 2] - m[2, 0]) / s
            x = (m[0, 1] + m[1, 0]) / s
            y = 0.25 * s
            z = (m[1, 2] + m[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
            w = (m[1, 0] - m[0, 1]) / s
            x = (m[0, 2] + m[2, 0]) / s
            y = (m[1, 2] + m[2, 1]) / s
            z = 0.25 * s
        return np.array([w, x, y, z])


@dataclass
class CameraIntrinsic:
    """相机内参"""
    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 640
    height: int = 480

    def to_matrix(self) -> np.ndarray:
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1],
        ])

    @classmethod
    def from_json(cls, path: str) -> "CameraIntrinsic":
        with open(path) as f:
            data = json.load(f)
        return cls(
            fx=data["fx"], fy=data["fy"],
            cx=data["cx"], cy=data["cy"],
            width=data.get("width", 640),
            height=data.get("height", 480),
        )


class FoundationPoseEstimator:
    """FoundationPose 包装器

    支持：
    - 基于 RGB-D 的实例级位姿估计（有目标 mesh）
    - 基于 RGB-D + 文本提示的类别级位姿估计（无 mesh）
    """

    def __init__(
        self,
        model_dir: str = "weights/foundationpose",
        refine_iterations: int = 5,
    ):
        """
        Args:
            model_dir: FoundationPose 模型权重目录
            refine_iterations: 位姿优化迭代次数
        """
        self.model_dir = Path(model_dir)
        self.refine_iterations = refine_iterations
        self._estimator = None  # 延迟加载

    def _ensure_loaded(self):
        """延迟加载模型（避免启动时 OOM）"""
        if self._estimator is None:
            try:
                # FoundationPose 的实际接口
                from foundationpose import FoundationPose
                self._estimator = FoundationPose(
                    model_dir=str(self.model_dir),
                    refine_iterations=self.refine_iterations,
                )
            except ImportError:
                raise ImportError(
                    "FoundationPose 未安装。请参照 README 安装：\n"
                    "  cd third_party/ && git clone https://github.com/NVlabs/FoundationPose.git\n"
                    "  cd FoundationPose && pip install -e ."
                )

    def estimate_instance_pose(
        self,
        rgb: np.ndarray,       # (H, W, 3) uint8
        depth: np.ndarray,     # (H, W) float32 (mm)
        intrinsic: CameraIntrinsic,
        mesh_path: str,        # .obj / .ply 目标网格文件
        detection_mask: Optional[np.ndarray] = None,  # (H, W) bool 检测掩码
    ) -> Pose6D:
        """实例级 6D 位姿估计（已知 CAD 模型）

        Args:
            rgb: 彩色图
            depth: 深度图 (mm)
            intrinsic: 相机内参
            mesh_path: 目标物体的网格文件路径
            detection_mask: 可选的目标区域掩码

        Returns:
            Pose6D: 物体在相机坐标系下的 6D 位姿
        """
        self._ensure_loaded()
        # 调用 FoundationPose 推理
        pose = self._estimator.register(
            rgb=rgb,
            depth=depth,
            K=intrinsic.to_matrix(),
            mesh_path=mesh_path,
            mask=detection_mask,
        )
        return Pose6D(R=pose["R"], t=pose["t"], confidence=pose.get("score", 1.0))

    def estimate_category_pose(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        intrinsic: CameraIntrinsic,
        text_prompt: str,      # 自然语言描述，如 "a black mug on the table"
        bbox: Tuple[int, int, int, int],  # (x1, y1, x2, y2) 粗略 2D 包围框
    ) -> Pose6D:
        """类别级 6D 位姿估计（无 CAD 模型，通过文本提示）

        使用 FoundationPose 的开放词汇位姿估计能力，结合 Grounding-DINO + SAM
        进行零样本 6D 位姿估计。

        Args:
            rgb: 彩色图
            depth: 深度图 (mm)
            intrinsic: 相机内参
            text_prompt: 自然语言描述目标物体
            bbox: 2D 包围框 (x1, y1, x2, y2)

        Returns:
            Pose6D: 物体在相机坐标系下的估计 6D 位姿
        """
        self._ensure_loaded()
        pose = self._estimator.estimate_category(
            rgb=rgb,
            depth=depth,
            K=intrinsic.to_matrix(),
            prompt=text_prompt,
            bbox=bbox,
        )
        return Pose6D(R=pose["R"], t=pose["t"], confidence=pose.get("score", 1.0))


def main():
    parser = argparse.ArgumentParser(description="FoundationPose 6D 位姿估计")
    parser.add_argument("--rgb", type=str, required=True, help="RGB 图片路径")
    parser.add_argument("--depth", type=str, required=True, help="深度图路径 (16-bit PNG)")
    parser.add_argument("--intrinsic", type=str, required=True, help="相机内参 JSON 文件")
    parser.add_argument("--mesh", type=str, default=None, help="目标网格 .obj 路径（实例级）")
    parser.add_argument("--prompt", type=str, default=None, help="文本描述（类别级，如 'a black mug'）")
    parser.add_argument("--bbox", type=str, default=None, help="2D bbox: x1,y1,x2,y2")
    parser.add_argument("--output", type=str, default="pose.json", help="输出位姿 JSON")
    parser.add_argument("--model_dir", type=str, default="weights/foundationpose")
    args = parser.parse_args()

    import cv2
    rgb = cv2.imread(args.rgb)
    depth = cv2.imread(args.depth, cv2.IMREAD_UNCHANGED).astype(np.float32)
    intrinsic = CameraIntrinsic.from_json(args.intrinsic)

    estimator = FoundationPoseEstimator(model_dir=args.model_dir)

    if args.mesh:
        # 实例级
        pose = estimator.estimate_instance_pose(
            rgb=rgb, depth=depth,
            intrinsic=intrinsic, mesh_path=args.mesh,
        )
    elif args.prompt and args.bbox:
        # 类别级
        x1, y1, x2, y2 = map(int, args.bbox.split(","))
        pose = estimator.estimate_category_pose(
            rgb=rgb, depth=depth,
            intrinsic=intrinsic,
            text_prompt=args.prompt,
            bbox=(x1, y1, x2, y2),
        )
    else:
        raise ValueError("必须提供 --mesh (实例级) 或 --prompt + --bbox (类别级)")

    # 输出结果
    result = {
        "R": pose.R.tolist(),
        "t": pose.t.tolist(),
        "confidence": pose.confidence,
        "quaternion": pose.to_quaternion().tolist(),
        "T_4x4": pose.to_matrix().tolist(),
    }

    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"6D 位姿已保存到 {args.output}")
    print(f"  位置 (t): {pose.t}")
    print(f"  四元数:  {pose.to_quaternion()}")
    print(f"  置信度:  {pose.confidence:.3f}")


if __name__ == "__main__":
    main()