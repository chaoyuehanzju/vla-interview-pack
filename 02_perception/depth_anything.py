"""
DepthAnything V2 单目深度估计接口
从单张 RGB 图生成像素级深度图，支持任意场景泛化

论文: https://arxiv.org/abs/2406.09414
官方代码: https://github.com/DepthAnything/Depth-Anything-V2
HuggingFace 权重: https://huggingface.co/depth-anything

需要先安装：
  pip install transformers torchvision
"""
import argparse
import cv2
import numpy as np
from pathlib import Path


class DepthAnything:
    """DepthAnything V2 深度估计包装器

    使用 HuggingFace Transformers pipeline，简化推理流程。
    支持模型：depth-anything-v2-small / base / large / giant
    """

    # 模型大小 → HuggingFace 模型 ID
    MODEL_IDS = {
        "small": "depth-anything/Depth-Anything-V2-Small-hf",
        "base": "depth-anything/Depth-Anything-V2-Base-hf",
        "large": "depth-anything/Depth-Anything-V2-Large-hf",
        # giant 需要从官方 GitHub 安装自定义代码
        "giant": "depth-anything/Depth-Anything-V2-Giant-hf",
    }

    def __init__(self, model_size: str = "base", device: str = "cuda"):
        """
        Args:
            model_size: 'small' | 'base' | 'large' | 'giant'
                        越小越快，越大越准
            device: 'cuda' | 'cpu'
        """
        if model_size not in self.MODEL_IDS:
            raise ValueError(f"model_size 必须是 {list(self.MODEL_IDS.keys())} 之一")

        self.model_size = model_size
        self.device = device
        self._pipeline = None

    def _ensure_loaded(self):
        if self._pipeline is None:
            from transformers import pipeline
            import torch

            self._pipeline = pipeline(
                task="depth-estimation",
                model=self.MODEL_IDS[self.model_size],
                device=self.device if torch.cuda.is_available() else "cpu",
            )

    def estimate_depth(
        self, image: np.ndarray, normalize: bool = True
    ) -> np.ndarray:
        """从 RGB 图像估计深度图

        Args:
            image: (H, W, 3) uint8 BGR 图像
            normalize: 是否归一化到 [0, 1]

        Returns:
            depth_map: (H, W) float32 深度图
                        值越大 → 离相机越近（视差格式）
        """
        self._ensure_loaded()

        # BGR → RGB
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # HuggingFace pipeline 推理
        result = self._pipeline(rgb)
        depth = result["depth"]  # PIL Image 或 numpy array

        if hasattr(depth, "convert"):  # PIL Image
            depth = np.array(depth).astype(np.float32)

        if normalize:
            depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)

        return depth.astype(np.float32)

    def to_colormap(
        self, depth_map: np.ndarray, colormap: str = "inferno"
    ) -> np.ndarray:
        """将深度图转为彩色可视化图像

        Args:
            depth_map: (H, W) float32 深度图 [0, 1]
            colormap: OpenCV colormap ('inferno', 'jet', 'viridis', 'plasma')

        Returns:
            (H, W, 3) uint8 彩色深度图
        """
        cmap_id = {
            "inferno": cv2.COLORMAP_INFERNO,
            "jet": cv2.COLORMAP_JET,
            "viridis": cv2.COLORMAP_VIRIDIS,
            "plasma": cv2.COLORMAP_PLASMA,
        }.get(colormap, cv2.COLORMAP_INFERNO)

        # 确保 [0, 1] 范围
        d = depth_map.copy()
        if d.max() > 1.0 or d.min() < 0.0:
            d = (d - d.min()) / (d.max() - d.min() + 1e-8)

        colored = cv2.applyColorMap(
            (d * 255).astype(np.uint8), cmap_id
        )
        return colored

    @staticmethod
    def depth_to_pointcloud(
        depth_map: np.ndarray,
        rgb: np.ndarray,
        fx: float, fy: float,
        cx: float, cy: float,
        depth_scale: float = 1.0,
    ) -> np.ndarray:
        """将深度图 + RGB 转成彩色点云 (N, 6): [x, y, z, r, g, b]

        Args:
            depth_map: (H, W) float32 深度图 (米)
            rgb: (H, W, 3) uint8 彩色图
            fx, fy, cx, cy: 相机内参
            depth_scale: 深度缩放因子（若 depth 是视差值则需调整）

        Returns:
            points: (N, 6) float32 [x, y, z, r, g, b]
        """
        H, W = depth_map.shape
        u, v = np.meshgrid(np.arange(W), np.arange(H))

        # 反投影
        z = depth_map * depth_scale
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy

        # 过滤无效点
        valid = z > 0.01
        x, y, z = x[valid], y[valid], z[valid]
        rgb_f = rgb.reshape(-1, 3)[valid.flatten()] / 255.0

        points = np.column_stack([
            x.flatten(), y.flatten(), z.flatten(),
            rgb_f[:, 2], rgb_f[:, 1], rgb_f[:, 0],  # RGB → BGR 归一化
        ]).astype(np.float32)

        return points


DepthAnythingEstimator = DepthAnything


def main():
    parser = argparse.ArgumentParser(description="DepthAnything V2 深度估计")
    parser.add_argument("--input", type=str, required=True, help="输入图片路径")
    parser.add_argument("--output", type=str, default="depth.png", help="输出深度图路径")
    parser.add_argument("--viz", type=str, default=None, help="彩色深度图输出路径")
    parser.add_argument("--pointcloud", type=str, default=None, help="点云输出 .ply 路径")
    parser.add_argument("--model", type=str, default="base",
                        choices=["small", "base", "large", "giant"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--intrinsic", type=str, default=None,
                        help="相机内参 JSON (生成点云时需要)")
    args = parser.parse_args()

    # 加载模型
    estimator = DepthAnything(model_size=args.model, device=args.device)

    # 读取图片
    image = cv2.imread(args.input)
    print(f"输入图片: {args.input} ({image.shape[1]}x{image.shape[0]})")

    # 推理
    depth_map = estimator.estimate_depth(image, normalize=False)
    print(f"深度图: {depth_map.shape}, min={depth_map.min():.3f}, max={depth_map.max():.3f}")

    # 保存 16-bit PNG (深度以 mm 为单位)
    depth_16bit = np.clip(depth_map, 0, 65535).astype(np.uint16)
    cv2.imwrite(args.output, depth_16bit)
    print(f"深度图保存到: {args.output}")

    # 可视化
    depth_norm = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-8)
    colored = estimator.to_colormap(depth_norm, colormap="inferno")

    if args.viz:
        cv2.imwrite(args.viz, colored)
        print(f"彩色深度图保存到: {args.viz}")

    # 点云
    if args.pointcloud and args.intrinsic:
        import json
        with open(args.intrinsic) as f:
            K = json.load(f)
        points = estimator.depth_to_pointcloud(
            depth_map, image,
            fx=K["fx"], fy=K["fy"],
            cx=K["cx"], cy=K["cy"],
        )
        # 保存为 PLY 格式
        with open(args.pointcloud, "w") as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {len(points)}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            f.write("end_header\n")
            for p in points:
                x, y, z, r, g, b = p
                f.write(f"{x} {y} {z} {int(r*255)} {int(g*255)} {int(b*255)}\n")
        print(f"点云保存到: {args.pointcloud} ({len(points)} 点)")


if __name__ == "__main__":
    main()
