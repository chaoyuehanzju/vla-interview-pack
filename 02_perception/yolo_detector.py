"""
YOLOv8 实时目标检测脚本
支持从图片/视频/webcam 推理，输出检测框 + 类别 + 置信度
"""
import argparse
import cv2
import numpy as np
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


class YOLODetector:
    """YOLOv8 检测器封装，适配机器人操作场景"""

    # COCO 中与机器人操作相关的类别
    MANIPULATION_CLASSES = {
        39: "bottle",
        40: "wine glass",
        41: "cup",
        42: "fork",
        43: "knife",
        44: "spoon",
        45: "bowl",
        46: "banana",
        47: "apple",
        48: "sandwich",
        49: "orange",
        50: "broccoli",
        51: "carrot",
        62: "tv",
        63: "laptop",
        64: "mouse",
        65: "remote",
        66: "keyboard",
        73: "book",
        76: "scissors",
        84: "book",
    }

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.5,
        model_name: str = None,
        lazy: bool = False,
    ):
        """
        Args:
            model_path: yolov8n.pt / yolov8s.pt / yolov8m.pt / 自定义权重
            confidence: 置信度阈值
            model_name: 兼容旧验证脚本的权重参数名
            lazy: True 时只验证接口，不立刻加载/下载权重
        """
        self.model_path = model_name or model_path
        self.model_name = self.model_path
        self.confidence = confidence
        self.model = None
        if not lazy:
            self._ensure_loaded()

    def _ensure_loaded(self):
        if YOLO is None:
            raise ImportError("Install ultralytics: pip install ultralytics")
        if self.model is None:
            self.model = YOLO(self.model_path)

    def detect(
        self, image: np.ndarray, verbose: bool = False
    ) -> list[dict]:
        """对单张图片执行检测

        Returns:
            [
                {
                    "bbox": [x1, y1, x2, y2],   # 左上右下坐标 (pixel)
                    "confidence": float,          # 置信度
                    "class_id": int,              # 类别编号
                    "class_name": str,            # 类别名称
                    "center": [cx, cy],           # 包围框中心点 (pixel)
                },
                ...
            ]
        """
        self._ensure_loaded()
        results = self.model(image, conf=self.confidence, verbose=verbose)
        detections = []

        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": conf,
                    "class_id": cls_id,
                    "class_name": self.model.names.get(cls_id, "unknown"),
                    "center": [(x1 + x2) / 2, (y1 + y2) / 2],
                })

        return detections

    def draw_detections(
        self, image: np.ndarray, detections: list[dict]
    ) -> np.ndarray:
        """在原图上绘制检测结果"""
        img = image.copy()
        for det in detections:
            x1, y1, x2, y2 = map(int, det["bbox"])
            label = f"{det['class_name']} {det['confidence']:.2f}"

            # 边框
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            # 标签
            cv2.putText(
                img, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
            )
            # 中心点
            cx, cy = map(int, det["center"])
            cv2.circle(img, (cx, cy), 3, (0, 0, 255), -1)

        return img


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 目标检测")
    parser.add_argument("--image", type=str, help="输入图片路径")
    parser.add_argument("--video", type=str, help="输入视频路径")
    parser.add_argument("--webcam", type=int, default=-1, help="摄像头索引 (0=默认)")
    parser.add_argument("--output", type=str, default="output.jpg", help="输出图片/视频路径")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="模型权重")
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值")
    args = parser.parse_args()

    detector = YOLODetector(model_path=args.model, confidence=args.conf)

    if args.image:
        image = cv2.imread(args.image)
        dets = detector.detect(image)
        print(f"检测到 {len(dets)} 个目标:")
        for d in dets:
            print(f"  {d['class_name']}: {d['confidence']:.3f} @ {d['bbox']}")

        result_img = detector.draw_detections(image, dets)
        cv2.imwrite(args.output, result_img)
        print(f"结果已保存到 {args.output}")

    elif args.video:
        cap = cv2.VideoCapture(args.video)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        w, h = int(cap.get(3)), int(cap.get(4))
        out = cv2.VideoWriter(args.output, fourcc, fps, (w, h))

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            dets = detector.detect(frame)
            result_frame = detector.draw_detections(frame, dets)
            out.write(result_frame)

        cap.release()
        out.release()
        print(f"视频保存到 {args.output}")

    elif args.webcam >= 0:
        cap = cv2.VideoCapture(args.webcam)
        print("按 'q' 退出")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            dets = detector.detect(frame)
            result_frame = detector.draw_detections(frame, dets)
            cv2.imshow("YOLOv8 Detection", result_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()

    else:
        print("请指定 --image / --video / --webcam")


if __name__ == "__main__":
    main()
