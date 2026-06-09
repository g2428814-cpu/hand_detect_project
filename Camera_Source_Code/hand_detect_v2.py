# -*- coding: utf-8 -*-
"""
采集并绘制手势数字 0-9 的骨架图（MediaPipe Hands 21点）
- 摄像头实时检测
- 按键 0~9 保存对应手势的：原图叠加骨架 + 白底骨架图
- 按 i 切换是否标注关键点编号
- 按 m 切换“镜像显示”开关（推荐：显示镜像更符合人眼；保存保持真实左右）
- 按 s 保存当前骨架（不区分类别）
- 按 q 退出

依赖：
  pip install mediapipe opencv-python numpy matplotlib
注意：
  如果你的 mediapipe 版本没有 mp.solutions（你之前遇到过），请使用 mediapipe==0.10.30
"""

import os
from datetime import datetime
from typing import Optional, Tuple, List

import numpy as np
import cv2

# matplotlib 仅用于“白底骨架图”渲染与保存，强制无GUI后端
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mediapipe as mp
mp_hands = mp.solutions.hands


def ensure_dirs():
    os.makedirs("out/overlay", exist_ok=True)
    os.makedirs("out/skeleton", exist_ok=True)


def timestamp_str():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def extract_landmarks_px(hand_landmarks, img_w: int, img_h: int) -> np.ndarray:
    """
    将 mediapipe 的归一化坐标转换为像素坐标
    return: (21,2) float, 列为 [x, y]
    """
    pts = []
    for lm in hand_landmarks.landmark:
        # ✅ 正确：x 对应宽 w，y 对应高 h
        pts.append([lm.x * img_w, lm.y * img_h])
    return np.array(pts, dtype=float)


def build_edges() -> List[Tuple[int, int]]:
    """
    使用官方 HAND_CONNECTIONS（避免手写拓扑出错），并可选加一点掌心美化边
    """
    mp_edges = list(mp_hands.HAND_CONNECTIONS)
    extra_edges = [(5, 9), (9, 13), (13, 17)]  # 可选：掌心更“成型”
    # 去重（无向边）
    edges = list({tuple(sorted(e)) for e in (mp_edges + extra_edges)})
    return edges


EDGES = build_edges()


def draw_skeleton_on_image_bgr(
    img_bgr: np.ndarray,
    points_xy: np.ndarray,
    edges: List[Tuple[int, int]] = EDGES,
    point_color=(0, 0, 255),
    edge_color=(0, 255, 0),
    point_radius=4,
    edge_thickness=2,
    annotate_ids: Optional[List[int]] = None,
) -> np.ndarray:
    """
    在原图上画骨架（BGR），返回叠加后的图
    points_xy: (21,2) [x,y] in pixels
    """
    out = img_bgr.copy()
    pts = points_xy.astype(int)

    # edges
    for i, j in edges:
        cv2.line(out, tuple(pts[i]), tuple(pts[j]), edge_color, edge_thickness, cv2.LINE_AA)

    # points
    for i in range(pts.shape[0]):
        cv2.circle(out, tuple(pts[i]), point_radius, point_color, -1, cv2.LINE_AA)

    # annotate
    if annotate_ids is not None:
        for idx in annotate_ids:
            x, y = pts[idx]
            cv2.putText(out, str(idx), (x + 4, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, str(idx), (x + 4, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

    return out


def save_white_background_skeleton(
    points_xy: np.ndarray,
    save_path: str,
    edges: List[Tuple[int, int]] = EDGES,
    annotate_ids: Optional[List[int]] = None,
    invert_y: bool = True,
    dpi: int = 300
):
    """
    保存白底骨架图（不弹窗，直接保存 png）
    """
    p = np.asarray(points_xy, dtype=float)

    fig = plt.figure(figsize=(5, 5))
    ax = plt.gca()

    for i, j in edges:
        ax.plot([p[i, 0], p[j, 0]], [p[i, 1], p[j, 1]], linewidth=2)

    ax.scatter(p[:, 0], p[:, 1], s=25, zorder=3)

    if annotate_ids is not None:
        for idx in annotate_ids:
            ax.text(p[idx, 0], p[idx, 1], str(idx), fontsize=10, ha="left", va="bottom")

    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    if invert_y:
        ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def mirror_points_x(points_xy: np.ndarray, img_w: int) -> np.ndarray:
    """
    水平镜像点坐标（用于把“非镜像检测坐标”叠加到“镜像显示画面”上）
    """
    p = points_xy.copy()
    p[:, 0] = (img_w - 1) - p[:, 0]
    return p


def main():
    ensure_dirs()

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Windows 建议加 CAP_DSHOW
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头。请检查摄像头是否被占用或权限设置。")

    print("运行中：摆好手势后按键 0~9 保存对应数字骨架图。")
    print("按键说明：")
    print("  0~9 : 保存为对应数字类别（overlay + skeleton）")
    print("  s   : 保存当前骨架（不区分类别）")
    print("  i   : 切换是否标注关键点编号")
    print("  m   : 切换镜像显示（显示镜像/保存真实左右）")
    print("  q   : 退出")

    annotate = False
    mirror_display = True  # ✅ 推荐：显示镜像更符合人眼操作；保存保持真实左右

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("读取摄像头帧失败，退出。")
                break

            h, w = frame.shape[:2]

            # -----------------------------
            # 检测：始终用“真实画面 frame_raw”（不镜像）
            # -----------------------------
            frame_raw = frame.copy()
            rgb = cv2.cvtColor(frame_raw, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            # -----------------------------
            # 显示：可选镜像
            # -----------------------------
            frame_show = cv2.flip(frame_raw, 1) if mirror_display else frame_raw.copy()

            vis = frame_show.copy()
            points_raw = None  # 用于保存（真实左右）
            points_show = None  # 用于显示叠加（可能镜像）

            if res.multi_hand_landmarks:
                hand_lms = res.multi_hand_landmarks[0]
                points_raw = extract_landmarks_px(hand_lms, w, h)  # ✅ 与 frame_raw 对齐

                # 防呆：检查坐标是否在图像范围内
                if (points_raw[:, 0].min() < -5 or points_raw[:, 0].max() > w + 5 or
                    points_raw[:, 1].min() < -5 or points_raw[:, 1].max() > h + 5):
                    cv2.putText(vis, "Landmark out of bounds! Check mapping.",
                                (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)

                # 如果显示镜像，则镜像点坐标后再叠加到 frame_show
                points_show = mirror_points_x(points_raw, w) if mirror_display else points_raw

                ann_ids = list(range(21)) if annotate else None
                vis = draw_skeleton_on_image_bgr(
                    vis, points_show,
                    edges=EDGES,
                    point_color=(0, 0, 255),
                    edge_color=(0, 255, 0),
                    point_radius=4,
                    edge_thickness=2,
                    annotate_ids=ann_ids
                )
                cv2.putText(vis, "Hand detected", (15, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 0), 2, cv2.LINE_AA)
            else:
                cv2.putText(vis, "No hand", (15, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 200), 2, cv2.LINE_AA)

            cv2.putText(vis,
                        f"0-9 save | s save | i ids({annotate}) | m mirror({mirror_display}) | q quit",
                        (15, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 3, cv2.LINE_AA)
            cv2.putText(vis,
                        f"0-9 save | s save | i ids({annotate}) | m mirror({mirror_display}) | q quit",
                        (15, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow("Hand Skeleton Capture", vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('i'):
                annotate = not annotate
                print(f"标注关键点编号：{annotate}")
            if key == ord('m'):
                mirror_display = not mirror_display
                print(f"镜像显示：{mirror_display}")

            # 保存逻辑：必须检测到手才保存
            if points_raw is None:
                continue

            # 保存：overlay 用“显示画面 vis”（更直观），白底骨架用 points_raw（真实左右）
            if ord('0') <= key <= ord('9'):
                digit = chr(key)
                ts = timestamp_str()

                overlay_path = f"out/overlay/digit_{digit}_{ts}.png"
                skeleton_path = f"out/skeleton/digit_{digit}_{ts}.png"

                cv2.imwrite(overlay_path, vis)

                ann_ids = list(range(21)) if annotate else None
                save_white_background_skeleton(points_raw, skeleton_path, annotate_ids=ann_ids)

                print(f"[保存] digit={digit}")
                print(f"  overlay : {overlay_path}")
                print(f"  skeleton: {skeleton_path}")

            if key == ord('s'):
                ts = timestamp_str()
                overlay_path = f"out/overlay/sample_{ts}.png"
                skeleton_path = f"out/skeleton/sample_{ts}.png"

                cv2.imwrite(overlay_path, vis)

                ann_ids = list(range(21)) if annotate else None
                save_white_background_skeleton(points_raw, skeleton_path, annotate_ids=ann_ids)

                print("[保存] sample")
                print(f"  overlay : {overlay_path}")
                print(f"  skeleton: {skeleton_path}")

    cap.release()
    cv2.destroyAllWindows()
    print("已退出。")


if __name__ == "__main__":
    main()
