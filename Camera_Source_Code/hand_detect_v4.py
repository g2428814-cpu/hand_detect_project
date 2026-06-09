# -*- coding: utf-8 -*-
"""
只保存“手势节点关系图”（不保存整张摄像头截图）
并在视频预览中实时叠加显示骨架（红点+绿线）

按键：
- 0~9：保存对应数字的“节点关系图”（白底：红点+绿骨架线；默认不含灰虚线）
- s  ：保存当前节点关系图（不区分类别）
- i  ：切换是否标注关键点编号（保存图 & 预览图都生效）
- m  ：切换镜像显示（只影响预览）
- t  ：切换是否绘制灰色虚线三角网（你不想要灰虚线 -> 不按它，或保持默认False）
- q  ：退出

依赖：
  pip install mediapipe opencv-python numpy matplotlib
"""

import os
from datetime import datetime
from typing import Optional, Tuple, List

import cv2
import numpy as np

import mediapipe as mp
mp_hands = mp.solutions.hands

import matplotlib.tri as mtri  # 仅用于计算三角剖分（可关闭不画）


# =========================
# 参数区（可按需改）
# =========================
OUT_SIZE = 512
PADDING = 40

POINT_RADIUS_PREVIEW = 4
EDGE_THICKNESS_PREVIEW = 3

POINT_RADIUS_SAVE = 4
EDGE_THICKNESS_SAVE = 3

TRI_THICKNESS = 1
DASH_LEN = 10
GAP_LEN = 7

COLOR_BG = (255, 255, 255)     # 白底
COLOR_POINT = (0, 0, 255)      # 红点(BGR)
COLOR_EDGE = (0, 180, 0)       # 绿线(BGR)
COLOR_TRI = (160, 160, 160)    # 灰虚线(BGR)

# 默认只标这些点（也可改成 list(range(21))）
DEFAULT_ANNOTATE_IDS = [0, 4, 8, 12, 17, 20]


# =========================
# 工具函数
# =========================
def ensure_dirs():
    os.makedirs("out/graph", exist_ok=True)


def timestamp_str():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def extract_landmarks_px(hand_landmarks, img_w: int, img_h: int) -> np.ndarray:
    """将 mediapipe landmarks(归一化) 转为像素坐标 (21,2)"""
    pts = []
    for lm in hand_landmarks.landmark:
        pts.append([lm.x * img_w, lm.y * img_h])
    return np.array(pts, dtype=np.float32)


def build_edges() -> List[Tuple[int, int]]:
    """使用官方 HAND_CONNECTIONS，并可选加一点掌心美化边"""
    mp_edges = list(mp_hands.HAND_CONNECTIONS)
    extra_edges = [(5, 9), (9, 13), (13, 17)]  # 可选（你也可删掉）
    edges = list({tuple(sorted(e)) for e in (mp_edges + extra_edges)})
    return edges


EDGES = build_edges()


def mirror_points_x(points_xy: np.ndarray, img_w: int) -> np.ndarray:
    """水平镜像点坐标（用于预览叠加）"""
    p = points_xy.copy()
    p[:, 0] = (img_w - 1) - p[:, 0]
    return p


def normalize_points_to_canvas(points_xy: np.ndarray,
                               out_size: int = OUT_SIZE,
                               padding: int = PADDING) -> np.ndarray:
    """
    将原图像素坐标 points_xy (21,2) 归一化到固定画布上：
    只保留手的bbox范围并缩放居中q
    """
    p = points_xy.astype(np.float32)
    min_xy = p.min(axis=0)
    max_xy = p.max(axis=0)
    wh = max_xy - min_xy
    w = float(max(wh[0], 1e-6))
    h = float(max(wh[1], 1e-6))

    usable = out_size - 2 * padding
    scale = usable / max(w, h)

    p0 = (p - min_xy) * scale
    new_wh = np.array([w, h], dtype=np.float32) * scale
    offset = np.array([(out_size - new_wh[0]) / 2.0,
                       (out_size - new_wh[1]) / 2.0], dtype=np.float32)
    return p0 + offset


def draw_dashed_line(img: np.ndarray,
                     p1: Tuple[int, int],
                     p2: Tuple[int, int],
                     color: Tuple[int, int, int],
                     thickness: int = 1,
                     dash_len: int = 10,
                     gap_len: int = 7):
    """OpenCV 画虚线"""
    x1, y1 = p1
    x2, y2 = p2
    dx = x2 - x1
    dy = y2 - y1
    dist = (dx * dx + dy * dy) ** 0.5
    if dist < 1:
        return

    vx = dx / dist
    vy = dy / dist
    step = dash_len + gap_len
    n = int(dist // step) + 1

    for i in range(n):
        start = i * step
        end = min(start + dash_len, dist)
        sx = int(round(x1 + vx * start))
        sy = int(round(y1 + vy * start))
        ex = int(round(x1 + vx * end))
        ey = int(round(y1 + vy * end))
        cv2.line(img, (sx, sy), (ex, ey), color, thickness, cv2.LINE_AA)


def draw_skeleton_on_frame(vis: np.ndarray,
                           points_xy: np.ndarray,
                           edges: List[Tuple[int, int]] = EDGES,
                           annotate_ids: Optional[List[int]] = None,
                           point_radius: int = POINT_RADIUS_PREVIEW,
                           edge_thickness: int = EDGE_THICKNESS_PREVIEW):
    """在预览画面上叠加骨架（绿线）和关键点（红点）"""
    pts = points_xy.astype(np.int32)

    # 绿线
    for i, j in edges:
        cv2.line(vis, tuple(pts[i]), tuple(pts[j]), COLOR_EDGE, edge_thickness, cv2.LINE_AA)

    # 红点
    for k in range(21):
        cv2.circle(vis, tuple(pts[k]), point_radius, COLOR_POINT, -1, cv2.LINE_AA)

    # 编号
    if annotate_ids is not None:
        for idx in annotate_ids:
            x, y = pts[idx]
            cv2.putText(vis, str(idx), (x + 6, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, str(idx), (x + 6, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)


def render_hand_graph_image(points_xy_raw: np.ndarray,
                            edges: List[Tuple[int, int]] = EDGES,
                            out_size: int = OUT_SIZE,
                            padding: int = PADDING,
                            annotate_ids: Optional[List[int]] = None,
                            draw_triangulation: bool = False) -> np.ndarray:
    """
    生成“只含节点关系”的白底图片（BGR）
    - 红点 + 绿骨架线
    - draw_triangulation=False 时不会画灰虚线
    """
    p = normalize_points_to_canvas(points_xy_raw, out_size=out_size, padding=padding)
    canvas = np.full((out_size, out_size, 3), COLOR_BG, dtype=np.uint8)
    pi = p.astype(np.int32)

    # 1) 灰虚线三角网（默认关闭）
    if draw_triangulation:
        tri = mtri.Triangulation(p[:, 0], p[:, 1])
        triangles = tri.triangles
        tri_edges = set()
        for a, b, c in triangles:
            tri_edges.add(tuple(sorted((int(a), int(b)))))
            tri_edges.add(tuple(sorted((int(b), int(c)))))
            tri_edges.add(tuple(sorted((int(a), int(c)))))

        for i, j in tri_edges:
            draw_dashed_line(canvas, tuple(pi[i]), tuple(pi[j]),
                             COLOR_TRI, thickness=TRI_THICKNESS,
                             dash_len=DASH_LEN, gap_len=GAP_LEN)
    # 增加计算三角区域面积特征
    # 2) 绿骨架
    for i, j in edges:
        cv2.line(canvas, tuple(pi[i]), tuple(pi[j]), COLOR_EDGE, EDGE_THICKNESS_SAVE, cv2.LINE_AA)

    # 3) 红点
    for k in range(21):
        cv2.circle(canvas, tuple(pi[k]), POINT_RADIUS_SAVE, COLOR_POINT, -1, cv2.LINE_AA)

    # 4) 编号
    if annotate_ids is not None:
        for idx in annotate_ids:
            x, y = pi[idx]
            cv2.putText(canvas, str(idx), (x + 6, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, str(idx), (x + 6, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

    return canvas


# =========================
# 主程序
# =========================
def main():
    ensure_dirs()

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头。请检查摄像头是否被占用或权限设置。")

    print("运行中：按 0~9 保存“节点关系图”（默认无灰虚线）")
    print("按键：0~9 保存分类 | s 保存样本 | i 切编号 | t 切三角网 | m 镜像显示 | q 退出")

    annotate = False
    mirror_display = True

    # 你不想要灰色虚线：保持 False 即可
    draw_triangulation = False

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

            # 检测用原始画面（不镜像）
            frame_raw = frame.copy()
            rgb = cv2.cvtColor(frame_raw, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            # 预览画面（可镜像）
            frame_show = cv2.flip(frame_raw, 1) if mirror_display else frame_raw
            vis = frame_show.copy()

            points_raw = None

            if res.multi_hand_landmarks:
                hand_lms = res.multi_hand_landmarks[0]
                points_raw = extract_landmarks_px(hand_lms, w, h)

                # 预览叠加骨架：要跟镜像画面对齐
                points_show = mirror_points_x(points_raw, w) if mirror_display else points_raw

                annotate_ids = list(range(21)) if annotate else DEFAULT_ANNOTATE_IDS
                draw_skeleton_on_frame(vis, points_show, annotate_ids=annotate_ids)

                cv2.putText(vis, "Hand detected", (15, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 0), 2, cv2.LINE_AA)
            else:
                cv2.putText(vis, "No hand", (15, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 200), 2, cv2.LINE_AA)

            cv2.putText(vis,
                        f"0-9 save(graph) | s save | i ids({annotate}) | t tri({draw_triangulation}) | m mirror({mirror_display}) | q quit",
                        (15, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis,
                        f"0-9 save(graph) | s save | i ids({annotate}) | t tri({draw_triangulation}) | m mirror({mirror_display}) | q quit",
                        (15, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow("Hand Capture (with skeleton)", vis)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            if key == ord('i'):
                annotate = not annotate
                print(f"标注关键点编号：{annotate}")
            if key == ord('m'):
                mirror_display = not mirror_display
                print(f"镜像显示：{mirror_display}")
            if key == ord('t'):
                draw_triangulation = not draw_triangulation
                print(f"灰虚线三角网：{draw_triangulation}")

            # 没检测到手则不保存
            if points_raw is None:
                continue

            annotate_ids = list(range(21)) if annotate else DEFAULT_ANNOTATE_IDS

            # 保存分类 0~9：只保存关系图（白底）
            if ord('0') <= key <= ord('9'):
                digit = chr(key)
                ts = timestamp_str()
                out_path = f"out/graph/digit_{digit}_{ts}.png"

                graph_img = render_hand_graph_image(
                    points_raw,
                    edges=EDGES,
                    out_size=OUT_SIZE,
                    padding=PADDING,
                    annotate_ids=annotate_ids,
                    draw_triangulation=draw_triangulation  # 默认False -> 不画灰虚线
                )
                cv2.imwrite(out_path, graph_img)
                print(f"[保存] digit={digit} -> {out_path}")

            # 保存样本 s
            if key == ord('s'):
                ts = timestamp_str()
                out_path = f"out/graph/sample_{ts}.png"

                graph_img = render_hand_graph_image(
                    points_raw,
                    edges=EDGES,
                    out_size=OUT_SIZE,
                    padding=PADDING,
                    annotate_ids=annotate_ids,
                    draw_triangulation=draw_triangulation
                )
                cv2.imwrite(out_path, graph_img)
                print(f"[保存] sample -> {out_path}")

    cap.release()
    cv2.destroyAllWindows()
    print("已退出。")


if __name__ == "__main__":
    main()
