"""skeleton_overlay.py — 원본 영상에 skeleton 오버레이 (self-contained).

NLF COCO-17 2D keypoint 를 원본 위에 그리고, H36M 3D depth(z)를 색 gradient 로 표현.
구 step3_visualize 를 config 의존 없이 overlay 전용으로 정리한 것 (cv2/numpy 만 필요).
"""
import cv2
import numpy as np

# H36M 17-joint skeleton edges
_H36M_SKELETON = [
    (0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6),
    (0, 7), (7, 8), (8, 9), (9, 10),
    (8, 11), (11, 12), (12, 13), (8, 14), (14, 15), (15, 16),
]
# COCO-17 -> H36M-17 직접 대응 (나머지 합성 joint 는 _coco_to_h36m_single 에서 계산)
_H36M_COCO_ORDER = [9, 11, 14, 12, 15, 13, 16, 4, 1, 5, 2, 6, 3]
_COCO_ORDER = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]

# 시각화 스타일 (BGR)
_JOINT_COLOR = (0, 255, 0)
_JOINT_LOW_CONF_COLOR = (0, 255, 255)
_BONE_COLOR = (255, 255, 0)
_JOINT_RADIUS = 4
_BONE_THICKNESS = 2
_CONF_THRESHOLD = 0.3
_FONT_SCALE = 0.6
_FONT_THICKNESS = 1
_DEPTH_NEAR_COLOR = (0, 0, 255)
_DEPTH_FAR_COLOR = (0, 255, 255)


def _coco_to_h36m_single(kp_coco: np.ndarray) -> np.ndarray:
    """단일 프레임 COCO-17 (17,3) → H36M-17 (17,3) 매핑 (시각화용)."""
    out = np.zeros_like(kp_coco, dtype=np.float32)
    out[0, :2] = np.mean(kp_coco[11:13, :2], axis=0)             # pelvis = hip 중점
    out[0, 2] = np.mean(kp_coco[11:13, 2])
    out[7, :2] = np.mean(kp_coco[[5, 6, 11, 12], :2], axis=0)    # spine
    out[7, 2] = np.mean(kp_coco[[5, 6, 11, 12], 2])
    out[8, :2] = np.mean(kp_coco[5:7, :2], axis=0)               # thorax
    out[8, :2] += (kp_coco[0, :2] - out[8, :2]) / 3.0
    out[8, 2] = np.mean(kp_coco[5:7, 2])
    out[10, 0] = np.mean(kp_coco[1:5, 0])                        # head
    out[10, 1] = np.sum(kp_coco[1:3, 1]) - kp_coco[0, 1]
    out[10, 2] = np.mean(kp_coco[1:5, 2])
    out[_H36M_COCO_ORDER] = kp_coco[_COCO_ORDER]                 # 직접 대응 joint
    return out


def _depth_to_color(z: float, z_min: float, z_max: float):
    """depth(z) → BGR 색 (가까움=near, 멈=far)."""
    ratio = 0.5 if (z_max - z_min) < 1e-6 else (z - z_min) / (z_max - z_min)
    ratio = float(np.clip(ratio, 0.0, 1.0))
    near = np.array(_DEPTH_NEAR_COLOR, dtype=np.float32)
    far = np.array(_DEPTH_FAR_COLOR, dtype=np.float32)
    return tuple(int(c) for c in (near * (1 - ratio) + far * ratio))


def draw_skeleton_on_frame(frame, keypoints_2d, keypoints_3d=None, frame_idx=0):
    """한 프레임에 skeleton 오버레이.

    Args:
        frame: BGR (H,W,3). keypoints_2d: (17,3) COCO (x,y,conf).
        keypoints_3d: (17,3) H36M (x,y,z) 또는 None. frame_idx: 프레임 번호.
    Returns:
        skeleton 이 그려진 BGR 프레임.
    """
    vis = frame.copy()
    z_min, z_max = 0.0, 1.0
    if keypoints_3d is not None:
        z_min = float(keypoints_3d[:, 2].min())
        z_max = float(keypoints_3d[:, 2].max())

    kp = _coco_to_h36m_single(keypoints_2d)

    for j1, j2 in _H36M_SKELETON:
        x1, y1, c1 = kp[j1]
        x2, y2, c2 = kp[j2]
        if c1 < 0.05 or c2 < 0.05:
            continue
        pt1, pt2 = (int(x1), int(y1)), (int(x2), int(y2))
        if keypoints_3d is not None:
            z_mid = (keypoints_3d[j1, 2] + keypoints_3d[j2, 2]) / 2.0
            color = _depth_to_color(z_mid, z_min, z_max)
        else:
            color = _BONE_COLOR
        if c1 < _CONF_THRESHOLD or c2 < _CONF_THRESHOLD:
            overlay = vis.copy()
            cv2.line(overlay, pt1, pt2, color, _BONE_THICKNESS)
            cv2.addWeighted(overlay, 0.4, vis, 0.6, 0, vis)
        else:
            cv2.line(vis, pt1, pt2, color, _BONE_THICKNESS)

    for j in range(17):
        x, y, conf = kp[j]
        if conf < 0.05:
            continue
        if keypoints_3d is not None:
            color = _depth_to_color(keypoints_3d[j, 2], z_min, z_max)
        elif conf < _CONF_THRESHOLD:
            color = _JOINT_LOW_CONF_COLOR
        else:
            color = _JOINT_COLOR
        cv2.circle(vis, (int(x), int(y)), _JOINT_RADIUS, color, -1)

    info = f"Frame: {frame_idx} | Avg Conf: {kp[:, 2].mean():.3f}"
    cv2.putText(vis, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, _FONT_SCALE,
                (255, 255, 255), _FONT_THICKNESS + 1)
    cv2.putText(vis, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, _FONT_SCALE,
                (0, 255, 0), _FONT_THICKNESS)
    if keypoints_3d is not None:
        dtext = f"Depth: [{z_min:.2f}, {z_max:.2f}]"
        cv2.putText(vis, dtext, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, _FONT_SCALE,
                    (255, 255, 255), _FONT_THICKNESS + 1)
        cv2.putText(vis, dtext, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, _FONT_SCALE,
                    (0, 200, 255), _FONT_THICKNESS)
    return vis
