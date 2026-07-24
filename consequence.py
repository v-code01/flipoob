"""The consequence, shown through the real albumentations library.

Under HorizontalFlip and VerticalFlip a keypoint lands one pixel off its co-annotated bounding
box corner, and an interior keypoint can be pushed outside the image, while the non-reflective
resize and pad keep the keypoint exactly on the box corner. This module drives real
albumentations so the divergence is the library's own output.
"""
from __future__ import annotations

import numpy as np
import albumentations as A

_IMG = np.zeros((80, 100, 3), dtype=np.uint8)   # height 80, width 100


def _apply(transform, keypoint, bbox):
    tr = A.Compose([transform],
                   keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
                   bbox_params=A.BboxParams(format="pascal_voc", label_fields=["cls"], clip=False))
    out = tr(image=_IMG, keypoints=[keypoint], bboxes=[bbox], cls=[0])
    return out["keypoints"][0], out["bboxes"][0]


def keypoint_off_box_corner_under_hflip():
    """A keypoint on a box top-left corner should stay on a corner after a horizontal flip."""
    kp, box = (10.0, 20.0), (10.0, 20.0, 30.0, 40.0)
    kp_f, box_f = _apply(A.HorizontalFlip(p=1.0), kp, box)
    corners_x = sorted([round(box_f[0]), round(box_f[2])])
    return {"keypoint_x": round(kp_f[0]), "box_corner_xs": corners_x,
            "on_corner": round(kp_f[0]) in corners_x}


def interior_keypoint_pushed_out_of_frame():
    """An interior keypoint (x < width) must stay in bounds under a reflection."""
    kp, box = (99.5, 40.0), (10.0, 20.0, 30.0, 40.0)
    kp_f, _ = _apply(A.HorizontalFlip(p=1.0), kp, box)
    return {"flipped_x": round(kp_f[0], 2), "in_bounds": 0.0 <= kp_f[0] <= 100.0,
            "correct_continuous_x": 0.5}


def base_case_resize_keeps_corner():
    """A non-reflective op keeps the keypoint on the box corner exactly."""
    kp, box = (10.0, 20.0), (10.0, 20.0, 30.0, 40.0)
    kp_f, box_f = _apply(A.Resize(40, 50, p=1.0), kp, box)
    return {"keypoint": (round(kp_f[0]), round(kp_f[1])),
            "box_corner": (round(box_f[0]), round(box_f[1])),
            "coincident": (round(kp_f[0]), round(kp_f[1])) == (round(box_f[0]), round(box_f[1]))}


if __name__ == "__main__":
    print("keypoint off box corner under HFlip:", keypoint_off_box_corner_under_hflip())
    print("interior keypoint pushed out of frame:", interior_keypoint_pushed_out_of_frame())
    print("base case (Resize keeps corner):", base_case_resize_keeps_corner())
