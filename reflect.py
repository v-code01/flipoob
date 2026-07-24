"""The keypoint horizontal reflection as albumentations computes it, and as it should.

reflect_keypoint_albu reflects about cols - 1 (the current keypoint kernel); reflect_continuous
reflects about cols (the frame the boxes and the keypoint translate and scale use). These operate
on one coordinate so the one-pixel offset and the out-of-frame case are visible in isolation.
"""
from __future__ import annotations


def reflect_keypoint_albu(x, cols):
    """albumentations keypoints_hflip: reflect x about cols - 1."""
    return (cols - 1) - x


def reflect_continuous(x, cols):
    """The continuous frame used by the bboxes and by the keypoint translate and scale: cols - x."""
    return cols - x


if __name__ == "__main__":
    cols = 100
    for x in (0.0, 10.0, 50.0, 99.5, 100.0):
        print(f"x={x}: albumentations keypoint (cols-1) -> {reflect_keypoint_albu(x, cols)}, "
              f"continuous (cols) -> {reflect_continuous(x, cols)}")
