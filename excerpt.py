"""The albumentations keypoint-flip and bbox-flip formulas, quoted from the source.

albumentations (albumentations-team), MIT. File
albumentations/augmentations/geometric/functional.py, current main (reproduced on the 2.0.8
release).

Keypoints and bounding boxes share one absolute-pixel coordinate frame, and the keypoint
translate and scale kernels treat that frame as continuous with no half-pixel offset:

    x_scaled = x * scale_x                                   # keypoints_scale, no offset

The bounding-box horizontal flip reflects about the width (normalized 1 - x2, which is cols - x
in absolute pixels):

    flipped_bboxes[:, 0] = 1 - bboxes[:, 2]                  # bboxes_hflip, about cols

But the keypoint horizontal and vertical flips reflect about the width and height minus one:

    flipped_keypoints[:, 0] = (cols - 1) - keypoints[:, 0]   # keypoints_hflip, about cols - 1
    flipped_keypoints[:, 1] = (rows - 1) - keypoints[:, 1]   # keypoints_vflip, about rows - 1

so a keypoint reflection lands one pixel away from where the box and the keypoint's own
translate and scale put it, and can send an in-bounds interior point outside the image.
"""

# The keypoint translate and scale kernels use the continuous frame (no offset).
KEYPOINT_TRANSLATE_SCALE_IS_CONTINUOUS = True

# The bounding-box flip reflects about cols and rows.
BBOX_FLIP_USES_COLS_ROWS = True

# The keypoint flip reflects about cols - 1 and rows - 1.
KEYPOINT_FLIP_USES_COLS_MINUS_ONE = True
