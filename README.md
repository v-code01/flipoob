# flipoob

albumentations reflects keypoints about `cols - 1` and `rows - 1` under `HorizontalFlip` and
`VerticalFlip`, while it reflects bounding boxes about `cols` and `rows` and moves keypoints
under resize, pad, and crop in the same continuous frame with no offset. So a flipped keypoint
lands one pixel away from its co-annotated bounding box corner, and an interior keypoint can be
pushed outside the image: a point at `x = 99.5` in a width-100 image reflects to `-0.5`, out of
bounds, where the correct reflection is `0.5`.

## The code

`albumentations/augmentations/geometric/functional.py`, current main (reproduced on 2.0.8):

```python
flipped_keypoints[:, 0] = (cols - 1) - keypoints[:, 0]   # keypoints_hflip, about cols - 1
flipped_keypoints[:, 1] = (rows - 1) - keypoints[:, 1]   # keypoints_vflip, about rows - 1
```

The bounding-box flip and the keypoint translate and scale use the continuous frame instead:

```python
flipped_bboxes[:, 0] = 1 - bboxes[:, 2]   # bboxes_hflip, about cols (normalized)
x_scaled = x * scale_x                     # keypoints_scale, no offset
```

Keypoints (format `xy`) and boxes (format `pascal_voc`) live in one shared absolute-pixel
continuous frame, so a keypoint placed on a box corner must stay on it under every geometric
transform. The library keeps that everywhere except the reflection, where the extra `- 1`
appears.

## What it does

Driving the real albumentations transforms:

```
keypoint off box corner under HFlip: {'keypoint_x': 89, 'box_corner_xs': [70, 90], 'on_corner': False}
interior keypoint pushed out of frame: {'flipped_x': -0.5, 'in_bounds': False, 'correct_continuous_x': 0.5}
base case (Resize keeps corner): {'keypoint': (5, 10), 'box_corner': (5, 10), 'coincident': True}
```

A keypoint on a box's top-left corner (`x = 10`) flips to `x = 89`, but the box corners flip to
`70` and `90`, so the annotation leaves the corner it labelled. An interior keypoint at
`x = 99.5`, which is inside the width-100 image, flips to `x = -0.5`, outside the frame: a
reflection that sends an in-bounds point out of bounds is wrong under any convention. The base
case confirms the harness and the frame: `Resize` moves the keypoint to `(5, 10)`, exactly the
flipped box corner, so keypoints and boxes are treated as one continuous frame under scaling,
padding, and cropping, and only the reflection adds the `- 1`. The coordinate frame is uniformly
continuous; the reflection is the lone outlier.

The one-coordinate view shows both effects: `cols - 1 - x` versus the continuous `cols - x`
differ by one everywhere, and at `x = 99.5` the former gives `-0.5` while the latter gives `0.5`.

## Scope

The bug is on current main and reached by `HorizontalFlip` and `VerticalFlip`, among the most
common augmentations, on every keypoint-detection pipeline; the same `- 1` is in the rot90 and
affine keypoint paths. The fix is to reflect keypoints about `cols` and `rows` (and to use
`cols / 2`, `rows / 2` as the rotation center), matching the boxes and the keypoint translate and
scale.

## Layout

- `excerpt.py`: the keypoint flip, the box flip, and the keypoint scale quoted with the three
  flags (MIT).
- `reflect.py`: the keypoint reflection about `cols - 1` and the continuous reflection about
  `cols`, as plain one-coordinate functions.
- `consequence.py`: the real albumentations keypoint off the box corner, the interior keypoint
  pushed out of frame, and the resize base case.
- `test_flipoob.py`: the two frames differ by one, an interior point reflects out of the frame,
  the real keypoint leaves the box corner and goes out of bounds, and the resize base case keeps
  the corner.

## Reproduce

```
python reflect.py
python consequence.py
python test_flipoob.py
```

The kernels are quoted from current main; the consequence is produced by the real albumentations
transforms. The fix is to reflect keypoints about `cols` and `rows`, the continuous frame the
boxes and the keypoint scale already use.
