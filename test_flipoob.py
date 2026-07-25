"""Tests: albumentations reflects keypoints about cols-1, off the boxes and out of the frame."""
from reflect import reflect_keypoint_albu, reflect_continuous
from consequence import (keypoint_off_box_corner_under_hflip,
                         interior_keypoint_pushed_out_of_frame, base_case_resize_keeps_corner)
from excerpt import (KEYPOINT_TRANSLATE_SCALE_IS_CONTINUOUS, BBOX_FLIP_USES_COLS_ROWS,
                     KEYPOINT_FLIP_USES_COLS_MINUS_ONE)


def test_reflection_frames_differ_by_one():
    for x in (0.0, 10.0, 50.0, 99.5):
        assert reflect_continuous(x, 100) - reflect_keypoint_albu(x, 100) == 1.0


def test_interior_point_reflects_out_of_frame():
    # x = 99.5 is inside width 100; the continuous reflection stays in bounds, albumentations does not
    assert reflect_continuous(99.5, 100) == 0.5
    assert reflect_keypoint_albu(99.5, 100) == -0.5     # outside the image


def test_real_keypoint_off_box_corner():
    r = keypoint_off_box_corner_under_hflip()
    assert r["on_corner"] is False
    assert r["keypoint_x"] == 89 and r["box_corner_xs"] == [70, 90]


def test_real_interior_keypoint_out_of_frame():
    r = interior_keypoint_pushed_out_of_frame()
    assert r["in_bounds"] is False
    assert r["flipped_x"] == -0.5 and r["correct_continuous_x"] == 0.5


def test_base_case_resize_keeps_corner():
    r = base_case_resize_keeps_corner()
    assert r["coincident"] is True


def test_excerpt_flags():
    assert KEYPOINT_TRANSLATE_SCALE_IS_CONTINUOUS is True
    assert BBOX_FLIP_USES_COLS_ROWS is True
    assert KEYPOINT_FLIP_USES_COLS_MINUS_ONE is True


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"\nall {len(fns)} tests passed")
