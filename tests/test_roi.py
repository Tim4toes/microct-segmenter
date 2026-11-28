"""Exercise the GUI's export backend and independently decode its files."""
import struct
from pathlib import Path

import numpy as np
import pytest

from microct_segmenter.core import (Correction, LabelSource, correct_mask, export_masks,
                                   inspect_dataset, load_volume, write_bmp)


def read_roi(path):
    data = path.read_bytes()
    magic, width, height, depth, pos, first, last, low, high, spacing, *flags = struct.unpack_from("<4s8id3i", data)
    assert (magic, pos, flags, depth) == (b"ROI5", 56, [0, -1, 1], last - first + 1)
    masks = {}
    for number in reversed(range(first, last + 1)):
        kind, z, x, y, right, bottom, n = struct.unpack_from("<H6i", data, pos)
        assert (kind, z) == (7, number)
        assert 0 <= x <= right <= width and 0 <= y <= bottom <= height
        pos += 26
        mask = np.zeros((height, width), bool)
        for _ in range(n):
            dx, dy, size = struct.unpack_from("<3i", data, pos)
            pos += 12
            assert size > 0 and x + dx + size <= right and y + dy < bottom
            mask[y+dy, x+dx:x+dx+size] = True
        masks[z] = mask
    assert pos == len(data)
    return masks, (low, high), spacing


@pytest.mark.parametrize("first,last", [(20, 24), (19, 24), (19, 23), (20, 23)])
def test_roi_pair(tmp_path, first, last):
    src, target = tmp_path/"small", tmp_path/"large"
    for folder, sz, start, stop, ppm in [(src, 8, 10, 12, 1000), (target, 16, first, last, 2000)]:
        folder.mkdir()
        for z in range(start, stop+1):
            write_bmp(folder/f"sample{z:08d}.BMP", np.zeros((sz, sz+sz//2), bool), (ppm, ppm))
    dataset = inspect_dataset(src)
    load_volume(dataset)
    labels = np.zeros(dataset.shape, np.uint8)
    labels[1, 0:6, 2:8] = 1
    labels[1, 1:4, 4:7] = 0
    labels[1, 6, 10] = 1
    labels[2, 3, 8] = 1
    settings = Correction(1, 0, 0, 1)
    folder = export_masks(dataset, [LabelSource("bone", labels)], settings, mode="layers",
                          fullsize_selection=target, roi_thresholds=(60, 255))
    small, thresholds, size = read_roi(folder/"01_bone"/"resized.roi")
    full, _, big_size = read_roi(folder/"01_bone"/"fullsize.roi")
    assert thresholds == (60, 255) and size == 2*big_size
    for z, mask in small.items():
        np.testing.assert_array_equal(mask, correct_mask(labels[z-10] > 0, settings))
    for z, mask in full.items():
        np.testing.assert_array_equal(mask, small[(z+1)//2].repeat(2, axis=0).repeat(2, axis=1))
    with pytest.raises(ValueError, match="2×"):
        export_masks(dataset, [LabelSource("bone", labels)], fullsize_selection=src)
