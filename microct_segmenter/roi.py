"""CTAn ROI5 image regions (type 7), with absolute section numbers."""
from contextlib import ExitStack
from pathlib import Path
import re
import struct

import numpy as np
from PIL import Image

HEADER = struct.Struct("<4s8id3i")
RECORD = struct.Struct("<H6i")


def section(name):
    match = re.search(r"(\d+)\D*$", Path(name).stem)
    if not match:
        raise ValueError(f"ROI export requires a numbered slice: {name}")
    return int(match[1])


def header(width, height, first, last, ppm, thresholds):
    return HEADER.pack(b"ROI5", width, height, last-first+1, HEADER.size,
                       first, last, *thresholds, 1000.0/ppm, 0, -1, 1)


def mask_runs(mask):
    """Encode foreground runs in row order, relative to the bounding rectangle."""
    ys = np.flatnonzero(mask.any(axis=1))
    if not ys.size:
        return (0, 0, 0, 0), np.empty((0, 3), dtype="<i4")
    xs = np.flatnonzero(mask.any(axis=0))
    top, bottom = int(ys[0]), int(ys[-1])+1
    left, right = int(xs[0]), int(xs[-1])+1
    region = mask[top:bottom, left:right]
    edges = np.diff(np.pad(region, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    rows, starts = np.where(edges == 1)
    _, ends = np.where(edges == -1)
    return (left, top, right, bottom), np.column_stack((starts, rows, ends-starts)).astype("<i4")


def enlarged(box, runs):
    """Replicate every mask pixel into a 2 x 2 block, retaining ROI5 row order."""
    doubled = np.repeat(2*runs, 2, axis=0)
    doubled[1::2, 1] += 1
    doubled = doubled[np.lexsort((doubled[:, 0], doubled[:, 1]))]
    return tuple(2*v for v in box), doubled


def write_record(stream, z, box, runs):
    stream.write(RECORD.pack(7, z, *box, len(runs)))
    stream.write(runs.tobytes())


def grid(dataset):
    first, last = section(dataset.slices[0].name), section(dataset.slices[-1].name)
    ppm = dataset.slices[0].ppm[0]
    if last-first+1 != len(dataset.slices) or ppm <= 0 or any(
        tuple(s.ppm) != (ppm, ppm) for s in dataset.slices
    ):
        raise ValueError("ROI export requires consecutive section numbers and calibrated, square pixels.")
    return first, last, ppm


def validate_pair(source, target):
    lo, hi, ppm = grid(source)
    first, last, full_ppm = grid(target)
    if (target.shape[1:] != tuple(2*v for v in source.shape[1:])
            or abs(full_ppm-2*ppm) > 1
            or (first+1)//2 != lo or (last+1)//2 != hi):
        raise ValueError("Choose the matching uncropped dataset2 subset with 2× width, height and pixel density "
                         "and original slice numbering. Check both ends of the selected range.")


def export_roi_pair(folder, source, target, thresholds, progress, cancel):
    from .core import checkpoint, report
    lo, hi, ppm = grid(source)
    first, last, full_ppm = grid(target)
    with ExitStack() as stack:
        native, full = [stack.enter_context((folder / name).open("xb")) for name in ("resized.roi", "fullsize.roi")]
        native.write(header(source.shape[2], source.shape[1], lo, hi, ppm, thresholds))
        full.write(header(target.shape[2], target.shape[1], first, last, full_ppm, thresholds))
        for i, record in enumerate(reversed(source.slices)):
            checkpoint(cancel)
            z = hi-i
            filename = Path(record.name)
            bitmap = filename if filename.suffix.lower() == ".bmp" else filename.with_suffix(".bmp")
            with Image.open(folder / bitmap) as im:
                plane = np.asarray(im.convert("1"), dtype=bool)
            box, runs = mask_runs(plane)
            write_record(native, z, box, runs)
            box2, runs2 = enlarged(box, runs)
            for original in (2*z, 2*z-1):
                if first <= original <= last:
                    write_record(full, original, box2, runs2)
            report(progress, i+1, len(source.slices), f"Writing ROI for section {z}")
