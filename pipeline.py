"""Preprocessing, segmentation and CNN definition, copied from the training notebook."""
import cv2
import numpy as np
import torch.nn as nn


def to_white_on_black(img):   # improved: removes shadows first
    k = max(15, (min(img.shape) // 4) | 1)
    k = min(k, 99)
    paper = cv2.medianBlur(cv2.dilate(img, np.ones((7, 7), np.uint8)), k)
    flat = cv2.divide(img, paper, scale=255)
    flat = cv2.GaussianBlur(flat, (3, 3), 0)
    t, _ = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    t = min(t, 230)
    return np.where(flat <= t, 255, 0).astype(np.uint8)


def clean(mask):
    h, w = mask.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    m = max(3, int(0.08 * min(h, w)))
    min_area = max(6, int(0.0005 * h * w))
    keep = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        at_edge = x + bw <= m or x >= w - m or y + bh <= m or y >= h - m
        if area >= min_area and not at_edge:
            keep.append(i)
    if not keep:
        return np.zeros_like(mask)
    largest = max(stats[i, cv2.CC_STAT_AREA] for i in keep)

    def stray(i):   # small piece from a neighbouring box
        x, y, bw, bh, area = stats[i]
        touches = x == 0 or y == 0 or x + bw == w or y + bh == h
        return touches and area < 0.5 * largest

    keep = [i for i in keep
            if stats[i, cv2.CC_STAT_AREA] >= 0.08 * largest and not stray(i)]
    return np.where(np.isin(labels, keep), 255, 0).astype(np.uint8)


def center_resize(mask):
    out = np.zeros((28, 28), np.uint8)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return out
    digit = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = digit.shape
    scale = 20 / max(h, w)                      # longer side = 20 pixels
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    digit = cv2.resize(digit, (nw, nh), interpolation=cv2.INTER_AREA)
    y, x = (28 - nh) // 2, (28 - nw) // 2
    out[y:y + nh, x:x + nw] = digit
    return out


def thicken(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    if perimeter == 0:
        return mask
    stroke = 2 * cv2.countNonZero(mask) / perimeter   # estimated pen width
    k = max(3, int(round(0.8 * stroke)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    pad = cv2.copyMakeBorder(mask, k, k, k, k, cv2.BORDER_CONSTANT, value=0)
    return cv2.dilate(pad, kernel)


def preprocess_digit(img):
    return center_resize(thicken(clean(to_white_on_black(img))))


def to_gray(image):
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.copy()


def extract_contour_boxes(image):
    gray = to_gray(image)

    # Use the same binarization function used by Phase 1.
    mask = to_white_on_black(gray)
    mask = np.asarray(mask, dtype=np.uint8)

    contours, _ = cv2.findContours(
        mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    components = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)

        # Remove very small noise while preserving thin handwritten strokes.
        if w >= 2 and h >= 3 and (area >= 2 or w * h >= 8):
            components.append((int(x), int(y), int(w), int(h)))

    return mask, components


def group_digit_boxes(boxes, image_width):
    """Merge vertically separated contour fragments of one digit.

    Neighboring boxes on the same text line are deliberately NOT merged:
    that could accidentally combine two adjacent digits into one crop.
    """
    if not boxes:
        return []

    groups = [list(map(int, box)) for box in boxes]
    changed = True

    while changed:
        changed = False
        merged_groups = []

        while groups:
            x, y, w, h = groups.pop(0)
            x2, y2 = x + w, y + h
            remaining = []

            for ox, oy, ow, oh in groups:
                ox2, oy2 = ox + ow, oy + oh

                horizontal_overlap = max(0, min(x2, ox2) - max(x, ox))
                min_width = max(1, min(w, ow))
                overlap_ratio = horizontal_overlap / min_width

                vertical_gap = max(0, max(y, oy) - min(y2, oy2))
                max_vertical_gap = 0.45 * max(h, oh)

                # Merge only when the components overlap horizontally and
                # are close vertically, as with a detached dot/stroke.
                same_digit = (
                    overlap_ratio >= 0.35 and
                    vertical_gap <= max_vertical_gap
                )

                if same_digit:
                    x = min(x, ox)
                    y = min(y, oy)
                    x2 = max(x2, ox2)
                    y2 = max(y2, oy2)
                    w, h = x2 - x, y2 - y
                    changed = True
                else:
                    remaining.append((ox, oy, ow, oh))

            merged_groups.append([x, y, w, h])
            groups = remaining

        groups = merged_groups

    return sorted(
        [tuple(map(int, box)) for box in groups],
        key=lambda box: box[0]
    )


def preprocess_number_crop(image, box, padding=8):
    gray = to_gray(image)
    x, y, w, h = box
    height, width = gray.shape

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(width, x + w + padding)
    y2 = min(height, y + h + padding)

    crop = gray[y1:y2, x1:x2]

    # Reuse Phase 1's exact preprocessing function and its actual signature.
    processed = preprocess_digit(crop)
    processed = np.asarray(processed)

    if processed.shape != (28, 28):
        processed = cv2.resize(
            processed, (28, 28), interpolation=cv2.INTER_AREA
        )

    return processed.astype(np.uint8)


def segment_complete_number(image, reading_direction="ltr"):
    gray = to_gray(image)
    mask, contour_boxes = extract_contour_boxes(gray)
    boxes = group_digit_boxes(contour_boxes, gray.shape[1])

    direction = reading_direction.lower()
    if direction not in ("ltr", "rtl"):
        raise ValueError("reading_direction must be 'ltr' or 'rtl'")

    boxes = sorted(boxes, key=lambda b: b[0], reverse=(direction == "rtl"))
    digit_images = [preprocess_number_crop(gray, box) for box in boxes]

    return mask, boxes, digit_images


class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))
