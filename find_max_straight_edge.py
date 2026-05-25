"""Поиск максимального прямолинейного участка на контуре продукта."""
import cv2
import numpy as np


def _validate_image(image):
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a numpy.ndarray")
    if image.dtype != np.uint8:
        raise TypeError(f"image dtype must be uint8, got {image.dtype}")
    if image.ndim == 2:
        return
    if image.ndim == 3 and image.shape[2] in (3, 4):
        return
    raise ValueError(f"unexpected image shape: {image.shape}")


def _validate_threshold(value) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError) as e:
        raise ValueError("curvature_threshold_px must be a number") from e
    if not np.isfinite(v) or v < 0:
        raise ValueError(f"threshold must be a non-negative finite number, got {value!r}")
    return v


class ProductSegmenter:
    """Бинарная маска продукта от фона.

    Если углы цветные, режу по saturation (устойчиво к теням внутри
    продукта). Иначе - по дистанции до медианного цвета фона в Lab.
    """

    CORNER_FRACTION = 1 / 20
    SATURATED_BG = 80  # порог S в углах: выше - считаем фон цветным

    def __init__(self, image: np.ndarray):
        self.image = image

    def segment(self) -> np.ndarray:
        mask = self._segment_gray() if self.image.ndim == 2 else self._segment_color()
        return self._cleanup(mask)

    def _segment_color(self):
        img = self.image
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        h, w = img.shape[:2]
        cs = max(1, int(min(h, w) * self.CORNER_FRACTION))

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        corner_sat = float(np.median(self._corners(hsv, cs)[:, 1]))

        if corner_sat > self.SATURATED_BG:
            sat = hsv[:, :, 1]
            _, mask = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        else:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
            bg = np.median(self._corners(lab, cs), axis=0)
            dist = np.linalg.norm(lab - bg, axis=2)
            dist_u8 = np.clip(dist, 0, 255).astype(np.uint8)
            _, mask = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        return self._orient_by_corners(mask, cs)

    def _segment_gray(self):
        _, mask = cv2.threshold(self.image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cs = max(1, int(min(mask.shape) * self.CORNER_FRACTION))
        return self._orient_by_corners(mask, cs)

    @staticmethod
    def _corners(arr, cs):
        if arr.ndim == 2:
            arr = arr[..., None]
        c = arr.shape[-1]
        return np.concatenate([
            arr[:cs, :cs].reshape(-1, c),
            arr[:cs, -cs:].reshape(-1, c),
            arr[-cs:, :cs].reshape(-1, c),
            arr[-cs:, -cs:].reshape(-1, c),
        ])

    @staticmethod
    def _orient_by_corners(mask, cs):
        # углы должны быть фоном - если нет, инвертируем маску
        corners = np.concatenate([
            mask[:cs, :cs].ravel(), mask[:cs, -cs:].ravel(),
            mask[-cs:, :cs].ravel(), mask[-cs:, -cs:].ravel(),
        ])
        if corners.mean() > 127:
            return cv2.bitwise_not(mask)
        return mask

    @staticmethod
    def _cleanup(mask):
        h, w = mask.shape
        k = max(5, int(min(h, w) * 0.01))
        if k % 2 == 0:
            k += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # заливаем внутренние дырки крупнейшей компоненты
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return mask
        largest = max(contours, key=cv2.contourArea)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, [largest], -1, 255, cv2.FILLED)
        return filled


class ContourExtractor:
    """Внешний контур крупнейшего объекта на маске."""

    MIN_AREA_FRACTION = 5e-4
    MIN_ABSOLUTE_AREA = 50.0

    def __init__(self, mask: np.ndarray):
        self.mask = mask

    def extract(self) -> np.ndarray | None:
        contours, _ = cv2.findContours(self.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        h, w = self.mask.shape
        min_area = max(self.MIN_ABSOLUTE_AREA, self.MIN_AREA_FRACTION * h * w)
        if cv2.contourArea(largest) < min_area:
            return None

        pts = largest.reshape(-1, 2).astype(np.float64)
        return pts if len(pts) >= 3 else None


class LongestStraightFinder:
    """Самый длинный участок контура, где все точки дуги отстоят от хорды не более чем на threshold."""

    def __init__(self, contour: np.ndarray, threshold: float):
        self.pts = contour
        self.threshold = float(threshold)

    def find(self) -> float:
        length, _ = self.find_with_endpoints()
        return length

    def find_with_endpoints(self) -> tuple[float, tuple[int, int]]:
        """То же, что find(), но возвращает (длина, (i, j)) - индексы концов в продублированном массиве."""
        pts = self.pts
        n = len(pts)
        ext = np.vstack([pts, pts])  # для циклической индексации
        thr = self.threshold

        best = 0.0
        best_ij = (0, 0)

        for i in range(n):
            a = ext[i]
            for j in range(i + 1, i + n):
                b = ext[j]
                ab = b - a
                norm_sq = float(ab @ ab)
                if norm_sq < 1e-12:
                    continue

                arc = ext[i:j + 1] - a
                perp = np.abs(arc[:, 0] * ab[1] - arc[:, 1] * ab[0]) / np.sqrt(norm_sq)

                if perp.max() <= thr:
                    length = np.sqrt(norm_sq)
                    if length > best:
                        best = length
                        best_ij = (i, j)
                else:
                    # вышли за коридор - длинные прямые за изгибом подхватятся при следующих i
                    break

        return float(best), best_ij


def find_max_straight_edge_length(image: np.ndarray, curvature_threshold_px: float) -> float:
    """Длина самого длинного прямого участка контура (px), или 0.0 если продукт не найден."""
    _validate_image(image)
    threshold = _validate_threshold(curvature_threshold_px)

    mask = ProductSegmenter(image).segment()
    contour = ContourExtractor(mask).extract()
    if contour is None:
        return 0.0
    return LongestStraightFinder(contour, threshold).find()