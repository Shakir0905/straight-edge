"""Прогон find_max_straight_edge_length на картинке + визуализация."""
import sys
from dataclasses import dataclass

import cv2
import numpy as np

from find_max_straight_edge import (
    ContourExtractor,
    LongestStraightFinder,
    ProductSegmenter,
)


@dataclass
class Config:
    image_path: str
    threshold: float = 5.0
    output_path: str = "result.png"
    contour_color: tuple = (0, 255, 0)
    segment_color: tuple = (0, 0, 255)
    contour_thickness: int = 3
    segment_thickness: int = 5
    endpoint_radius: int = 14

    @classmethod
    def from_argv(cls) -> "Config":
        if len(sys.argv) < 2:
            print("Usage: python test_run.py <image_path> [threshold]")
            sys.exit(1)
        return cls(
            image_path=sys.argv[1],
            threshold=float(sys.argv[2]) if len(sys.argv) >= 3 else 5.0,
        )


class Visualizer:
    def __init__(self, image: np.ndarray, cfg: Config):
        self._vis = image.copy()
        self._cfg = cfg

    def draw_contour(self, contour: np.ndarray) -> "Visualizer":
        cv2.drawContours(
            self._vis, [contour.astype(np.int32)], -1,
            self._cfg.contour_color, self._cfg.contour_thickness,
        )
        return self

    def draw_segment(self, a: np.ndarray, b: np.ndarray) -> "Visualizer":
        pt_a = tuple(a.astype(np.int32))
        pt_b = tuple(b.astype(np.int32))
        cv2.line(self._vis, pt_a, pt_b, self._cfg.segment_color, self._cfg.segment_thickness)
        for pt in (pt_a, pt_b):
            cv2.circle(self._vis, pt, self._cfg.endpoint_radius, self._cfg.segment_color, -1)
        return self

    def save(self, path: str) -> None:
        cv2.imwrite(path, self._vis)
        print(f"Сохранено: {path}")


class Pipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def run(self) -> None:
        image = self._load_image()
        print(f"Изображение: shape={image.shape}, dtype={image.dtype}")

        mask = ProductSegmenter(image).segment()
        contour = ContourExtractor(mask).extract()
        if contour is None:
            print("Продукт не найден")
            return

        length, (i, j) = LongestStraightFinder(contour, self.cfg.threshold).find_with_endpoints()
        print(f"threshold={self.cfg.threshold} -> длина={length:.2f} px")

        ext = np.vstack([contour, contour])
        (Visualizer(image, self.cfg)
            .draw_contour(contour)
            .draw_segment(ext[i], ext[j])
            .save(self.cfg.output_path))

    def _load_image(self) -> np.ndarray:
        img = cv2.imread(self.cfg.image_path)
        if img is None:
            print(f"Не удалось прочитать {self.cfg.image_path}")
            sys.exit(1)
        return img


if __name__ == "__main__":
    Pipeline(Config.from_argv()).run()