"""Camera sampling settings used by the multi-view renderer."""

from dataclasses import dataclass


PRESETS = {
    "conservative": ((-45.0, 45.0), (25.0, 55.0), (1.0, 1.6)),
    "wide": ((-90.0, 90.0), (15.0, 70.0), (0.8, 2.0)),
    "hemisphere": ((-135.0, 135.0), (10.0, 80.0), (0.7, 2.2)),
}


@dataclass
class MultiViewConfig:
    """Sampling configuration for fixed third-person cameras."""

    num_third_views: int = 2
    preset: str = "conservative"
    seed: int = 0
    width: int = 256
    height: int = 256
    fovy: float = 45.0
    target: tuple[float, float, float] = (0.0, 0.0, 0.8)
    camera_prefix: str = "third_view"

    def ranges(self):
        try:
            return PRESETS[self.preset]
        except KeyError as exc:
            raise ValueError(f"unknown camera preset: {self.preset}") from exc
