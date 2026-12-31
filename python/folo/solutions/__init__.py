"""Video analytics on top of tracked boxes: counting, regions, speed, heat maps and anonymization.

Each class takes the results of :meth:`folo.Folo.track`, one frame after the other. Use one object per camera. Nothing here
needs more than Python, except for drawing, which needs Pillow.
"""

from .blur import ObjectBlurrer
from .counting import Crossing, ObjectCounter, RegionCounter, RegionStatus, Visit
from .heatmap import Heatmap
from .speed import SpeedEstimator

__all__ = (
    "Crossing", "Heatmap", "ObjectBlurrer", "ObjectCounter", "RegionCounter", "RegionStatus", "SpeedEstimator", "Visit",
)
