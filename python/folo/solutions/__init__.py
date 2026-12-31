"""Video analytics on top of tracked boxes: counting, regions, queues, speed, distances, repetitions, heat maps and anonymization.

Each class takes the results of :meth:`folo.Folo.track`, one frame after the other. Use one object per camera. Nothing here
needs more than Python, except for drawing, which needs Pillow.
"""

from .blur import ObjectBlurrer
from .counting import Crossing, ObjectCounter, RegionCounter, RegionStatus, Visit
from .distance import Distance, DistanceCalculator
from .heatmap import Heatmap
from .queues import QueueManager, QueueStatus
from .reps import RepCounter, RepStatus
from .speed import SpeedEstimator

__all__ = (
    "Crossing", "Distance", "DistanceCalculator", "Heatmap", "ObjectBlurrer", "ObjectCounter", "QueueManager", "QueueStatus",
    "RegionCounter", "RegionStatus", "RepCounter", "RepStatus", "SpeedEstimator", "Visit",
)
