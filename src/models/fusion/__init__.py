from src.models.fusion.concat import ConcatFusion
from src.models.fusion.gmu import GMUFusion
from src.models.fusion.late import LateFusion

FUSIONS = {"concat": ConcatFusion, "late": LateFusion, "gmu": GMUFusion}