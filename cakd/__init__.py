"""CA-KD: class-aware knowledge distillation from the five-stream LFHAR teacher
into a single-stream skeleton action recognizer for real-time CCTV."""
from .features import DescriptorSelection, FeatureBank, normalize_skeleton
from .losses import DistillationLoss, KDConfig, cakd_target, class_weights
from .models import LFHARTeacher, ProjectionHead, Student

__version__ = "1.0.0"
__all__ = ["DescriptorSelection", "FeatureBank", "normalize_skeleton", "DistillationLoss", "KDConfig",
           "cakd_target", "class_weights", "LFHARTeacher", "Student", "ProjectionHead"]
