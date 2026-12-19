"""LC-Rec model marker.

LCRec uses a dedicated HuggingFace training pipeline, so the actual Qwen model is
created by :mod:`allrec.models.LCRec.trainer` instead of AllRec's default model
factory.  Keeping this class makes model discovery and checkpoint metadata
explicit without depending on another model directory.
"""


class LCRec:
    """Marker class for the dedicated LCRec pipeline."""

