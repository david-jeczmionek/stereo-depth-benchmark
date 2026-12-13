"""Stereo benchmark: classical SGM (OpenCV and from scratch) vs small learned models.

Modules: ``download`` and ``prepare`` (fetch and unpack the data), ``io``
(PFM / KITTI PNG / calib), ``datasets`` (loaders + split), ``sgm`` (census +
semi-global matching), ``sgbm`` (OpenCV wrapper), ``mccnn`` and ``tinynet``
(learned models), ``methods`` (the compared methods), ``runtime`` (thread
caps, timing), ``metrics``, ``search``, ``evaluate``, ``stats`` (paired
comparisons), ``figures``.
"""

__version__ = "0.1.0"
