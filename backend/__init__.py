"""EcoVision Full-Stack Platform — FastAPI backend package (A4-CP01).

The backend exposes versioned REST API endpoints under ``/api/v1`` backed by
the accepted A1/A2/A3 scikit-learn/Joblib artifacts and published evaluation
results. All model inference delegates to the existing project inference
modules (``src.regression.inference``, ``src.classification.inference``,
``src.images.inference``).
"""

__all__ = ["__version__"]
__version__ = "1.0.0"
