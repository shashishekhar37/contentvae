"""ContentVAE: Whitened residual content-aware Mult-VAE for warm- and cold-start recommendation."""

from .model import ContentVAE

__version__ = "0.1.0"
__all__ = ["ContentVAE", "ContentVAENet", "ResidualContentTower", "__version__"]


def __getattr__(name):
    # Network classes need PyTorch; load them only when requested so that
    # ``import contentvae`` works without torch (as Cornac's models do).
    if name in ("ContentVAENet", "ResidualContentTower"):
        from . import network

        return getattr(network, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
