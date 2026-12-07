"""Seismo Analytic: open tools for seismic site characterisation (HVSR, Vs30) and ground-motion measures.

The science lives in this package; the web app (app.py) is a thin interface on top of it.
Methods follow Payam Asadinia's research notebooks (z05 HVSR, z03 inversion, ground-motion IMs).
"""

__version__ = "0.2.0"

from .hvsr import HVSRConfig  # noqa: F401
