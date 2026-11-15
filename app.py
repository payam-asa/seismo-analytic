"""Seismo Analytic web app launcher, kept at the repository root so `streamlit run app.py` (and Streamlit Cloud)
keep working. The app itself is seismoanalytic/webapp/app.py, so that `pip install seismoanalytic` includes it;
after installing, start it with `seismoanalytic app`."""
import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "seismoanalytic", "webapp", "app.py"),
               run_name="__main__")
