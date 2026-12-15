"""Task 5 Student 1 package: geospatial data, labels, classical baselines, evaluation, demo UI.

Module layout (ownership per the Task 5 two-student plan):
    src.bands, src.masks        shared band / mask definitions (team conventions)
    src.data                    A1 inventory, A2 preprocessing, A3 mask audit, A4 manifest
    src.baselines               A5 dNBR, A6 pixel Random Forest
    src.evaluation              A7 common evaluator for every method (incl. Student 2's U-Net)
    src.compare                 A8 comparison tables and figures
    src.demo_predict            A9 headless prediction API used by app/streamlit_app.py
"""
