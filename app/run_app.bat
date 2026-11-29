@echo off
REM Double-click to open the shot efficiency app in your browser.
cd /d "%~dp0"
python -c "import streamlit, plotly, pyarrow, shapely, scipy, sklearn" 2>nul
if errorlevel 1 (
    echo Installing missing packages, one time only...
    python -m pip install -r "..\model\requirements.txt"
)
python -m streamlit run app.py
pause
