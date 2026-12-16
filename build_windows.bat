@echo off
REM Run on Windows (Python 3.12 recommended), from this folder, after prepare_index.py created model\ and index\
python -m pip install --upgrade nuitka onnxruntime tokenizers==0.23.3 numpy
python -m nuitka --standalone --assume-yes-for-downloads ^
  --enable-plugin=tk-inter --windows-console-mode=disable ^
  --include-package=onnxruntime --include-package=tokenizers ^
  --output-dir=dist search_gui.py
if errorlevel 1 exit /b 1

REM Model, index and (optional) original documents stay OUTSIDE the compiled code, next to the exe
xcopy /E /I /Y model dist\search_gui.dist\model
xcopy /E /I /Y index dist\search_gui.dist\index
if exist documents xcopy /E /I /Y documents dist\search_gui.dist\documents

echo.
echo Done. Zip and distribute the folder dist\search_gui.dist
echo Run: dist\search_gui.dist\search_gui.exe
