@echo off
REM Windows, Python 3.12 recommended. Qt backend: no pythonnet, no WebView2, no C++ build tools needed.
REM Needs model\, index\ and ui\ (with style.css) in this folder.

REM pywebview is installed WITHOUT its dependencies, because on Windows it would otherwise pull in
REM pythonnet (not needed for the Qt backend, and the usual reason pip asks for C++ build tools).
python -m pip install --only-binary :all: --upgrade nuitka onnxruntime tokenizers numpy PySide6 QtPy proxy_tools bottle typing_extensions
python -m pip install --no-deps --upgrade pywebview
if errorlevel 1 exit /b 1

python -m nuitka --standalone --assume-yes-for-downloads ^
  --enable-plugin=pyside6 --windows-console-mode=disable ^
  --nofollow-import-to=transformers,torch,onnxruntime.transformers,onnxruntime.tools,onnxruntime.datasets ^
  --output-dir=dist search_web.py
if errorlevel 1 exit /b 1

REM Model, index, UI and (optional) original documents stay OUTSIDE the compiled code, next to the exe
xcopy /E /I /Y model dist\search_web.dist\model
xcopy /E /I /Y index dist\search_web.dist\index
xcopy /E /I /Y ui dist\search_web.dist\ui
if exist documents xcopy /E /I /Y documents dist\search_web.dist\documents

echo.
echo Done. Zip and distribute the folder dist\search_web.dist
echo Run: dist\search_web.dist\search_web.exe
