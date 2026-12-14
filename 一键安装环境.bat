@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
set "APP_DIR=%~dp0"
cd /d "%~dp0"
title 简谱工具 - 新电脑一键环境安装器

set "NO_AUTO_LAUNCH=0"
if /I "%~1"=="--no-launch" set "NO_AUTO_LAUNCH=1"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "CONDA_PLUGINS_AUTO_ACCEPT_TOS=yes"

if not exist "!APP_DIR!app.py" (
    echo ======================================================================
    echo   [错误] 检测到当前仍在压缩包临时目录中，尚未完整解压缩！
    echo   请先右键点击 ZIP 压缩包，选择【全部解压缩】到普通文件夹后，
    echo   再进入解压后的文件夹双击运行本脚本。
    echo ======================================================================
    pause
    exit /b 1
)

if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit" >nul 2>nul
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    (
        echo [general]
        echo email = ""
    ) > "%USERPROFILE%\.streamlit\credentials.toml"
)

echo ======================================================================
echo   批量 MP3 + 歌词自动生成简谱工作台 —— 新电脑一键自动安装程序
echo ======================================================================
echo.

set "TARGET_ENV=jianpu_tool"
set "CONDA_ROOT="

rem 1. 自动寻找本机已安装的 Miniconda / Anaconda / Miniforge
for %%D in (
    "C:\Users\Public\Miniconda3"
    "C:\Miniconda3"
    "C:\miniconda3"
    "C:\anaconda3"
    "C:\Miniforge3"
    "D:\miniconda3"
    "D:\anaconda3"
    "D:\Miniforge3"
    "E:\miniconda3"
    "E:\anaconda3"
    "%USERPROFILE%\miniconda3"
    "%USERPROFILE%\anaconda3"
    "%USERPROFILE%\Miniforge3"
    "%LOCALAPPDATA%\miniconda3"
    "%LOCALAPPDATA%\anaconda3"
    "%LOCALAPPDATA%\Miniforge3"
    "C:\ProgramData\miniconda3"
    "C:\ProgramData\anaconda3"
    "C:\ProgramData\Miniforge3"
) do (
    if not defined CONDA_ROOT (
        if exist "%%~D\Scripts\conda.exe" (
            set "CONDA_ROOT=%%~D"
        )
    )
)

if not defined CONDA_ROOT (
    for /f "delims=" %%C in ('where conda 2^>nul') do (
        if not defined CONDA_ROOT (
            for %%P in ("%%~dpC..") do (
                if exist "%%~fP\Scripts\conda.exe" set "CONDA_ROOT=%%~fP"
            )
        )
        if not defined CONDA_ROOT (
            for %%Q in ("%%~dpC..\..") do (
                if exist "%%~fQ\Scripts\conda.exe" set "CONDA_ROOT=%%~fQ"
            )
        )
    )
)

if not defined CONDA_ROOT (
    echo [1/4] 本机尚未安装 Conda，正在从国内镜像全自动下载并静默安装 Miniconda ^(无需手动操作^)...
    if not exist "!APP_DIR!cache\_tmp" mkdir "!APP_DIR!cache\_tmp"
    set "MINI_EXE=!APP_DIR!cache\_tmp\Miniconda3-Windows-x86_64.exe"
    curl.exe -L --fail --retry 3 -o "!MINI_EXE!" "https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Windows-x86_64.exe"
    if !errorlevel! neq 0 (
        echo [信息] 清华镜像繁忙，正在自动切换备用源下载 Miniconda ...
        curl.exe -L --fail --retry 3 -o "!MINI_EXE!" "https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe"
    )
    if !errorlevel! neq 0 (
        echo [错误] 自动下载 Miniconda 失败，请检查网络连接，或手动下载安装后再双击本脚本：
        echo   https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Windows-x86_64.exe
        pause
        exit /b 1
    )
    echo [1/4] 下载完成，正在静默安装到 C:\Users\Public\Miniconda3 ^(约需 1~2 分钟，请耐心等待^)...
    start /wait "" "!MINI_EXE!" /InstallationType=JustMe /RegisterPython=0 /AddToPath=0 /S /D=C:\Users\Public\Miniconda3
    if exist "C:\Users\Public\Miniconda3\Scripts\conda.exe" (
        set "CONDA_ROOT=C:\Users\Public\Miniconda3"
    ) else (
        echo [信息] 正在尝试备用目录 C:\Miniconda3 静默安装...
        start /wait "" "!MINI_EXE!" /InstallationType=JustMe /RegisterPython=0 /AddToPath=0 /S /D=C:\Miniconda3
        if exist "C:\Miniconda3\Scripts\conda.exe" (
            set "CONDA_ROOT=C:\Miniconda3"
        )
    )
    if defined CONDA_ROOT (
        del /f /q "!MINI_EXE!" >nul 2>nul
    ) else (
        echo [错误] Miniconda 静默安装被系统安全软件拦截，请手动双击以下安装包完成默认安装后再重试：
        echo   "!MINI_EXE!"
        pause
        exit /b 1
    )
)

echo [1/4] 已定位 Conda 目录: !CONDA_ROOT!
set "CONDA_EXE=!CONDA_ROOT!\Scripts\conda.exe"
set "ENV_DIR="
call :RESOLVE_ENV_DIR

rem 2. 创建 Python 3.10 + FFmpeg 独立环境 (自动附带 ffmpeg，无需手动配系统环境变量)
if not defined ENV_DIR (
    echo [2/4] 正在创建 Python 3.10 独立环境 ^(%TARGET_ENV%^) 并内置安装 FFmpeg ...
    "!CONDA_EXE!" create -n %TARGET_ENV% python=3.10 ffmpeg --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main -y
    call :RESOLVE_ENV_DIR
)
if not defined ENV_DIR (
    echo [信息] 正在切换备用通道创建 Python 3.10 独立环境 ...
    "!CONDA_EXE!" create -n %TARGET_ENV% python=3.10 --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main -y
    call :RESOLVE_ENV_DIR
)
if not defined ENV_DIR (
    "!CONDA_EXE!" create -n %TARGET_ENV% python=3.10 ffmpeg -y
    call :RESOLVE_ENV_DIR
)

if not defined ENV_DIR (
    echo [错误] Conda 环境创建失败，请检查网络连接或杀毒软件拦截提示后重试。
    pause
    exit /b 1
)

echo [2/4] 已就绪独立环境目录: !ENV_DIR!
set "ENV_PY=!ENV_DIR!\python.exe"
set "PATH=!ENV_DIR!;!ENV_DIR!\Library\mingw-w64\bin;!ENV_DIR!\Library\usr\bin;!ENV_DIR!\Library\bin;!ENV_DIR!\Scripts;!ENV_DIR!\bin;!PATH!"

if not exist "!APP_DIR!cache\_tmp" mkdir "!APP_DIR!cache\_tmp"
set "PIN_FILE=!APP_DIR!cache\_tmp\torch_pin.txt"
if exist "!PIN_FILE!" del /f /q "!PIN_FILE!" >nul 2>nul

rem 固定基础构建包版本，避免新版 setuptools/numpy 兼容性报错
"!ENV_PY!" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade "pip<26.3" "setuptools>=68.0,<81.0" wheel "numpy>=1.23.5,<2.0.0"

rem 3. 自动检测本机是否有 NVIDIA 独立显卡，按需安装版本严格匹配的 GPU 版或 CPU 版 PyTorch
set "TORCH_INSTALLED=0"
where nvidia-smi >nul 2>nul
if !errorlevel! equ 0 (
    echo [3/4] 检测到 NVIDIA 独立显卡，正在安装 CUDA GPU 加速版 PyTorch 与 ONNX Runtime ...
    "!ENV_PY!" -m pip install "torch==2.5.1+cu121" "torchaudio==2.5.1+cu121" "torchvision==0.20.1+cu121" --index-url https://mirror.nju.edu.cn/pytorch/whl/cu121
    if !errorlevel! equ 0 (
        set "TORCH_INSTALLED=1"
    ) else (
        "!ENV_PY!" -m pip install "torch==2.5.1+cu121" "torchaudio==2.5.1+cu121" "torchvision==0.20.1+cu121" --index-url https://download.pytorch.org/whl/cu121
        if !errorlevel! equ 0 set "TORCH_INSTALLED=1"
    )
    if "!TORCH_INSTALLED!"=="1" (
        (
            echo torch==2.5.1+cu121
            echo torchaudio==2.5.1+cu121
            echo torchvision==0.20.1+cu121
        ) > "!PIN_FILE!"
        "!ENV_PY!" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple "onnxruntime-gpu>=1.17.0" "numpy>=1.23.5,<2.0.0"
    )
)

if "!TORCH_INSTALLED!"=="0" (
    echo [3/4] 正在安装通用 CPU 版 PyTorch ^(锁定 2.5.1 配套版本^) 与 ONNX Runtime ...
    "!ENV_PY!" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple "torch==2.5.1" "torchaudio==2.5.1" "torchvision==0.20.1" "onnxruntime>=1.17.0" "numpy>=1.23.5,<2.0.0"
    if !errorlevel! neq 0 (
        "!ENV_PY!" -m pip install -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com "torch==2.5.1" "torchaudio==2.5.1" "torchvision==0.20.1" "onnxruntime>=1.17.0" "numpy>=1.23.5,<2.0.0"
    )
    if !errorlevel! equ 0 (
        (
            echo torch==2.5.1
            echo torchaudio==2.5.1
            echo torchvision==0.20.1
        ) > "!PIN_FILE!"
    )
)

rem 4. 安装简谱流水线全部依赖（锁住已装好的 PyTorch 版本，防止被覆盖或发生版本错配）
echo [4/4] 正在安装音频分离、Whisper 对齐与 PDF 简谱排版依赖 ...
if exist "!PIN_FILE!" (
    "!ENV_PY!" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -c "!PIN_FILE!" -r "!APP_DIR!requirements.txt" "numpy>=1.23.5,<2.0.0" "setuptools>=68.0,<81.0"
    if !errorlevel! neq 0 (
        echo [信息] 清华源波动，正在自动切换阿里云镜像补装剩余依赖 ...
        "!ENV_PY!" -m pip install -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com -c "!PIN_FILE!" -r "!APP_DIR!requirements.txt" "numpy>=1.23.5,<2.0.0" "setuptools>=68.0,<81.0"
    )
) else (
    "!ENV_PY!" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r "!APP_DIR!requirements.txt" "numpy>=1.23.5,<2.0.0" "setuptools>=68.0,<81.0"
)

"!ENV_PY!" -c "import streamlit, torch, librosa, reportlab" >nul 2>nul
if !errorlevel! neq 0 (
    echo.
    echo [错误] 部分核心依赖包未安装完整，请检查网络后重新双击本安装脚本继续断点补装。
    pause
    exit /b 1
)

if not exist "!APP_DIR!cache" mkdir "!APP_DIR!cache"
> "!APP_DIR!cache\_env_path.txt" echo !ENV_DIR!

echo.
echo ======================================================================
echo   [成功] 运行环境安装与自检全部完成！
echo   平时日常使用只需双击运行启动脚本即可打开简谱工作台。
echo ======================================================================
echo.

if "!NO_AUTO_LAUNCH!"=="1" (
    endlocal
    exit /b 0
)

echo [自动启动] 正在为您首次启动并弹出简谱工作台网页 ...
echo.
if exist "!APP_DIR!launch_workbench.py" (
    "!ENV_PY!" "!APP_DIR!launch_workbench.py"
) else (
    "!ENV_PY!" -m streamlit run "!APP_DIR!app.py"
)

if !errorlevel! neq 0 (
    echo.
    echo [提示] 工作台进程已退出，按任意键关闭窗口。
    pause
)
endlocal
exit /b 0

:RESOLVE_ENV_DIR
if exist "!APP_DIR!cache\_env_path.txt" (
    for /f "usebackq delims=" %%E in ("!APP_DIR!cache\_env_path.txt") do (
        if not defined ENV_DIR (
            if exist "%%~E\python.exe" set "ENV_DIR=%%~E"
        )
    )
)
if not defined ENV_DIR (
    if exist "!CONDA_ROOT!\envs\%TARGET_ENV%\python.exe" (
        set "ENV_DIR=!CONDA_ROOT!\envs\%TARGET_ENV%"
    )
)
if not defined ENV_DIR (
    if exist "%USERPROFILE%\.conda\envs\%TARGET_ENV%\python.exe" (
        set "ENV_DIR=%USERPROFILE%\.conda\envs\%TARGET_ENV%"
    )
)
if not defined ENV_DIR (
    if exist "%LOCALAPPDATA%\conda\conda\envs\%TARGET_ENV%\python.exe" (
        set "ENV_DIR=%LOCALAPPDATA%\conda\conda\envs\%TARGET_ENV%"
    )
)
if not defined ENV_DIR (
    if exist "%USERPROFILE%\.conda\environments.txt" (
        for /f "usebackq delims=" %%E in ("%USERPROFILE%\.conda\environments.txt") do (
            if not defined ENV_DIR (
                if /I "%%~nxE"=="%TARGET_ENV%" (
                    if exist "%%~E\python.exe" set "ENV_DIR=%%~E"
                )
            )
        )
    )
)
goto :eof
