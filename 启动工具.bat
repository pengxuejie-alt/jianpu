@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
set "APP_DIR=%~dp0"
cd /d "%~dp0"
title 批量 MP3 + 歌词自动生成简谱工作台

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

if not exist "!APP_DIR!app.py" (
    echo ==============================================================
    echo   [错误] 检测到当前仍在压缩包临时目录中，尚未完整解压缩！
    echo   请先右键点击 ZIP 压缩包，选择【全部解压缩】到普通文件夹后，
    echo   再进入解压后的文件夹双击运行本脚本。
    echo ==============================================================
    pause
    exit /b 1
)

rem 预创建 Streamlit 凭证配置，彻底跳过新电脑首次启动时的 Email 交互卡死
if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit" >nul 2>nul
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    (
        echo [general]
        echo email = ""
    ) > "%USERPROFILE%\.streamlit\credentials.toml"
)

rem 兼容含空格用户名导致 Conda 临时文件解析异常
for %%I in ("%TEMP%") do (
    if exist "%%~sI" (
        set "TEMP=%%~sI"
        set "TMP=%%~sI"
    )
)

echo ==============================================================
echo   批量 MP3 + 歌词自动对齐生成简谱 (.pdf + .musicxml) 启动器
echo ==============================================================
echo.

set "TARGET_ENV=jianpu_tool"
set "ENV_ROOT="
set "PYTHON_EXE="

call :FIND_VALID_ENV

rem 若本机尚未安装环境（或之前安装中断缺少 streamlit），自动串联一键安装脚本完成配置后再启动
if not defined PYTHON_EXE (
    set "INSTALL_SCRIPT="
    if exist "!APP_DIR!1-首次使用先点我（一键安装环境）.bat" (
        set "INSTALL_SCRIPT=!APP_DIR!1-首次使用先点我（一键安装环境）.bat"
    ) else if exist "!APP_DIR!一键安装环境.bat" (
        set "INSTALL_SCRIPT=!APP_DIR!一键安装环境.bat"
    )

    if defined INSTALL_SCRIPT (
        echo [提示] 检测到本机首次运行尚未完成环境配置，正在自动为您执行一键环境安装 ...
        echo.
        call "!INSTALL_SCRIPT!" --no-launch
        if !errorlevel! neq 0 (
            echo.
            echo [错误] 自动环境配置未完成，请排除上述网络或权限报错后重试。
            pause
            exit /b 1
        )
        call :FIND_VALID_ENV
    )
)

if not defined PYTHON_EXE (
    echo [错误] 未能找到可用的简谱工具运行环境 ^(%TARGET_ENV%^)。
    echo 请先双击运行同目录下的【一键安装环境】脚本完成初始化安装！
    echo.
    pause
    exit /b 1
)

echo [成功] 已挂载运行环境: !ENV_ROOT!
echo.

if exist "!APP_DIR!launch_workbench.py" (
    "!PYTHON_EXE!" "!APP_DIR!launch_workbench.py"
) else (
    "!PYTHON_EXE!" -m streamlit run "!APP_DIR!app.py"
)

if !errorlevel! neq 0 (
    echo.
    echo [错误] 工作台启动异常退出！若依赖缺失，请重新双击运行【一键安装环境】脚本进行修复。
    echo.
    pause
)

endlocal
exit /b 0

:FIND_VALID_ENV
rem 0. 优先检测内置绿色便携环境 (.\python_env\python.exe)
call :TRY_MOUNT_ENV "!APP_DIR!python_env"
if defined PYTHON_EXE goto :eof

rem 1. 读取安装器保存的精确环境路径记录 (cache\_env_path.txt)
if exist "!APP_DIR!cache\_env_path.txt" (
    for /f "usebackq delims=" %%E in ("!APP_DIR!cache\_env_path.txt") do (
        if not defined PYTHON_EXE call :TRY_MOUNT_ENV "%%~E"
    )
)
if defined PYTHON_EXE goto :eof

rem 2. 若当前命令行已处于目标 Conda 环境
if /I "!CONDA_DEFAULT_ENV!"=="%TARGET_ENV%" (
    if defined CONDA_PREFIX (
        call :TRY_MOUNT_ENV "!CONDA_PREFIX!"
    )
)
if defined PYTHON_EXE goto :eof

rem 3. 从 Conda 全局环境注册表 (%USERPROFILE%\.conda\environments.txt) 精确查找
if exist "%USERPROFILE%\.conda\environments.txt" (
    for /f "usebackq delims=" %%E in ("%USERPROFILE%\.conda\environments.txt") do (
        if not defined PYTHON_EXE (
            if /I "%%~nxE"=="%TARGET_ENV%" (
                call :TRY_MOUNT_ENV "%%~E"
            )
        )
    )
)
if defined PYTHON_EXE goto :eof

rem 4. 扫描用户级 .conda 目录与各盘符常见 Anaconda / Miniconda / Miniforge 目录
call :TRY_MOUNT_ENV "%USERPROFILE%\.conda\envs\%TARGET_ENV%"
if defined PYTHON_EXE goto :eof
call :TRY_MOUNT_ENV "%LOCALAPPDATA%\conda\conda\envs\%TARGET_ENV%"
if defined PYTHON_EXE goto :eof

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
    if not defined PYTHON_EXE (
        call :TRY_MOUNT_ENV "%%~D\envs\%TARGET_ENV%"
    )
)
if defined PYTHON_EXE goto :eof

rem 5. 通过 PATH 中的 conda 反推根目录下的 envs
for /f "delims=" %%C in ('where conda 2^>nul') do (
    if not defined PYTHON_EXE (
        for %%P in ("%%~dpC..") do call :TRY_MOUNT_ENV "%%~fP\envs\%TARGET_ENV%"
    )
    if not defined PYTHON_EXE (
        for %%Q in ("%%~dpC..\..") do call :TRY_MOUNT_ENV "%%~fQ\envs\%TARGET_ENV%"
    )
)
if defined PYTHON_EXE goto :eof

rem 6. 兼容本地虚拟环境 (.venv / venv)
call :TRY_MOUNT_VENV "!APP_DIR!.venv"
if defined PYTHON_EXE goto :eof
call :TRY_MOUNT_VENV "!APP_DIR!venv"
goto :eof

:TRY_MOUNT_ENV
set "CAND_DIR=%~1"
if exist "!CAND_DIR!\python.exe" (
    if exist "!CAND_DIR!\Lib\site-packages\streamlit\__init__.py" (
        set "ENV_ROOT=!CAND_DIR!"
        set "CONDA_PREFIX=!CAND_DIR!"
        set "CONDA_DEFAULT_ENV=%TARGET_ENV%"
        set "PATH=!CAND_DIR!;!CAND_DIR!\Library\mingw-w64\bin;!CAND_DIR!\Library\usr\bin;!CAND_DIR!\Library\bin;!CAND_DIR!\Scripts;!CAND_DIR!\bin;!PATH!"
        set "PYTHON_EXE=!CAND_DIR!\python.exe"
    )
)
goto :eof

:TRY_MOUNT_VENV
set "CAND_VENV=%~1"
if exist "!CAND_VENV!\Scripts\python.exe" (
    if exist "!CAND_VENV!\Lib\site-packages\streamlit\__init__.py" (
        set "ENV_ROOT=!CAND_VENV!"
        set "PATH=!CAND_VENV!\Scripts;!PATH!"
        set "PYTHON_EXE=!CAND_VENV!\Scripts\python.exe"
    )
)
goto :eof
