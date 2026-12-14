# -*- coding: utf-8 -*-
"""
launch_workbench.py
Windows 本地一键启动守护器：
1. 自动预生成 ~/.streamlit/credentials.toml，彻底消除新电脑首次启动 Streamlit 卡在 "Email:" 交互提示导致不弹网页的问题
2. 自动关闭 Windows CMD 黑框「快速编辑模式」，防止鼠标误点黑框导致后台服务挂起假死
3. 自动探测空闲本地端口 (默认 8501)，绑定 127.0.0.1 避开 IPv6 / 代理软件对 localhost 的劫持
4. 后台轮询 /_stcore/health，确保 Web 服务真正就绪后再通过多重兜底方式自动弹出浏览器
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser


def _disable_windows_quick_edit() -> None:
    """关闭 Windows 控制台快速编辑模式，防止用户误点黑框导致进程阻塞。"""
    if os.name != "nt":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        stdin_handle = kernel32.GetStdHandle(-10)  # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(stdin_handle, ctypes.byref(mode)):
            enable_quick_edit = 0x0040
            enable_extended_flags = 0x0080
            new_mode = (mode.value & ~enable_quick_edit) | enable_extended_flags
            kernel32.SetConsoleMode(stdin_handle, new_mode)
    except Exception:
        pass


def _ensure_streamlit_credentials() -> None:
    """预创建 Streamlit 凭证文件，彻底跳过新电脑首次运行的 Email 询问阻塞。"""
    candidates = [Path.home() / ".streamlit"]
    userprofile = os.environ.get("USERPROFILE")
    if userprofile:
        up_path = Path(userprofile) / ".streamlit"
        if up_path not in candidates:
            candidates.append(up_path)

    for st_dir in candidates:
        try:
            st_dir.mkdir(parents=True, exist_ok=True)
            cred_file = st_dir / "credentials.toml"
            if not cred_file.exists() or cred_file.stat().st_size == 0:
                cred_file.write_text('[general]\nemail = ""\n', encoding="utf-8")
        except Exception:
            pass


def _find_free_port(start_port: int = 8501, max_tries: int = 20) -> int:
    """从 8501 开始寻找未被占用的本地端口。"""
    for port in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.3)
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start_port


def _is_existing_workbench_alive(port: int = 8501) -> bool:
    """检查指定端口是否已有正在运行的 Streamlit 工作台实例。"""
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/_stcore/health",
            headers={"User-Agent": "JianpuWorkbenchLauncher/1.0"},
        )
        # 绕过系统代理直接访问本地回环地址
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=1.2) as resp:
            body = resp.read().decode("utf-8", errors="ignore").strip().lower()
            return resp.status == 200 and body == "ok"
    except Exception:
        return False


def _open_url_on_windows(url: str) -> None:
    """多重兜底在 Windows 上弹出默认或主流浏览器。"""
    if os.environ.get("JIANPU_NO_OPEN_BROWSER") == "1":
        return
    if os.name == "nt":
        # 方式 1: os.startfile (直接调用 ShellExecute)
        try:
            os.startfile(url)  # type: ignore[attr-defined]
            return
        except Exception:
            pass

        # 方式 2: cmd start
        try:
            subprocess.Popen(
                ["cmd.exe", "/c", "start", "", url],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        except Exception:
            pass

        # 方式 3: 若系统默认 http 协议关联损坏，直接定位 Edge / Chrome 可执行文件
        browser_candidates = [
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
            / r"Microsoft\Edge\Application\msedge.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            / r"Microsoft\Edge\Application\msedge.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            / r"Google\Chrome\Application\chrome.exe",
            Path(os.environ.get("LOCALAPPDATA", ""))
            / r"Google\Chrome\Application\chrome.exe",
        ]
        for exe in browser_candidates:
            if exe.is_file():
                try:
                    subprocess.Popen(
                        [str(exe), url],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return
                except Exception:
                    pass

    try:
        webbrowser.open(url, new=2)
    except Exception:
        pass


def _wait_and_open_browser(port: int, timeout_sec: float = 45.0) -> None:
    """后台等待 Streamlit 健康检查通过后再自动弹出网页，避免过早打开显示无法连接。"""
    url = f"http://127.0.0.1:{port}"
    health_url = f"{url}/_stcore/health"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout_sec

    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(
                health_url,
                headers={"User-Agent": "JianpuWorkbenchLauncher/1.0"},
            )
            with opener.open(req, timeout=1.5) as resp:
                if resp.status == 200:
                    time.sleep(0.3)
                    _open_url_on_windows(url)
                    return
        except Exception:
            pass
        time.sleep(0.4)

    # 超时兜底仍尝试打开一次
    _open_url_on_windows(url)


def main() -> int:
    _disable_windows_quick_edit()
    _ensure_streamlit_credentials()

    # 强制绕过系统/VPN 代理访问本地回环地址
    os.environ["NO_PROXY"] = "localhost,127.0.0.1,::1"
    os.environ["no_proxy"] = "localhost,127.0.0.1,::1"

    base_dir = Path(__file__).resolve().parent
    os.chdir(base_dir)
    app_file = base_dir / "app.py"
    if not app_file.is_file():
        print(f"[错误] 未找到主程序文件: {app_file}")
        print("[提示] 请确认已将 ZIP 压缩包【完整解压缩】到普通文件夹后再双击运行！")
        return 1

    # 若本机 8501 已有正在运行的简谱工作台，直接为其弹出网页即可，避免重复占用
    if _is_existing_workbench_alive(8501):
        url = "http://127.0.0.1:8501"
        print(f"[信息] 检测到简谱工作台已在后台运行，正在直接为您打开浏览器: {url}")
        _open_url_on_windows(url)
        time.sleep(1.5)
        return 0

    port = _find_free_port(8501)
    url = f"http://127.0.0.1:{port}"

    print("==============================================================")
    print(f"  简谱工作台服务正在启动，就绪后将自动弹出网页:")
    print(f"  >>>  {url}  <<<")
    print("  (若浏览器被安全软件拦截未自动弹出，请复制上方网址到浏览器打开)")
    print("  [提示] 使用期间请保留此黑色后台窗口；关闭此窗口即停止服务。")
    print("==============================================================")
    print(flush=True)

    watcher = threading.Thread(
        target=_wait_and_open_browser,
        args=(port,),
        daemon=True,
    )
    watcher.start()

    from streamlit.web import cli as stcli
    from streamlit import config as st_config

    cli_args = [
        "streamlit",
        "run",
        str(app_file),
        f"--server.port={port}",
        "--server.address=127.0.0.1",
        "--server.headless=true",
        "--browser.serverAddress=127.0.0.1",
        "--browser.gatherUsageStats=false",
    ]
    # 兼容新版 Streamlit (>=1.40+) 的 showEmailPrompt 选项
    if "server.showEmailPrompt" in getattr(st_config, "_config_options_template", {}):
        cli_args.append("--server.showEmailPrompt=false")

    sys.argv = cli_args
    stcli.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
