"""내 컴퓨터에서 게임을 켜고 임시 인터넷 주소를 만든다: python -m tools.share (윈도우는 게임켜기.bat)"""
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

import config
from tools import get_model

PORT = 8000
MODELS = "https://generativelanguage.googleapis.com/v1beta/openai/models"
CLOUDFLARED = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
# 실패 안내에 나오는 api.trycloudflare.com은 게임 주소가 아니다
ADDRESS = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com")


def saved(path: Path, make) -> str:
    """처음 한 번만 만들거나 물어보고, 다음부터는 파일에서 읽는다."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(make().strip(), encoding="utf-8")
    return path.read_text(encoding="utf-8").strip()


def key_works(key: str) -> bool:
    """모델 목록을 읽어 본다. 하루 한도를 쓰지 않는다. 인터넷 문제처럼 키 탓이 아닌 실패는 통과시킨다."""
    try:
        return httpx.get(MODELS, headers={"Authorization": f"Bearer {key}"}, timeout=15).status_code not in (400, 401, 403)
    except UnicodeError:  # 한글이 섞인 키
        return False
    except httpx.HTTPError:
        return True


def gemini_key(path: Path, ask, works=key_works) -> str:
    """맞는 키만 저장한다. 키 없이 넘어가면 다음에 켤 때 다시 묻는다."""
    key = path.read_text(encoding="utf-8").strip() if path.exists() else ""
    while not key or not works(key):
        if key:
            print("\n이 키로는 Gemini를 쓸 수 없습니다. 키를 다시 복사해 주세요.")
        key = ask().strip()
        if not key:
            return ""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(key, encoding="utf-8")
    return key


def ask_key() -> str:
    print("\nGemini 키를 붙여 넣고 엔터를 누르세요. (마우스 오른쪽 클릭으로 붙여 넣기)")
    return input("키가 없으면 그냥 엔터: ")


def cloudflared(target: Path) -> Path:
    if not target.exists():
        print("인터넷 주소를 만드는 프로그램을 받는 중입니다...")
        part = target.with_suffix(".part")
        with httpx.stream("GET", CLOUDFLARED, follow_redirects=True, timeout=60) as response, part.open("wb") as out:
            response.raise_for_status()
            for chunk in response.iter_bytes():
                out.write(chunk)
        part.replace(target)
    return target


def serve() -> None:
    try:
        import uvicorn
        from app import create_app
        # cloudflared가 이 컴퓨터에서 접속하므로 uvicorn이 원래 접속 주소를 읽어 준다
        uvicorn.run(create_app(), host="127.0.0.1", port=PORT, log_level="warning")
    except ImportError as error:
        print(f"\n게임을 켜지 못했습니다: {error}\n윈도우 구성 요소가 없을 수 있습니다. 아래 파일을 설치한 뒤 다시 켜 주세요."
              "\nhttps://aka.ms/vs/17/release/vc_redist.x64.exe")
        os._exit(1)


def wait_until_ready(server: threading.Thread) -> None:
    while server.is_alive():
        try:
            httpx.get(f"http://127.0.0.1:{PORT}/api/cases", timeout=2).raise_for_status()
            return
        except httpx.HTTPError:
            time.sleep(0.5)
    sys.exit("게임을 켜지 못했습니다. 이미 켜 둔 게임 창이 있으면 닫고 다시 해 주세요.")


def main() -> None:
    data = config.ROOT / "data"
    get_model.main()
    program = Path(sys.argv[1]) if len(sys.argv) > 1 else cloudflared(data / "cloudflared.exe")
    key = gemini_key(data / "gemini_key.txt", ask_key)
    print("Gemini 키를 확인했습니다." if key else "Gemini 없이 켭니다. 경감이 답 대신 비슷한 질문을 자주 보여 줍니다.")
    if key:
        os.environ["GEMINI_API_KEY"] = key
    password = os.environ["ADMIN_PASSWORD"] = saved(data / "admin_password.txt", lambda: secrets.token_urlsafe(12))

    print("게임을 켜는 중입니다...")
    server = threading.Thread(target=serve, daemon=True)
    server.start()
    wait_until_ready(server)
    print(f"\n이 컴퓨터에서 하기:  http://localhost:{PORT}\n관리자 화면:         http://localhost:{PORT}/#/admin   비밀번호 {password}")

    tunnel = subprocess.Popen([str(program), "tunnel", "--url", f"http://127.0.0.1:{PORT}"], stderr=subprocess.PIPE,
                              text=True, encoding="utf-8", errors="replace")
    try:
        shown = False
        for line in tunnel.stderr:
            found = ADDRESS.search(line)
            if found and not shown:
                shown = True
                print(f"\n친구에게 보낼 주소:  {found[0]}\n(1분쯤 지나야 열릴 수 있습니다. 이 창을 닫으면 게임도 꺼집니다.)", flush=True)
        print("\n인터넷 주소가 끊겼습니다. 이 컴퓨터에서는 계속 할 수 있습니다. 주소를 다시 받으려면 창을 닫고 다시 켜 주세요.")
        server.join()
    except KeyboardInterrupt:
        pass
    finally:
        tunnel.terminate()


if __name__ == "__main__":
    main()
