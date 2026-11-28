"""Read text turns from a publicly viewable ChatGPT share page."""

import re
from urllib.parse import urlsplit


SHARE_URL = re.compile(
    r"https://chatgpt\.com/share/[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}/?",
    re.IGNORECASE | re.ASCII,
)
MESSAGE_SELECTOR = '[data-message-author-role="user"], [data-message-author-role="assistant"]'
ALLOWED_HOSTS = {"chatgpt.com", "cdn.oaistatic.com", "persistent.oaistatic.com"}


def read_shared_chat(url):
    url = url.strip()
    if not SHARE_URL.fullmatch(url):
        raise ValueError("https://chatgpt.com/share/로 시작하는 ChatGPT 공유 링크를 입력해 주세요.")

    try:
        from playwright.sync_api import Error, sync_playwright
    except ImportError as error:
        raise ValueError("공유 링크 가져오기 도구가 설치되지 않았습니다. 상담 원문을 직접 붙여넣을 수 있습니다.") from error

    def limit_requests(route):
        target = urlsplit(route.request.url)
        if target.scheme == "https" and target.netloc.lower() in ALLOWED_HOSTS:
            route.continue_()
        else:
            route.abort()

    stage = "Chromium 실행"
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                stage = "공유 페이지 접속"
                context = browser.new_context(service_workers="block")
                context.route("**/*", limit_requests)
                page = context.new_page()
                response = page.goto(url, wait_until="domcontentloaded", timeout=20000)
                if response is None:
                    raise ValueError("공유 페이지에서 HTTP 응답을 받지 못했습니다.")
                if not response.ok:
                    raise ValueError(f"공유 페이지가 HTTP {response.status} 응답을 반환했습니다.")
                if not SHARE_URL.fullmatch(page.url):
                    raise ValueError("공유 페이지가 다른 페이지로 이동했습니다. 로그인 없이 열리는지 확인해 주세요.")
                stage = "대화 로딩"
                messages = page.locator(MESSAGE_SELECTOR)
                messages.first.wait_for(state="visible", timeout=12000)
                turns = messages.evaluate_all(
                    """nodes => nodes.map(node => [node.dataset.messageAuthorRole, node.innerText.trim()])"""
                )
            finally:
                browser.close()
    except Error as error:
        if stage == "Chromium 실행":
            hint = "앱을 실행한 터미널의 PLAYWRIGHT_BROWSERS_PATH와 Chromium 설치 위치를 확인해 주세요."
        elif stage == "공유 페이지 접속":
            hint = "서버에서 chatgpt.com에 연결할 수 있는지 확인해 주세요."
        else:
            hint = "페이지는 열렸지만 대화 본문을 찾지 못했습니다. 로그인 없이 본문이 보이는지 확인해 주세요."
        raise ValueError(f"{stage} 실패 ({type(error).__name__}). {hint}") from error

    if not any(role == "user" and content for role, content in turns):
        raise ValueError("사용자 발화를 찾지 못했습니다. 전체 대화 공유 링크나 상담 원문을 사용해 주세요.")
    labels = {"user": "환자", "assistant": "AI"}
    return "\n\n".join(f"{labels[role]}: {content}" for role, content in turns if content)
