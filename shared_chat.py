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

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                context = browser.new_context(service_workers="block")
                context.route("**/*", limit_requests)
                page = context.new_page()
                response = page.goto(url, wait_until="domcontentloaded", timeout=20000)
                if response is None or not response.ok or not SHARE_URL.fullmatch(page.url):
                    raise ValueError("공유 페이지를 열 수 없습니다. 링크 공개 여부를 확인해 주세요.")
                messages = page.locator(MESSAGE_SELECTOR)
                messages.first.wait_for(state="visible", timeout=12000)
                turns = messages.evaluate_all(
                    """nodes => nodes.map(node => [node.dataset.messageAuthorRole, node.innerText.trim()])"""
                )
            finally:
                browser.close()
    except Error as error:
        raise ValueError("공유 대화를 읽지 못했습니다. 링크를 확인하거나 상담 원문을 직접 붙여넣어 주세요.") from error

    if not any(role == "user" and content for role, content in turns):
        raise ValueError("사용자 발화를 찾지 못했습니다. 전체 대화 공유 링크나 상담 원문을 사용해 주세요.")
    labels = {"user": "환자", "assistant": "AI"}
    return "\n\n".join(f"{labels[role]}: {content}" for role, content in turns if content)
