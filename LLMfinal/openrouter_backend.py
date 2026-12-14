from contextvars import ContextVar
import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ModelAnswerError(ValueError):
    """A model failure with a message safe to show in the app."""


# Each Streamlit script run sets its own credentials. CLI callers default to Ollama.
openrouter_key = ContextVar("openrouter_key", default=None)
fallback_key = ContextVar("fallback_key", default=None)
MODEL = "openrouter/free"


def output_schema(model):
    schema = model.model_json_schema()
    definitions = schema.pop("$defs", {})

    def expand(value):
        if isinstance(value, list):
            return [expand(item) for item in value]
        if not isinstance(value, dict):
            return value
        if "$ref" in value:
            return expand(definitions[value["$ref"].split("/")[-1]])
        result = {key: expand(item) for key, item in value.items()
                if key not in ("title", "default", "minLength", "maxLength", "pattern")}

        if result.get("type") == "object" and "properties" in result:
            result["additionalProperties"] = False
            result["required"] = list(result["properties"])
        return result

    return expand(schema)


def request_json(request):
    for attempt in range(3):
        try:
            with urlopen(request, timeout=180) as response:
                return json.load(response)
        except HTTPError as error:
            error.close()
            if error.code != 503 or attempt == 2:
                raise
            time.sleep(2 ** attempt)


def generate(instruction, serialized, result_type):
    key = openrouter_key.get()
    if not key:
        raise ModelAnswerError("설정에서 OpenRouter API 키를 입력해 주세요.")
    if not key.isascii() or not key.isprintable():
        raise ModelAnswerError("OpenRouter API 키를 확인해 주세요.")
    payload = {
        "model": MODEL,
        "provider": {"require_parameters": True},
        "messages": [
            {"role": "system", "content": instruction},
            {"role": "user", "content": serialized},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": result_type.__name__, "strict": True,
                            "schema": output_schema(result_type)},
        },
    }
    request = Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    try:
        body = request_json(request)
        candidate = body["choices"][0]
        if candidate.get("finish_reason") != "stop":
            raise ModelAnswerError("OpenRouter 응답이 완료되지 않았습니다. 잠시 후 다시 시도해 주세요.")
        return result_type.model_validate_json(candidate["message"]["content"])
    except HTTPError as error:
        messages = {
            503: "OpenRouter가 일시적으로 응답하지 않습니다(503). 자동으로 두 번 더 시도했어요. 잠시 후 다시 시도해 주세요.",
            400: "OpenRouter 요청을 확인해 주세요. API 키 또는 출력 형식이 올바르지 않을 수 있습니다.",
            401: "OpenRouter API 키를 확인해 주세요.",
            403: "OpenRouter API 키와 모델 사용 권한을 확인해 주세요.",
            404: "요청 형식을 지원하는 무료 모델이 없습니다. 잠시 후 다시 시도해 주세요.",
            429: "OpenRouter 무료 모델 사용량 한도에 도달했습니다. 할당량을 확인하거나 잠시 후 다시 시도해 주세요.",
        }
        raise ModelAnswerError(messages.get(error.code, f"OpenRouter 요청 실패 (HTTP {error.code})")) from None
    except (URLError, TimeoutError, OSError):
        raise ModelAnswerError("OpenRouter 연결에 실패했습니다. 네트워크를 확인하고 다시 시도해 주세요.") from None
    except ModelAnswerError:
        raise
    except (AttributeError, ValueError, TypeError, KeyError, IndexError):
        raise ModelAnswerError("OpenRouter 응답 형식을 검증하지 못했습니다. 다시 시도해 주세요.") from None
