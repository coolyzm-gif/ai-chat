"""전생 판정소 — Streamlit + Groq + optional OpenAI image generation."""

import base64
import json
import os
import secrets

import streamlit as st
from groq import Groq
from openai import OpenAI


st.set_page_config(page_title="전생 판정소", page_icon="🪨", layout="centered")

CATALOG = {
    "사물": (
        "조약돌", "완두콩", "모래알", "몽당연필",
        "못", "문고리", "뚜껑", "감자",
        "양초", "지도", "나무토막", "책갈피",
        "양말", "단추", "동전", "의자",
    ),
    "동물과 식물": (
        "개미", "잡초", "달팽이", "비둘기",
        "참새", "갈매기", "잉어", "고양이",
        "버섯", "민들레", "염소", "새우",
        "바퀴벌레", "게", "다람쥐", "해파리",
    ),
    "사람": (
        "병사", "대장장이", "점술사", "회계사",
        "사서", "음악가", "선원", "석공",
        "시종", "종지기", "야간 경비원", "서기",
        "우산 수리공", "여관 주인", "정원사", "문지기",
    ),
    "전설 속 존재": (
        "구름 정령", "드래곤", "지니", "운명의 정령",
        "도깨비", "그리핀", "불사조", "토끼 신령",
        "마녀", "요정", "해룡", "스핑크스",
        "구미호", "그림자 신", "천둥 신", "숲의 수호자",
    ),
}

SYSTEM_PROMPT = """너는 '전생 판정소'의 작가다. 전생은 재미로 보는 허구다.
지정된 전생의 정체를 바꾸지 말고, 그 존재로 살았던 짧은 이야기를 쓴다.
사용자 답변은 어울릴 때만 가볍게 반영한다.

한국어로 자연스럽게 이야기한다. 한 사건이 시작되어 어떻게 되었는지 순서대로
이어지게 쓰고, 진지하게 설명하다가 한두 번 능청스럽게 웃긴다.
평범한 '개미'나 '잡초'를 멋진 존재로 바꾸지 말고 생활감 있게 다룬다.
딱딱한 보고서, 억지 밈, 매 문장마다 농담, 교훈, 뜬금없는 세계관 전개를 피한다.

출력은 다음 순서로만 쓴다.
1. 전생 이야기 3~4개의 짧은 문단. 첫 문장에서 장소와 정체를 알 수 있게 한다.
   한 사건의 원인과 결과가 이어지게 쓴다.
2. '현생에 남은 흔적' 제목과 이야기 속 사건에서 이어진 구체적인 습관 두 문장.
3. '전생의 마지막 소원' 제목과 앞 이야기에서 이어지는 능청스러운 한 문장.
첫 문장은 '당신의 전생은'으로 시작한다. 장소와 사건이 서로 자연스럽게 이어져야 한다.
중괄호, 따옴표, JSON 키, 코드 블록, 작성 과정 설명 없이 결과 본문만 쓴다."""


def secret_value(name):
    """Allow local input, environment variables, or Streamlit Cloud secrets."""
    if os.getenv(name):
        return os.environ[name]
    try:
        return st.secrets.get(name, "")
    except (FileNotFoundError, KeyError):
        return ""


def write_past_life(api_key, model, title, category, nickname, habit, mood, incident):
    response = Groq(api_key=api_key).chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"전생 정체: {title}\n분류: {category}\n"
                    f"별명: {nickname or '익명'}\n습관: {habit}\n"
                    f"오늘의 상태: {mood}\n최근의 사소한 일: {incident or '없음'}\n"
                    "이 정체에 맞는 새로운 전생 기록을 써 줘."
                ),
            },
        ],
        temperature=0.85,
        max_tokens=1800,
    )
    story = response.choices[0].message.content
    if not story or not story.strip():
        raise ValueError("빈 응답이 돌아왔어.")
    return story.strip()

def readable_story(content):
    """Turn a model's accidental JSON response into readable Korean prose."""
    raw = content.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = "\n".join(raw.splitlines()[1:-1]).strip()

    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return raw

    if isinstance(parsed, str):
        return parsed.strip()
    if not isinstance(parsed, dict):
        return raw

    fields = (
        ("전생 이야기", ("전생 이야기", "story")),
        ("현생에 남은 흔적", ("현생에 남은 흔적", "trace")),
        ("전생의 마지막 소원", ("전생의 마지막 소원", "last_words")),
    )
    parts = []
    for heading, keys in fields:
        value = next((parsed[key] for key in keys if isinstance(parsed.get(key), str)), "")
        if value.strip():
            parts.append(value.strip() if heading == "전생 이야기" else f"### {heading}\n\n{value.strip()}")

    if parts:
        return "\n\n".join(parts)
    return "\n\n".join(value.strip() for value in parsed.values() if isinstance(value, str)) or raw


def generate_image(api_key, prompt):
    response = OpenAI(api_key=api_key).images.generate(
        model="gpt-image-2.6-flare",
        prompt=prompt,
        n=1,
        size="1024x1536",
        quality="medium",
    )
    if not response.data or not response.data[0].b64_json:
        raise ValueError("이미지 데이터가 비어 있어.")
    return base64.b64decode(response.data[0].b64_json)


def image_error_message(error):
    status = getattr(error, "status_code", None)
    code = getattr(error, "code", None)
    body = getattr(error, "body", None)
    if not code and isinstance(body, dict):
        code = body.get("code") or body.get("error", {}).get("code")

    if status == 401:
        advice = "OpenAI API 키가 유효하지 않아. 이미지용 키를 다시 확인해 줘."
    elif status == 403:
        advice = "이미지 모델에 접근할 권한이 없어. API 프로젝트 권한이나 조직 인증 상태를 확인해 줘."
    elif status == 429 and code in {
        "insufficient_quota", "credit_balance_exhausted",
        "organization_spend_limit_exceeded", "project_spend_limit_exceeded",
        "organization_usage_limit_exceeded",
    }:
        advice = "OpenAI API 잔액 또는 사용 한도에 걸렸어. API 플랫폼의 Billing과 Limits를 확인해 줘."
    elif status == 429:
        advice = "이미지 API 요청 제한에 걸렸어. 잠시 뒤 다시 시도해 줘."
    elif status == 400:
        advice = "이미지 생성 요청이 거절됐어. 모델 사용 권한이나 요청 설정을 확인해 줘."
    elif status and status >= 500:
        advice = "이미지 서버에 일시적인 문제가 생겼어. 잠시 뒤 다시 시도해 줘."
    else:
        advice = "이미지 생성에 실패했어. API 연결과 키 설정을 확인해 줘."

    details = ", ".join(str(part) for part in (status, code) if part)
    return f"{advice} (오류: {details})" if details else advice


st.markdown(
    """<style>
    .stApp {background: #101012; color: #ece8dd;}
    [data-testid="stSidebar"] {background: #19191b;}
    h1, h2, h3 {color: #f3ede2;}
    .eyebrow {color: #e8a36b; letter-spacing: .24em; font-size: .78rem;}
    .intro {color: #bdb8ae; font-size: 1.06rem; line-height: 1.7;}
    .result-header {border-top: 1px solid #66544b; padding-top: 1.4rem;}
    .result-type {color: #e8a36b; letter-spacing: .12em; font-size: .83rem;}
    .stButton button[kind="primary"] {background: #dc7a42; color: #181311; border: 0;}
    </style>""",
    unsafe_allow_html=True,
)

st.markdown('<div class="eyebrow">PAST LIFE ARCHIVE</div>', unsafe_allow_html=True)
st.title("전생 판정소")
st.markdown(
    '<p class="intro">당신의 전생을 찾아드립니다. 왕국을 구했을 수도 있고, 왕국의 의자 밑에 있었을 수도 있습니다.</p>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("API 설정")
    stored_groq = secret_value("GROQ_API_KEY")
    stored_openai = secret_value("OPENAI_API_KEY")
    groq_key = stored_groq or st.text_input("Groq API Key", type="password")
    image_key = stored_openai or st.text_input("OpenAI API Key · 이미지용", type="password")
    if stored_groq:
        st.caption("Groq 키 연결됨")
    if stored_openai:
        st.caption("이미지 키 연결됨")
    model = st.selectbox("설명 생성 모델", ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"])
    st.caption("이미지 생성에는 별도의 OpenAI API 사용량이 발생할 수 있어.")

with st.form("past_life_form"):
    nickname = st.text_input("이름 또는 별명", max_chars=20, placeholder="없으면 익명으로 판정")
    habit = st.selectbox(
        "자주 하는 행동",
        ["괜히 물건을 정리한다", "약속보다 일찍 도착한다", "미루다가 한 번에 해결한다", "눈치를 빨리 챈다", "별일 아닌데 자부심을 느낀다", "어디서든 잘 잔다"],
    )
    mood = st.selectbox("오늘의 상태", ["평범함", "조금 지침", "근거 없이 자신감 있음", "억울함", "괜히 설렘"])
    incident = st.text_input("최근 있었던 사소한 일 · 선택", max_chars=120, placeholder="예: 버스를 눈앞에서 놓쳤다")
    make_image = st.checkbox("결과 이미지도 생성", value=bool(image_key), disabled=not bool(image_key))
    submitted = st.form_submit_button("내 전생 확인하기", type="primary", use_container_width=True)

if submitted:
    if not groq_key:
        st.warning("왼쪽에서 Groq API Key를 입력해 줘.")
    else:
        category = secrets.choice(tuple(CATALOG))
        title = secrets.choice(CATALOG[category])
        with st.spinner("남아 있는 전생 기록을 찾는 중..."):
            try:
                story = readable_story(write_past_life(groq_key, model, title, category, nickname, habit, mood, incident))
            except Exception as error:
                st.error(f"전생 기록을 불러오지 못했어. API 키와 모델 설정을 확인해 줘. ({error})")
            else:
                st.session_state.result = {
                    "category": category,
                    "title": title,
                    "nickname": nickname or "익명",
                    "story": story,
                    "image_prompt": (
                        "Create a vertical illustrated past-life card. The main subject is "
                        f"{title}. Depict the setting and event in this Korean story: {story}. "
                        "Storybook realism, expressive details, cinematic lighting. "
                        "No words, numbers, border or watermark."
                    ),
                    "image_bytes": None,
                    "image_error": None,
                }
                if make_image:
                    with st.spinner("전생의 모습을 복원하는 중..."):
                        try:
                            st.session_state.result["image_bytes"] = generate_image(image_key, st.session_state.result["image_prompt"])
                        except Exception as error:
                            st.session_state.result["image_error"] = image_error_message(error)

result = st.session_state.get("result")
if result:
    st.markdown('<div class="result-header"><span class="result-type">전생 기록 · ' + result["category"] + '</span></div>', unsafe_allow_html=True)
    st.header(result["title"])
    st.caption(f"{result['nickname']}님의 기록")

    if result["image_bytes"]:
        st.image(result["image_bytes"], use_container_width=True)
        st.download_button(
            "전생 이미지 저장",
            data=result["image_bytes"],
            file_name="past_life.png",
            mime="image/png",
        )
    elif result["image_error"]:
        st.warning(result["image_error"])

    display_story = readable_story(result["story"])
    st.markdown(display_story)

    if image_key and not result["image_bytes"]:
        if st.button("이 전생의 이미지 생성하기", use_container_width=True):
            with st.spinner("전생의 모습을 복원하는 중..."):
                try:
                    result["image_bytes"] = generate_image(image_key, result["image_prompt"])
                    result["image_error"] = None
                    st.rerun()
                except Exception as error:
                    result["image_error"] = image_error_message(error)
                    st.error(result["image_error"])

    text_result = f"전생 판정 — {result['title']}\n\n{display_story}"
    st.download_button("결과 글 저장", data=text_result, file_name="past_life.txt", mime="text/plain")
    st.caption("이 결과는 재미로 보는 창작 이야기야.")



