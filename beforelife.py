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
    "하찮은 사물": (
        "용왕의 옥좌 밑에 끼어 있던 조약돌",
        "왕의 식탁에서 굴러 떨어진 완두콩",
        "국왕의 신발 속에서 발견된 모래 한 알",
        "끝까지 안 써지고 서랍에 남은 몽당연필",
        "대장간에서 평생 망치만 맞은 못",
        "해적선의 삐걱거리는 문고리",
        "궁궐 장독대의 세 번째 뚜껑",
        "마녀의 냄비 바닥에 붙은 감자 조각",
        "고대 신전의 마지막 남은 양초",
        "용사의 지도에서 지워진 길 표시",
        "여관 식탁에서 다리 대신 쓰이던 나무토막",
        "백 년 동안 아무도 펼치지 않은 책갈피",
        "성문 앞에서 매일 차이던 작은 돌",
        "유령선 선장의 외짝 양말",
        "왕실 화분의 배수구를 막은 단추",
        "마법사의 주머니에서 잊힌 동전",
    ),
    "동물과 식물": (
        "왕실 정원에서 퇴근을 거부한 달팽이",
        "전쟁터의 소식을 먼저 들은 비둘기",
        "마녀의 까마귀 옆자리에서 졸던 참새",
        "해적선을 따라다니던 이름 없는 갈매기",
        "수도원 연못의 유난히 눈치 빠른 잉어",
        "신전 계단에서 낮잠 자던 고양이",
        "왕의 비밀회의를 엿들은 버섯",
        "용의 동굴 앞에서 자란 민들레",
        "서커스단 탈출 계획만 세우던 염소",
        "성벽 틈에서 꿋꿋이 핀 잡초",
        "왕비의 금붕어와 사이가 나빴던 새우",
        "유령 저택의 유일한 생존자였던 바퀴벌레",
        "바다 마녀의 계약서를 먹은 게",
        "눈사람의 어깨에 둥지를 튼 까치",
        "숲의 현자에게 길을 잘못 알려준 다람쥐",
        "달빛을 받으면 괜히 자신감이 생기던 해파리",
    ),
    "이름 없는 인물": (
        "왕의 초상화에 배경으로만 그려진 병사",
        "전설의 검을 닦기만 했던 대장장이 조수",
        "매번 예언의 뒷부분을 놓친 견습 점술사",
        "드래곤 퇴치 원정대의 회계 담당",
        "마법학교에서 분실물만 찾던 사서",
        "왕실 연회에서 박수 시작 타이밍을 정하던 사람",
        "해적단의 유일한 멀미 환자",
        "영웅의 동상을 세우고 이름이 누락된 석공",
        "천하제일 검객의 신발끈을 묶어주던 시종",
        "왕국에서 가장 조용한 종지기",
        "불사조 출몰 신고를 받던 야간 당직자",
        "신탁을 받아 적다가 잉크를 쏟은 서기",
        "고대 도시의 마지막 우산 수리공",
        "괴물 습격 때 간판부터 챙긴 여관 주인",
        "황금 사과 경비를 맡고 잠든 정원사",
        "바다 왕국의 출입증을 검사하던 문지기",
    ),
    "전설 속 존재": (
        "비 오는 날에만 출근하던 하급 구름 정령",
        "용암은 무서워했던 어린 드래곤",
        "소원을 들어주고 영수증을 요구하던 지니",
        "영웅의 운명을 적다가 오타를 낸 운명의 정령",
        "무지개 끝의 자리를 선점한 도깨비",
        "왕국을 지켰지만 길치였던 그리핀",
        "첫 비행에 실패하고 등산을 택한 불사조",
        "달의 뒷면에서 야근하던 토끼 신령",
        "저주를 깜빡하고 사과하러 온 마녀",
        "사람들에게 무서워 보이고 싶었던 요정 왕",
        "바다의 물결 높이를 조절하던 해룡",
        "전설의 문을 지키다 비밀번호를 잊은 스핑크스",
        "사람을 홀리기보다 길 안내를 잘했던 구미호",
        "일식 때마다 뭔가 있어 보이려던 그림자 신",
        "번개를 맡았지만 정전이 무서웠던 천둥 신",
        "세계수의 잎사귀를 하나씩 세던 숲의 수호자",
    ),
}

RESULT_SCHEMA = {
    "type": "object",
    "properties": {
        "era": {"type": "string"},
        "story": {"type": "string"},
        "trace": {"type": "string"},
        "last_words": {"type": "string"},
        "image_prompt": {"type": "string"},
    },
    "required": ["era", "story", "trace", "last_words", "image_prompt"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """너는 '전생 판정소'의 작가다. 전생은 오락을 위한 허구다.
주어진 전생의 정체는 절대 바꾸지 말고, 사용자의 답변을 아주 가볍게 반영한다.
첫 예시의 리듬과 유머를 참고하되 문장을 복사하거나 모든 이야기를 같은 전개로 만들지 마라.

예시 리듬: '그렇게 327년간 왕국의 중심을 잡았다. 물리적으로.'
'포상은 없었다. 이름도 없었다. 궁궐에서 당신을 부르는 말은 “아, 그 밑에 낀 거?”였다.'

era: 그럴듯하지만 허구인 시대나 장소를 짧게 쓴다.
story: 한국어로 4~6개의 짧은 문단, 총 220~380자. 진지한 해설자의 목소리로
터무니없이 구체적인 사건을 설명한다. 심각한 상황에서 사소한 역할을 맡거나,
사소한 상황에서 엄청난 자부심을 갖는 반전이 좋다. 최소 두 번 웃길 것.
억지 밈, 유행어, 설명하는 농담, 장황한 교훈, 조롱과 혐오 표현은 피한다.
trace: '현생에 남은 흔적'에 들어갈 두 문장. 전생의 일과 지금의 작은 습관을 연결한다.
last_words: 전생의 마지막 소원이나 마지막 말 한 문장. 조금 뻔뻔하고 웃기게.
image_prompt: 같은 전생을 그리는 영어 이미지 프롬프트. 주인공의 정확한 정체,
시대, 행동, 주변 인물과 코믹한 크기 대비를 명시한다. 세로형 수집 카드 일러스트,
영화 같은 빛, 풍부한 질감, 표정과 상황 중심. 글자, 숫자, 테두리, 워터마크 금지.
JSON의 다섯 필드만 반환한다."""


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
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "past_life", "strict": True, "schema": RESULT_SCHEMA},
        },
        temperature=0.85,
        max_tokens=1800,
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("빈 응답이 돌아왔어.")
    return json.loads(content)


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
                record = write_past_life(groq_key, model, title, category, nickname, habit, mood, incident)
            except Exception as error:
                st.error(f"전생 기록을 불러오지 못했어. API 키와 모델 설정을 확인해 줘. ({error})")
            else:
                st.session_state.result = {
                    "category": category,
                    "title": title,
                    "nickname": nickname or "익명",
                    **record,
                    "image_bytes": None,
                    "image_error": None,
                }
                if make_image:
                    with st.spinner("전생의 모습을 복원하는 중..."):
                        try:
                            st.session_state.result["image_bytes"] = generate_image(image_key, record["image_prompt"])
                        except Exception as error:
                            st.session_state.result["image_error"] = image_error_message(error)

result = st.session_state.get("result")
if result:
    st.markdown('<div class="result-header"><span class="result-type">전생 기록 · ' + result["category"] + '</span></div>', unsafe_allow_html=True)
    st.header(result["title"])
    st.caption(f"{result['nickname']}님의 기록 · {result['era']}")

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

    st.markdown(result["story"])
    st.subheader("현생에 남은 흔적")
    st.write(result["trace"])
    st.subheader("전생의 마지막 소원")
    st.write(f'“{result["last_words"]}”')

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

    text_result = (
        f"전생 판정 — {result['title']}\n{result['era']}\n\n"
        f"{result['story']}\n\n현생에 남은 흔적\n{result['trace']}\n\n"
        f"전생의 마지막 소원\n{result['last_words']}"
    )
    st.download_button("결과 글 저장", data=text_result, file_name="past_life.txt", mime="text/plain")
    st.caption("이 결과는 재미로 보는 창작 이야기야.")



