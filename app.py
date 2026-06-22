import os

import streamlit as st
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# 페이지 설정
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Gemini 챗봇",
    page_icon="💬",
    layout="centered",
)

# 사용 가능한 모델 목록
MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
]


# ---------------------------------------------------------------------------
# API 키 로드
#   - Streamlit Community Cloud: 앱 설정의 Secrets (st.secrets)
#   - 로컬 개발: 환경변수 GEMINI_API_KEY 또는 .streamlit/secrets.toml
# ---------------------------------------------------------------------------
def get_api_key() -> str | None:
    # st.secrets 가 없는 환경(로컬에서 secrets.toml 미설정)에서는 예외가 날 수 있어 try 처리
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY")


@st.cache_resource
def get_client(api_key: str) -> genai.Client:
    """API 키당 한 번만 클라이언트를 생성해 재사용한다."""
    return genai.Client(api_key=api_key)


# ---------------------------------------------------------------------------
# 사이드바 설정
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ 설정")

    model = st.selectbox("모델", MODELS, index=0)

    system_instruction = st.text_area(
        "시스템 프롬프트",
        value="당신은 친절하고 똑똑한 한국어 AI 비서입니다. 명확하고 간결하게 답변하세요.",
        height=120,
    )

    temperature = st.slider("창의성 (temperature)", 0.0, 2.0, 0.7, 0.1)

    if st.button("🗑️ 대화 초기화", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(
        "API 키는 Streamlit Cloud의 **Secrets** 또는 환경변수 "
        "`GEMINI_API_KEY` 로 주입됩니다."
    )


# ---------------------------------------------------------------------------
# API 키 확인
# ---------------------------------------------------------------------------
api_key = get_api_key()
if not api_key:
    st.title("💬 Gemini 챗봇")
    st.error(
        "**GEMINI_API_KEY 가 설정되지 않았습니다.**\n\n"
        "- Streamlit Community Cloud: 앱 → Settings → Secrets 에 "
        "`GEMINI_API_KEY = \"...\"` 추가\n"
        "- 로컬 실행: 환경변수 `GEMINI_API_KEY` 설정 또는 "
        "`.streamlit/secrets.toml` 작성"
    )
    st.stop()

client = get_client(api_key)


# ---------------------------------------------------------------------------
# 대화 기록 초기화 및 출력
# ---------------------------------------------------------------------------
st.title("💬 Gemini 챗봇")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    avatar = "🧑" if msg["role"] == "user" else "🤖"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])


# ---------------------------------------------------------------------------
# 응답 스트리밍 헬퍼
# ---------------------------------------------------------------------------
def stream_response(history: list[dict]):
    """세션의 대화 기록을 Gemini 형식으로 변환해 스트리밍 응답을 생성한다."""
    contents = [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part.from_text(text=m["content"])],
        )
        for m in history
    ]

    response = client.models.generate_content_stream(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction or None,
            temperature=temperature,
        ),
    )
    for chunk in response:
        if chunk.text:
            yield chunk.text


# ---------------------------------------------------------------------------
# 사용자 입력 처리
# ---------------------------------------------------------------------------
if prompt := st.chat_input("메시지를 입력하세요…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🤖"):
        try:
            full_response = st.write_stream(stream_response(st.session_state.messages))
        except Exception as e:  # API 오류를 사용자에게 표시
            st.error(f"오류가 발생했습니다: {e}")
            st.stop()

    st.session_state.messages.append({"role": "assistant", "content": full_response})
