import os, httpx, streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_URL  = f"http://{API_HOST}:{API_PORT}/api/chat"

st.set_page_config(page_title="JeevAI", layout="centered")
st.title("JeevAI 🌿")
st.caption("A warm, local-first mental health companion. Not medical advice.")

# Optional: quick backend health check
try:
    ping = httpx.get(f"http://{API_HOST}:{API_PORT}/health", timeout=5.0)
    if ping.status_code == 200:
        st.success("Backend: online")
    else:
        st.error(f"Backend responded with {ping.status_code}")
except Exception as e:
    st.error(f"Backend unreachable at http://{API_HOST}:{API_PORT} — {e}")
    st.stop()

with st.expander("Safety & Crisis", expanded=False):
    st.write("If you are in immediate danger, call your local emergency number. In Canada/US, call or text **9-8-8** (24/7).")

if "history" not in st.session_state:
    st.session_state.history = []

cc = st.selectbox("Country (for helplines)", ["", "CA", "US", "IN"], index=1)
user_msg = st.text_area("What's on your mind?", placeholder="Describe how you're feeling or what's happening...")

col1, col2 = st.columns([1,1])
with col1:
    top_k = st.slider("Context depth", min_value=3, max_value=8, value=5, step=1)
with col2:
    go = st.button("Send", use_container_width=True)

if go:
    if not user_msg.strip():
        st.warning("Please type a message.")
    else:
        with st.spinner("Thinking..."):
            payload = {"message": user_msg.strip(), "country_code": cc or None, "top_k": top_k}
            try:
                r = httpx.post(API_URL, json=payload, timeout=60.0)
                r.raise_for_status()
                data = r.json()

                # Chat history
                st.session_state.history.append(("You", user_msg.strip()))
                st.session_state.history.append(("JeevAI", data.get("reply", "")))

                # Emotions
                st.write("**Detected emotions:** ", ", ".join(data.get("emotions", [])) or "—")

                # Safety flags
                if data.get("red_flags"):
                    st.error("Safety flags detected. Helpline information shown above.")

                # Sources + References (keep INSIDE try-success block so 'data' is defined)
                srcs = data.get("sources", [])
                if srcs:
                    st.subheader("Sources")
                    for s in srcs:
                        st.write(f"- {s['title']}  \n`{s['path']}`  (score: {s['score']:.3f})")

                    st.write("**References**")
                    for i, s in enumerate(srcs, start=1):
                        st.write(f"[{i}] {s['title']} — `{s['path']}`")

            except httpx.HTTPStatusError as e:
                st.error(f"Server error {e.response.status_code} for {e.request.url}")
            except Exception as e:
                st.error(f"Request failed: {e}")

# Conversation history
if st.session_state.history:
    st.subheader("Conversation")
    for speaker, text in st.session_state.history:
        st.markdown(f"**{speaker}:** {text}")
