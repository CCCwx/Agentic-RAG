import streamlit as st
from agent.corrective_graph import run_rag_events
from rag.vision import read_asset
import uuid
from dotenv import load_dotenv
load_dotenv()

# 标题：Robust Agentic RAG v2.0
st.title("Robust Agentic RAG Assistant")
st.divider()

if "use_rag_graph" not in st.session_state:
    st.session_state["use_rag_graph"] = True

if "message" not in st.session_state:
    st.session_state["message"] = []

# Thread ID：同一 thread 内多轮对话；若启用 PostgreSQL 则跨会话持久化
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = str(uuid.uuid4())

# 若配置了 DATABASE_URL，初始化 PostgreSQL 长期记忆表
try:
    from utils.postgres_memory import is_available, create_tables_if_not_exists
    if is_available():
        create_tables_if_not_exists()
except Exception:
    pass


def display_message(message):
    with st.chat_message(message["role"]):
        sources = message.get("sources", [])
        if not sources:
            st.write(message["content"])
            return
        st.text(message["display"])
        with st.expander(f"查看原文依据（{len(sources)} 条）"):
            shown = set()
            for item in sources:
                kind = "网络摘要" if item["kind"] == "web" else "本地文档"
                st.caption(f"【{item['number']}】{kind}")
                if item.get("visual_rank"):
                    st.caption(f"该页在视觉检索中排名第 {item['visual_rank']}")
                st.text(item["source"] if item["url"] else item["location"])
                st.text(item["quote"])
                image_id = item.get("image_id")
                if image_id and image_id not in shown:
                    shown.add(image_id)
                    try:
                        st.image(read_asset(image_id), caption=f"{item['source']} · 第 {item['page'] + 1} 页")
                    except (ValueError, OSError):
                        st.caption("原页预览不可用，请核对源文件。")
                if item["url"]:
                    st.link_button("打开来源网页", item["url"])


for message in st.session_state["message"]:
    display_message(message)

# 用户输入提示词
prompt = st.chat_input()

if prompt:
    st.chat_message("user").write(prompt)
    st.session_state["message"].append({"role": "user", "content": prompt})

    # 对话历史：优先从 PostgreSQL 长期记忆加载，否则用当前 session 消息（不含本条）
    thread_id = st.session_state["thread_id"]
    try:
        from utils.postgres_memory import is_available, get_recent_messages, add_message
        if is_available():
            chat_history = get_recent_messages(thread_id, limit=50)
        else:
            chat_history = st.session_state["message"][:-1]
    except Exception:
        chat_history = st.session_state["message"][:-1]

    progress = st.empty()
    for event in run_rag_events(prompt, thread_id=thread_id, chat_history=chat_history):
        if event["type"] == "progress":
            progress.info(event["label"])
            continue
        assistant_content = event["history_text"]
        st.session_state["message"].append({
            "role": "assistant", "content": assistant_content,
            "display": event["answer"], "sources": event["sources"],
        })
    progress.empty()

    # 若启用 PostgreSQL 长期记忆，写入本轮 user 与 assistant 消息
    try:
        from utils.postgres_memory import is_available, add_message
        if is_available():
            add_message(thread_id, "user", prompt)
            add_message(thread_id, "assistant", assistant_content)
    except Exception:
        pass

    st.rerun()
