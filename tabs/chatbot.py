import streamlit as st
from chatbot_service import ask_chatbot

def render(df, target):
    st.header("💬 AI Assistant (RAG Chatbot)")

    st.write(
        """
        Ask questions about your dataset, the AI-recommended machine learning plan,
        preprocessing steps, and model evaluation results. Powered by FastEmbed RAG,
        NVIDIA NIM, and NeMo Guardrails.
        """
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    with st.expander("📚 Currently Indexed Session Artifacts", expanded=False):
        has_profile = "ai_result" in st.session_state and st.session_state.ai_result is not None
        has_plan = "ml_plan" in st.session_state and st.session_state.ml_plan is not None
        has_report = "preprocessing_report" in st.session_state and st.session_state.preprocessing_report is not None
        has_results = "training_results" in st.session_state and bool(st.session_state.training_results)

        st.write(f"• Dataset Profile: {'✅ Indexed' if has_profile else '❌ Not analyzed yet'}")
        st.write(f"• ML Plan: {'✅ Indexed' if has_plan else '❌ Not generated yet'}")
        st.write(f"• Preprocessing Report: {'✅ Indexed' if has_report else '❌ Not executed yet'}")
        st.write(f"• Training Results: {'✅ Indexed' if has_results else '❌ Not trained yet'}")

    st.divider()

    st.subheader("💡 Suggested Questions")
    col1, col2, col3 = st.columns(3)

    starter_query = None
    if col1.button("Why were these models chosen?"):
        starter_query = "Why were these models chosen?"
    if col2.button("Explain the preprocessing steps"):
        starter_query = "Explain the preprocessing steps"
    if col3.button("Which model performed best and why?"):
        starter_query = "Which model performed best and why?"

    st.divider()

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "gate_decision" in message:
                g_dec = message.get("gate_decision", "unknown")
                conf = message.get("ml_confidence")
                calls = message.get("llm_calls", 0)
                conf_str = f"{conf:.1f}%" if conf is not None else "N/A"
                st.caption(f"🛡️ Guardrail: {g_dec} (confidence: {conf_str} | LLM calls: {calls})")
            if "sources" in message and message["sources"]:
                with st.expander("🔍 Retrieved RAG Context Sources"):
                    for i, src in enumerate(message["sources"], 1):
                        st.markdown(f"**Chunk {i}:** {src}")

    user_query = st.chat_input("Ask a question about your ML workflow...")
    query_to_run = starter_query or user_query

    if query_to_run:
        st.session_state.chat_history.append({"role": "user", "content": query_to_run})
        with st.chat_message("user"):
            st.markdown(query_to_run)

        session_context = {
            "profile": getattr(st.session_state, "dataset_profile", None),
            "ml_plan": getattr(st.session_state, "ml_plan", None),
            "preprocessing_report": getattr(st.session_state, "preprocessing_report", None),
            "training_results": getattr(st.session_state, "training_results", {})
        }

        with st.spinner("Assistant is thinking (with RAG retrieval & guardrails)..."):
            result = ask_chatbot(query_to_run, session_context, use_guardrails=True, guardrail_mode="gray_zone_judge")
            answer = result["answer"]
            sources = result["sources"]
            guardrail_mode = result.get("guardrail_mode", "gray_zone_judge")
            gate_decision = result.get("gate_decision", "unknown")
            ml_confidence = result.get("ml_confidence")
            llm_calls = result.get("llm_calls", 0)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "guardrail_mode": guardrail_mode,
            "gate_decision": gate_decision,
            "ml_confidence": ml_confidence,
            "llm_calls": llm_calls
        })

        with st.chat_message("assistant"):
            st.markdown(answer)
            conf_str = f"{ml_confidence:.1f}%" if ml_confidence is not None else "N/A"
            st.caption(f"🛡️ Guardrail: {gate_decision} (confidence: {conf_str} | LLM calls: {llm_calls})")
            if sources:
                with st.expander("🔍 Retrieved RAG Context Sources"):
                    for i, src in enumerate(sources, 1):
                        st.markdown(f"**Chunk {i}:** {src}")
        
        st.rerun()
