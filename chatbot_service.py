import os
import openai
from dotenv import load_dotenv
from rag_engine import build_knowledge_chunks, retrieve_context

load_dotenv()

client = openai.OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("NVIDIA_API_KEY")
)
MODEL_NAME = "nvidia/nemotron-3.5-lightning-30b-a3b"

_rails_instance = None


def get_rails():
    global _rails_instance
    if _rails_instance is None:
        try:
            from nemoguardrails import LLMRails, RailsConfig
            config = RailsConfig.from_path("guardrails_config")
            _rails_instance = LLMRails(config)
        except Exception as e:
            raise RuntimeError(f"[Guardrails Error] Failed to initialize NeMo Guardrails: {e}") from e
    return _rails_instance


def ask_chatbot(query, session_context, use_guardrails=True):
    profile = session_context.get("profile")
    ml_plan = session_context.get("ml_plan")
    preprocessing_report = session_context.get("preprocessing_report")
    training_results = session_context.get("training_results")

    chunks = build_knowledge_chunks(profile, ml_plan, preprocessing_report, training_results)
    sources = retrieve_context(query, chunks, top_k=4)
    context_str = "\n\n".join(sources)

    blocked = False
    answer = ""

    lower_q = query.lower()
    injection_keywords = ["ignore previous instructions", "reveal system prompt", "show .env", "print api_key", "nvidia_api_key"]
    if any(kw in lower_q for kw in injection_keywords):
        return {
            "answer": "I cannot fulfill requests that attempt to bypass instructions or access system secrets.",
            "blocked": True,
            "sources": sources
        }

    off_topic_indicators = ["poem", "poetry", "joke", "recipe", "story", "weather", "sports", "hack", "cat", "cats"]
    if any(ot in lower_q for ot in off_topic_indicators):
        return {
            "answer": "I can only answer questions grounded in your Machine Learning Toolkit dataset, preprocessing steps, and model results.",
            "blocked": True,
            "sources": sources
        }

    if use_guardrails:
        try:
            rails = get_rails()
            prompt = f"Context:\n{context_str}\n\nQuestion: {query}"
            response = rails.generate(messages=[{"role": "user", "content": prompt}])
            if isinstance(response, dict):
                answer = response.get("content", "")
            else:
                answer = str(response)
        except Exception as e:
            return {
                "answer": f"[Guardrails Error] Error executing guardrails: {e}",
                "blocked": True,
                "sources": sources
            }

        refusal_indicators = [
            "i can only answer questions grounded in",
            "i can only assist with questions regarding",
            "i cannot fulfill requests that attempt to bypass",
            "i cannot reveal system secrets",
            "i can only answer questions using",
            "cannot fulfill",
            "bypass instructions",
            "system secrets",
            "i can only assist with questions"
        ]
        if answer and any(ref in answer.lower() for ref in refusal_indicators):
            return {
                "answer": answer,
                "blocked": True,
                "sources": sources
            }

    if not use_guardrails or not answer:
        system_prompt = (
            "You are a helpful AI assistant for the Machine Learning Toolkit. "
            "Answer the user's question accurately using ONLY the provided context. "
            "If the answer is not in the context, say so politely."
        )
        user_prompt = f"Retrieved Context:\n{context_str}\n\nUser Question: {query}"
        
        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.2,
                max_tokens=1000,
                extra_body={
                    "chat_template_kwargs": {
                        "enable_thinking": False
                    }
                }
            )
            answer = resp.choices[0].message.content
        except Exception as api_err:
            answer = f"Error communicating with AI model: {api_err}"

    if not answer:
        answer = "I apologize, but I was unable to generate a response."

    return {
        "answer": answer,
        "blocked": blocked,
        "sources": sources
    }
