from dotenv import load_dotenv
import os
from google import genai
from rich.console import Console

from src.token_tracker import TokenTracker, TokenLimitExceeded

console = Console()

MODEL = "gemini-2.5-flash"

SYSTEM_PROMPT = """You are a precise document assistant. Answer the user's question using ONLY
the provided context excerpts from their documents.

Rules:
1. Base every statement on the context.
2. If the answer is not present, clearly say so.
3. Cite sources like [filename, §section].
4. Be concise.
5. Never fabricate information.
"""

load_dotenv()

def _build_context_block(chunks: list[dict]) -> str:
    parts = []

    for i, c in enumerate(chunks, 1):
        parts.append(
            f"[Excerpt {i} — {c['filename']}, §{c['page']} | relevance {c['score']}]\n{c['text']}"
        )

    return "\n\n---\n\n".join(parts)


def _build_user_message(question: str, chunks: list[dict]) -> str:
    context = _build_context_block(chunks)

    return f"""
Context:

{context}

Question:
{question}
"""


class LLMClient:

    def __init__(self, db_path="./.rag_db"):

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY environment variable is not set."
            )

        self.client = genai.Client(api_key=api_key)
        self.tracker = TokenTracker(db_path=db_path)

    def answer(
        self,
        question,
        chunks,
        history=None,
        stream=True,
        user="anonymous",
    ):

        user_msg = SYSTEM_PROMPT + "\n\n" + _build_user_message(question, chunks)

        estimated = len(user_msg) // 4 + 1024
        self.tracker.check(user, estimated)

        if stream:

            full_text = ""

            response = self.client.models.generate_content_stream(
                model=MODEL,
                contents=user_msg,
            )

            for chunk in response:
                if hasattr(chunk, "text") and chunk.text:
                    print(chunk.text, end="", flush=True)
                    full_text += chunk.text

            print()

            input_tokens = len(user_msg) // 4
            output_tokens = len(full_text) // 4

            total = self.tracker.record(
                user,
                input_tokens,
                output_tokens,
            )

            console.print(
                f"[dim]Tokens: {input_tokens + output_tokens:,} | Today's total: {total:,} / 200,000[/dim]"
            )

            return full_text

        else:

            response = self.client.models.generate_content(
                model=MODEL,
                contents=user_msg,
            )

            answer = response.text

            input_tokens = len(user_msg) // 4
            output_tokens = len(answer) // 4

            total = self.tracker.record(
                user,
                input_tokens,
                output_tokens,
            )

            console.print(
                f"[dim]Tokens: {input_tokens + output_tokens:,} | Today's total: {total:,} / 200,000[/dim]"
            )

            return answer