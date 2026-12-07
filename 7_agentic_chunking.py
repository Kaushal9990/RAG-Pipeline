import json
import os
import re
import sys
import urllib.request


def split_into_sentences(text: str) -> list[str]:
    """Split text on sentence endings while keeping the ending punctuation."""
    text = re.sub(r"\s+", " ", text.strip())
    sentences = re.findall(r"[^.!?]+(?:[.!?]+|$)", text)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


class AgenticChunker:
    def __init__(self, api_key: str | None = None, model: str = "gpt-4o-mini"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = os.getenv("OPENAI_MODEL", model)
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

    def ask_llm(self, current_chunk: str, sentence: str) -> dict:
        """Ask the model whether a sentence belongs in the current chunk."""
        prompt = f"""
You are an agent that creates semantically coherent text chunks.

Current chunk:
{current_chunk or '[empty]'}

Next sentence:
{sentence}

Choose one action:
- APPEND: the sentence continues the current topic.
- NEW_CHUNK: the sentence starts a substantially different topic.

Return valid JSON only, with this exact format:
{{"action":"APPEND","reason":"short reason"}}
or
{{"action":"NEW_CHUNK","reason":"short reason"}}
"""

        if not self.api_key:
            raise RuntimeError(
                "Set OPENAI_API_KEY, or use an OpenAI-compatible local server "
                "and set OPENAI_API_KEY to any value."
            )

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        request = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                result = json.loads(response.read().decode("utf-8"))
            answer = result["choices"][0]["message"]["content"]
            decision = json.loads(answer)
        except urllib.error.URLError as error:
            raise RuntimeError(f"Could not contact the LLM API: {error}") from error

        if decision.get("action") not in {"APPEND", "NEW_CHUNK"}:
            raise ValueError(f"Invalid agent action: {decision}")
        return decision

    def chunk(self, text: str) -> list[dict]:
        """Return chunks plus the agent's decisions."""
        chunks: list[list[str]] = []
        decisions: list[dict] = []

        for sentence in split_into_sentences(text):
            current = " ".join(chunks[-1]) if chunks else ""
            decision = self.ask_llm(current, sentence)

            if not chunks or decision["action"] == "NEW_CHUNK":
                chunks.append([sentence])
            else:
                chunks[-1].append(sentence)

            decisions.append({"sentence": sentence, **decision})

        return [
            {
                "chunk_id": index + 1,
                "text": " ".join(sentences),
                "decisions": [
                    decision
                    for decision in decisions
                    if decision["sentence"] in sentences
                ],
            }
            for index, sentences in enumerate(chunks)
        ]


def main() -> None:
    text = """
RAG retrieves relevant documents before generating an answer.
Retrieval improves the model with external information.
Agents can use tools to perform multiple reasoning steps.
They may search a database or call an application.
Text chunking controls how documents are split for retrieval.
Good chunks balance detail with useful context.
"""

    agent = AgenticChunker()
    chunks = agent.chunk(text)

    for chunk in chunks:
        print(f"\nCHUNK {chunk['chunk_id']}")
        print(chunk["text"])
        for decision in chunk["decisions"]:
            print(f"  - {decision['action']}: {decision['reason']}")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1)
