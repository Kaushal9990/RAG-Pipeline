"""A minimal RAG answer-generation example.

Install the OpenAI package and set OPENAI_API_KEY before running:
	pip install openai
	# PowerShell: $env:OPENAI_API_KEY = "your-api-key"
"""

from openai import OpenAI


def generate_answer(question: str, retrieved_chunks: list[dict]) -> str:
	"""Generate an answer grounded in retrieved passages."""
	if not retrieved_chunks:
		return "I don't have enough information in the provided sources to answer."

	context = "\n\n".join(
		f"[Source {index}] {chunk['text']}"
		for index, chunk in enumerate(retrieved_chunks, start=1)
	)
	prompt = f"""Answer the question using only the source material below.
If the answer is not present, say you don't know. Cite supporting sources with
their labels, such as [Source 1].

Source material:
{context}

Question: {question}
Answer:"""

	response = OpenAI().chat.completions.create(
		model="gpt-4o-mini",
		messages=[{"role": "user", "content": prompt}],
		temperature=0,
	)
	return response.choices[0].message.content or "No answer was generated."


if __name__ == "__main__":
	# Normally supplied by a retriever; these passages are the retrieved context.
	chunks = [
		{"text": "The library is open from 8 a.m. to 10 p.m. Monday through Friday."},
		{"text": "On weekends, the library is open from 10 a.m. to 6 p.m."},
	]
	question = "What time does the library close on Saturday?"
	print(f"Question: {question}")
	print(f"Answer: {generate_answer(question, chunks)}")
