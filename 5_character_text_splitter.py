from langchain_text_splitters import CharacterTextSplitter


text = (
	"Retrieval-Augmented Generation combines document retrieval with language "
	"generation. Documents are split into smaller chunks so relevant passages "
	"can be retrieved and supplied as context to a language model."
)

splitter = CharacterTextSplitter(
	separator=" ",
	chunk_size=80,
	chunk_overlap=10,
	length_function=len,
)

chunks = splitter.split_text(text)

for number, chunk in enumerate(chunks, start=1):
	print(f"Chunk {number}: {chunk}")
