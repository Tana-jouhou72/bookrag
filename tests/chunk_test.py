import json

with open("/Users/tana/Desktop/study/projects/bookrag/data/processed/chunks.json", "r", encoding="utf-8") as file:
    loaded_chunks = json.load(file)

print("Total chunks:", len(loaded_chunks))
print("First chunk:", loaded_chunks[0])
print("Page:", loaded_chunks[0]["page"])