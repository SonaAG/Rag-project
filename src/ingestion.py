import json
import hashlib
from typing import List, Dict
from config.settings import settings


class Document:
    def __init__(self, id: str, text: str, metadata: Dict):
        self.id = id
        self.text = text
        self.metadata = metadata

    def to_dict(self) -> Dict:
        return {"id": self.id, "text": self.text, "metadata": self.metadata}


def load_and_chunk() -> List[Document]:
    with open(settings.data_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    docs = []
    for item in records:
        text = _item_to_text(item)
        chunks = _chunk_text(text, settings.chunk_size, settings.chunk_overlap)
        for i, chunk in enumerate(chunks):
            doc_id = hashlib.md5(f"{item.get('Rank', '')}-{i}".encode()).hexdigest()[:12]
            meta = {
                "rank": item.get("Rank"),
                "tool_name": item.get("Tool_Name"),
                "category": item.get("Primary_Category"),
                "sub_category": item.get("Sub_Category"),
                "pricing": item.get("Pricing_Model"),
                "rating": item.get("User_Rating"),
                "agentic_score": item.get("Agentic_Capability_Score"),
                "chunk_index": i,
            }
            docs.append(Document(id=doc_id, text=chunk, metadata=meta))
    return docs


def _item_to_text(item: Dict) -> str:
    name = item.get("Tool_Name", "")
    pricing = item.get("Pricing_Model", "")
    agentic = item.get("Agentic_Capability_Score", 0)
    category = item.get("Primary_Category", "")
    subcat = item.get("Sub_Category", "")
    rating = item.get("User_Rating", 0)
    desc = item.get("Description", "")
    api = item.get("API_Available", "")
    users = item.get("Active_Users_Est", 0)
    price = item.get("Starting_Price_USD", 0)
    traffic = item.get("Monthly_Traffic_Est", 0)

    keywords = f"{name} {category} {subcat} {pricing} {'API' if api == 'Yes' else 'No API'} {'Free' if pricing == 'Free' else pricing}"
    fields = [
        f"KEYWORDS: {keywords}",
        f"Tool: {name}",
        f"Pricing Model: {pricing} - ${price}/mo",
        f"Category: {category} / {subcat}",
        f"Agentic Capability Score: {agentic}/10",
        f"User Rating: {rating}/5",
        f"Description: {desc}",
        f"API Available: {api}",
        f"Active Users: {users:,}",
        f"Monthly Traffic: {traffic:,}",
    ]
    return "\n".join(fields)


def _chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
    return chunks or [text]
