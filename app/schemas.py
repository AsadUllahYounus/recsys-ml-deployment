from pydantic import BaseModel, Field
from typing import List, Optional

class RecommendationItem(BaseModel):
    item_id: int
    title: str

class RecommendResponse(BaseModel):
    user_id: int
    model: str
    k: int
    recommendations: List[RecommendationItem]

class SimilarItemsResponse(BaseModel):
    item_id: int
    k: int
    similar_items: List[RecommendationItem]
