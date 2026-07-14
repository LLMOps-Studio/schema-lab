from pydantic import BaseModel, Field
from typing import List

class CVSchema(BaseModel):
    """
    Pydantic schema representing the structured output expected from a CV or Resume.
    Enforces strict typing to detect structural drift from the LLM.
    """
    full_name: str = Field(
        description="The full name of the candidate. Use 'Unknown' if not clearly stated."
    )
    years_of_experience: int = Field(
        description="Total years of professional experience. Default to 0 if none is stated or if it's an entry-level position."
    )
    skills: List[str] = Field(
        description="A comprehensive list of technical and professional skills mentioned in the text."
    )
    education: str = Field(
        description="The highest level of education or primary degree mentioned (e.g., 'BSc Computer Science')."
    )