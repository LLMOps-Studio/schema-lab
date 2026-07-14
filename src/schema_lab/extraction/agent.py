from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import ValidationError

from schema_lab.schemas.cv_schema import CVSchema
from llmops_common.config.settings import settings

class CVExtractionAgent:
    """
    Agent responsible for converting unstructured CV text into validated JSON data.
    Uses LangChain's structured output capabilities.
    """
    def __init__(self):
        # Initializing the LangChain ChatOllama client using global LLMOps settings
        self.llm = ChatOllama(
            base_url=settings.OLLAMA_HOST,
            model=settings.OLLAMA_DEFAULT_MODEL,
            temperature=0.0,  
        )
        
        # Enforcing the JSON schema
        self.structured_llm = self.llm.with_structured_output(CVSchema)
        
        # Defining the extraction prompt
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an expert HR data extraction algorithm. Extract the exact required information from the given CV text. "
                       "You must adhere strictly to the provided JSON schema. If a field is ambiguous, make a logical inference based on the text."),
            ("human", "Extract data from the following CV:\n\n{text}")
        ])
        
        # Assembling the LangChain pipeline
        self.chain = self.prompt | self.structured_llm

    def extract(self, text: str) -> CVSchema:
        """
        Executes the extraction chain on the provided text.
        Raises ValidationError if the LLM output drifts from the schema.
        """
        try:
            # The chain automatically parses the LLM output into the Pydantic model
            result = self.chain.invoke({"text": text})
            return result
        except Exception as e:
            # We catch and re-raise here to allow downstream batch processors to log the exact failure
            raise RuntimeError(f"Extraction failed or schema drift detected: {e}")