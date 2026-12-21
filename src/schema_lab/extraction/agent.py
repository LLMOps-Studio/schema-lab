from evenbeam_sdk.client.auth import GatewayAuth
from evenbeam_sdk.config.settings import settings
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel

from schema_lab.schemas.cv_schema import CVSchema


class CVExtractionAgent:
    """
    Agent responsible for converting unstructured text into validated JSON data.
    Uses LangChain's structured output capabilities.

    Defaults to the hardcoded CVSchema for backward compatibility, but accepts
    any Pydantic model -- e.g. one built at request time by
    schema_lab.schemas.dynamic_schema.build_dynamic_schema() from a
    user-supplied field list -- so this isn't locked to resumes.
    """

    def __init__(self, schema: type[BaseModel] | None = None, model: str | None = None):
        self.schema = schema or CVSchema
        self.model = model or settings.OLLAMA_DEFAULT_MODEL

        # Initializing the LangChain ChatOllama client using global Evenbeam settings
        self.llm = ChatOllama(
            base_url=settings.OLLAMA_HOST,
            model=self.model,
            temperature=0.0,
            # Sends LLM_API_KEY when the lab runs behind evenbeam-gateway.
            **GatewayAuth.langchain_ollama_kwargs(),
        )

        # Enforcing the JSON schema
        self.structured_llm = self.llm.with_structured_output(self.schema)

        # Defining the extraction prompt
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    (
                        "You are an expert data extraction algorithm. Extract the exact required information from the given text. "
                        "You must adhere strictly to the provided JSON schema. If a field is ambiguous, make a logical inference based on the text."
                    ),
                ),
                ("human", "Extract data from the following text:\n\n{text}"),
            ]
        )

        # Assembling the LangChain pipeline
        self.chain = self.prompt | self.structured_llm

    def extract(self, text: str) -> BaseModel:
        """
        Executes the extraction chain on the provided text.
        Raises ValidationError if the LLM output drifts from the schema.
        """
        try:
            # The chain automatically parses the LLM output into the Pydantic model
            result = self.chain.invoke({"text": text})
            return result
        # Any failure here (parsing, validation, LLM error) is schema drift from
        # the caller's perspective; re-raise as one type for batch processors to catch.
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"Extraction failed or schema drift detected: {e}")
