"""
Edge-case behavior for CVExtractionAgent's LLM extraction path.

These lock in real, reproducible findings from live experiments against a
real Ollama server (llama3.2:latest) -- see the "Edge-case & context-limit
findings" section of PROJECT-FIX-PLAN.md for the full writeup with exact
prompts/responses. Summary of what was actually observed (not assumed):

- Empty input: CVExtractionAgent applies no validation before calling the
  LLM. The judge/model doesn't error or return empty fields -- it
  hallucinates a fully-formed, schema-valid CV (e.g. full_name="John Doe")
  out of nothing. Schema conformance alone cannot detect this.
- Oversized input (exceeding num_ctx): CVExtractionAgent applies no
  client-side length check or truncation of its own. Ollama silently
  truncates the prompt from the *front* when it exceeds num_ctx, with no
  error or warning. A real name placed at the start of a long CV was lost
  and replaced with the same hallucinated "John Doe" placeholder, while a
  number near the end of the same oversized input was extracted correctly.
- Malformed/garbage input: also reaches the LLM unmodified and produces a
  schema-valid (but semantically nonsensical) result rather than raising.

These tests assert the *plumbing* behavior (no guard exists, whatever the
LLM returns is passed straight through) using the real recorded outputs as
mock return values, so a future accidental input-guard or truncation
change would be caught as an intentional behavior change, not silently.
"""

from unittest.mock import MagicMock

from schema_lab.extraction.agent import CVExtractionAgent
from schema_lab.schemas.cv_schema import CVSchema


def _agent_with_mocked_chain() -> CVExtractionAgent:
    agent = CVExtractionAgent()
    agent.chain = MagicMock()
    return agent


def test_empty_input_reaches_the_chain_unmodified_and_returns_whatever_it_gives_back():
    agent = _agent_with_mocked_chain()
    # Real observed behavior: the LLM hallucinates a complete, schema-valid
    # CV from empty input rather than erroring or returning empty fields.
    agent.chain.invoke.return_value = CVSchema(
        full_name="John Doe",
        years_of_experience=10,
        skills=["Python", "JavaScript", "HTML/CSS"],
        education="Bachelor of Science in Computer Science",
    )

    result = agent.extract("")

    agent.chain.invoke.assert_called_once_with({"text": ""})
    assert result.full_name == "John Doe"


def test_malformed_input_reaches_the_chain_unmodified():
    agent = _agent_with_mocked_chain()
    garbage = "\x00\x01 asdkjh3!@#$%^&*() 骨董品 garbage_garbage_garbage"
    # Real observed behavior: garbage input still produces schema-valid
    # output -- format conformance alone can't detect nonsense content.
    agent.chain.invoke.return_value = CVSchema(
        full_name="骨董品",
        years_of_experience=0,
        skills=["garbage"],
        education="none specified",
    )

    result = agent.extract(garbage)

    agent.chain.invoke.assert_called_once_with({"text": garbage})
    assert result.full_name == "骨董品"


def test_oversized_input_is_not_truncated_or_validated_client_side():
    agent = _agent_with_mocked_chain()
    huge_text = "Candidate full name is Zorblatt Fennimore. " + ("filler text. " * 8000)
    # Real observed behavior: Ollama silently truncates from the front once
    # the prompt exceeds num_ctx. The real name (placed at the very start)
    # was lost; the model hallucinated the same "John Doe" placeholder seen
    # in the empty-input case, while a fact near the end (27 years) survived.
    agent.chain.invoke.return_value = CVSchema(
        full_name="John Doe",
        years_of_experience=27,
        skills=["Astronaut Engineering", "Space Exploration", "Leadership"],
        education="Bachelor's degree in Aerospace Engineering from MIT",
    )

    result = agent.extract(huge_text)

    # No client-side truncation happens in this lab's own code -- the full,
    # un-truncated text is what gets sent onward to the LLM chain.
    invoked_text = agent.chain.invoke.call_args[0][0]["text"]
    assert invoked_text == huge_text

    # The name from the start of the oversized input did not survive
    # whatever happened downstream (Ollama's own silent truncation).
    assert result.full_name != "Zorblatt Fennimore"
