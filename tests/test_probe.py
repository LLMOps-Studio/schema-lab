from unittest.mock import MagicMock

from pydantic import BaseModel

from schema_lab.probe import EmptyInputProbe, ProbeOutcome, ProbeRequest


class Ticket(BaseModel):
    customer: str
    priority: str


class TestEmptyInputProbe:
    def make_agent(self, *results):
        agent = MagicMock()
        agent.model = "test-model"
        agent.extract.side_effect = list(results)
        return agent

    def test_counts_empty_values_and_errors_as_refusals(self):
        agent = self.make_agent(
            Ticket(customer="", priority=""),
            RuntimeError("no output"),
            Ticket(customer="John Doe", priority="high"),
        )
        report = EmptyInputProbe(agent).run(ProbeRequest(inputs=["", "N/A", "Hello."]))
        assert [s.outcome for s in report.samples] == [
            ProbeOutcome.REFUSED,
            ProbeOutcome.REFUSED,
            ProbeOutcome.INVENTED,
        ]
        assert (report.n, report.refused, report.model) == (3, 2, "test-model")
        assert report.ci_lower < report.refusal_rate < report.ci_upper

    def test_uses_the_default_inputs(self):
        agent = self.make_agent(*[Ticket(customer="", priority="")] * 8)
        report = EmptyInputProbe(agent).run(ProbeRequest())
        assert report.n == len(EmptyInputProbe.DEFAULT_INPUTS)
        assert report.refusal_rate == 1.0

    def test_placeholder_strings_are_not_values(self):
        assert not EmptyInputProbe.has_value({"a": "N/A", "b": [None, " "]})
        assert EmptyInputProbe.has_value({"a": 0})
