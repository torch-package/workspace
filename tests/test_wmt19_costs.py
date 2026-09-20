"""Independent cost publication and read-only planner contracts."""

from __future__ import annotations

import json
import pickle

import pytest
from anydataset.store import ViewMaterializationOptions

from scripts.wmt19.costs import publish_costs, read_costs


def test_published_plan_is_read_only_picklable_and_branch_bound(tmp_path):
    output = tmp_path / "costs.json"
    calls = []

    def estimate(row):
        calls.append(row)
        return row + 1

    publish_costs([1, 4, 7], estimate, input_id="branch-a", estimator_id="model-v1", output=output)
    plan = pickle.loads(
        pickle.dumps(read_costs(output, input_id="branch-a", estimator_id="model-v1"))
    )
    options = ViewMaterializationOptions(costs=plan)
    assert options.costs is plan
    assert [plan.get(i) for i in (2, 0, 1)] == [8, 2, 5]
    assert calls == [1, 4, 7]
    with pytest.raises(ValueError, match="input identity"):
        read_costs(output, input_id="branch-b", estimator_id="model-v1")
    with pytest.raises(ValueError, match="estimator identity"):
        read_costs(output, input_id="branch-a", estimator_id="model-v2")
    for index in (-1, 3, True):
        with pytest.raises(IndexError):
            plan.get(index, timeout=0)


def test_failed_cost_generation_keeps_previous_publication(tmp_path):
    output = tmp_path / "costs.json"
    publish_costs([1], lambda row: row, input_id="input", estimator_id="v1", output=output)
    before = output.read_bytes()
    with pytest.raises(ValueError, match="invalid WMT19 prompt cost"):
        publish_costs([1, 0], lambda row: row, input_id="input", estimator_id="v1", output=output)
    assert output.read_bytes() == before


@pytest.mark.parametrize("costs", [[True], [0], [-1], [1.5], "2"])
def test_invalid_published_costs_are_rejected(tmp_path, costs):
    output = tmp_path / "costs.json"
    output.write_text(
        json.dumps(
            {
                "schema": "workspace-wmt19-costs-v1",
                "input_id": "input",
                "estimator_id": "v1",
                "costs": costs,
            }
        )
    )
    with pytest.raises(ValueError, match="positive integer"):
        read_costs(output, input_id="input", estimator_id="v1")


def test_reader_observes_independently_extended_prefix(tmp_path):
    output = tmp_path / "costs.json"
    publish_costs([2], lambda row: row, input_id="input", estimator_id="v1", output=output)
    reader = read_costs(output, input_id="input", estimator_id="v1")
    calls = []

    def estimate(row):
        calls.append(row)
        return row

    publish_costs([2, 5], estimate, input_id="input", estimator_id="v1", output=output)
    assert calls == [5]
    assert reader.get(1, timeout=0) == 5
    assert reader.get(0) == 2
    with pytest.raises(ValueError, match="shrink"):
        publish_costs([2], estimate, input_id="input", estimator_id="v1", output=output)
