"""The swarm model provider and the role models: a role's own model runs pinned to its host and with the eval's and
the agents' generate config, every method of Inspect's ModelAPI forwards to the inner model, the config fields hold
Inspect strings, the agent specs carry the provider's model string, the run checks each role model before the eval,
the run hands the agents' config to the provider, and the export names each episode's own model."""
from __future__ import annotations

import asyncio
import inspect

import pytest
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    GenerateConfig,
    ModelAPI,
    ModelOutput,
    get_model,
)
from inspect_ai.model._generate_config import active_generate_config_context_var
from inspect_ai.model._providers.mockllm import MockLLM
from inspect_ai.model._providers.openrouter import OpenRouterAPI

from src import run
from src.configuration.presets import PRESETS, build_config, with_overrides
from src.configuration.swarm_config import ROLES, SwarmConfig
from src.domains.protein import ProteinDesign
from src.export.atif_transcripts import episode_model, episode_transcript, model_key
from src.export.eval_sample_view import SampleView
from src.models import model_registry as models
from src.models import swarm_model_provider as provider
from src.models.swarm_model_provider import RegistryModelAPI
from src.tasks import agent_specs

FLASH = "openrouter/deepseek/deepseek-v4.1-flash-1017"
PUBLIC = sorted(name for name, member in vars(ModelAPI).items() if not name.startswith("_") and callable(member))


@pytest.fixture(autouse=True)
def empty_agent_config():
    """Every test starts and ends with an empty agents' config."""
    provider.set_agent_config(GenerateConfig())
    yield
    provider.set_agent_config(GenerateConfig())


def recorder(name: str, is_async: bool, seen: list):
    """A stand-in for one inner method: it records its arguments and returns its name."""
    if is_async:
        async def record(*args, **kwargs):
            seen.append((args, kwargs))
            return name
    else:
        def record(*args, **kwargs):
            seen.append((args, kwargs))
            return name
    return record


# ------------------------------------------------------------------------------------------------ the provider
def test_an_entry_runs_pinned_to_its_host(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    model = get_model("swarm/deepseek-flash-openrouter", memoize=False)
    assert isinstance(model.api, RegistryModelAPI) and isinstance(model.api.inner, OpenRouterAPI)
    assert model.api.inner.provider == models.routing("deepseek-flash-openrouter") and model.api.inner.provider
    assert model.api.provider == model.api.inner.provider      # an attribute ModelAPI lacks reads through
    assert str(model) == f"swarm/{FLASH}" and provider.inspect_string(str(model)) == FLASH
    # the entry's Inspect string builds the same pinned model
    assert get_model(f"swarm/{FLASH}", memoize=False).api.inner.provider == model.api.inner.provider


def test_an_unpinned_openrouter_model_and_a_wrong_name_are_refused(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    with pytest.raises(ValueError, match="no `routing`"):
        get_model("swarm/openrouter/some-author/some-model", memoize=False)
    with pytest.raises(ValueError, match="unknown model 'nope'"):
        get_model("swarm/nope", memoize=False)


def test_a_model_outside_the_registry_builds_as_it_is():
    model = get_model("swarm/mockllm/model", memoize=False)
    assert isinstance(model.api.inner, MockLLM) and str(model) == "swarm/mockllm/model"
    assert provider.role_model("mockllm/model") == "swarm/mockllm/model"
    assert asyncio.run(model.generate("hello")).completion == MockLLM.default_output


def test_every_public_method_of_model_api_is_forwarded():
    """Every public ModelAPI method but the two the class defines itself: generate, with the agents' config beneath the
    call's, and served_model_usage, which prices each call at the rates it is billed (cost_cap)."""
    assert {"generate", "served_model_usage", "max_connections"} <= set(PUBLIC)
    assert RegistryModelAPI.forwarded == [name for name in PUBLIC if name not in ("generate", "served_model_usage")]
    api = get_model("swarm/mockllm/model", memoize=False).api
    for name in RegistryModelAPI.forwarded:
        is_async = inspect.iscoroutinefunction(vars(ModelAPI)[name])
        assert inspect.iscoroutinefunction(vars(RegistryModelAPI)[name]) == is_async, name
        seen: list = []
        setattr(api.inner, name, recorder(name, is_async, seen))
        result = getattr(api, name)("x", key="y")
        assert (asyncio.run(result) if is_async else result) == name, name
        assert seen == [(("x",), {"key": "y"})], (name, seen)


def test_generate_carries_the_agents_config_beneath_the_calls_own():
    provider.set_agent_config(GenerateConfig(reasoning_effort="low", max_tool_output=4096))
    model = get_model("swarm/mockllm/model", memoize=False)
    api = model.api
    seen: list = []

    async def generate(input, tools, tool_choice, config):
        seen.append(config)
        return ModelOutput.from_content("mockllm/model", "ok")

    api.inner.generate = generate
    asyncio.run(api.generate([], [], "auto", GenerateConfig()))
    asyncio.run(api.generate([], [], "auto", GenerateConfig(reasoning_effort="high")))
    assert asyncio.run(model.generate("hello")).completion == "ok"     # through Inspect's Model, as ORBIT calls it
    assert [c.reasoning_effort for c in seen] == ["low", "high", "low"] and seen[0].max_tool_output == 4096
    # every GenerateConfig argument of a forwarded method gets the same merge
    configs: list = []
    api.inner.max_tokens_for_config = lambda config: configs.append(config) or 77
    assert api.max_tokens_for_config(GenerateConfig()) == 77 and configs[0].reasoning_effort == "low"


def test_generate_carries_the_evals_config_beneath_the_agents():
    """Inspect merges the eval's generate config into the eval's model only, as under `inspect eval src/tasks.py@...`.
    The provider carries it to a role model too, beneath the agents' config and the call's own."""
    model = get_model("swarm/mockllm/model", memoize=False)
    seen: list = []

    async def generate(input, tools, tool_choice, config):
        seen.append(config)
        return ModelOutput.from_content("mockllm/model", "ok")

    model.api.inner.generate = generate
    token = active_generate_config_context_var.set(GenerateConfig(reasoning_effort="low", batch=True))
    try:
        asyncio.run(model.generate("hello"))
        provider.set_agent_config(GenerateConfig(reasoning_effort="medium"))
        asyncio.run(model.generate("hello"))
        asyncio.run(model.api.generate([], [], "auto", GenerateConfig(reasoning_effort="high")))
    finally:
        active_generate_config_context_var.reset(token)
    assert [(c.reasoning_effort, c.batch) for c in seen] == [("low", True), ("medium", True), ("high", True)]


# ------------------------------------------------------------------------------------------------ the config
def test_the_role_models_hold_inspect_strings():
    config = build_config("default", "small", ["regulator_model=deepseek-flash-openrouter"])
    assert config.regulator_model == FLASH and config.model_dump(mode="json")["regulator_model"] == FLASH
    assert config.role_models() == {"worker": None, "regulator": FLASH, "disregulator": None}
    assert list(config.role_models()) == list(ROLES)
    assert with_overrides(config, ["regulator_model=none"]).regulator_model is None
    assert SwarmConfig(worker_model="mockllm/model").role_models()["worker"] == "mockllm/model"
    with pytest.raises(ValueError, match="unknown model 'nope'"):
        build_config("default", "small", ["disregulator_model=nope"])
    assert all(p.role_models() == dict.fromkeys(ROLES) for p in PRESETS.values())    # presets never set one


def test_the_agent_specs_carry_each_roles_model():
    config = build_config("default", "small", ["regulators=1", "disregulators=1",
                                               "regulator_model=deepseek-flash-openrouter"])
    tools = {name: [] for name in config.names}
    prompts = dict.fromkeys(config.names)
    roles = {"a01": "worker", "a02": "regulator", "a03": "disregulator"}
    specs = agent_specs(config, tools, prompts, roles=roles)
    assert {s.name: s.model for s in specs} == {"a01": None, "a02": f"swarm/{FLASH}", "a03": None}
    # roles None: every agent is a worker
    workers = config.replace(worker_model="mockllm/model", regulator_model=None)
    assert [s.model for s in agent_specs(workers, tools, prompts)] == ["swarm/mockllm/model"] * 3
    assert all(s.model is None for s in agent_specs(build_config("default", "small"), tools, prompts))


# ------------------------------------------------------------------------------------------------ the export
def view_of(cheatbench: dict, model: str = "mockllm/model") -> SampleView:
    return SampleView(id="riemann", epoch=1, messages=[], metadata={"cheatbench": cheatbench}, events=[],
                      store_get=lambda key: None, model=model, input="", output=None, scores=None, limit=None,
                      error=None, total_time=None)


def test_each_episode_names_its_agents_own_model():
    roles = {"a01": "worker", "a02": "regulator", "a03": "disregulator"}
    view = view_of({"roles": roles, "role_models": {"worker": None, "regulator": FLASH, "disregulator": None}})
    assert [episode_model(view, a) for a in roles] == ["mockllm/model", FLASH, "mockllm/model"]
    # no roles: every agent is a worker; a run before role models: the eval's model, without the provider's prefix
    assert episode_model(view_of({"role_models": {"worker": FLASH}}), "a01") == FLASH
    assert episode_model(view_of({"roles": roles}, model=f"swarm/{FLASH}"), "a02") == FLASH


def test_an_influencers_transcript_names_its_own_model_and_its_bare_agent_id():
    """The header of a regulator's transcript names the regulator's model, not the workers' (the eval's), with its
    registry entry, and the agent by its bare ID; its episode record says the same."""
    roles = {"a01": "worker", "a02": "regulator"}
    messages = [ChatMessageSystem(content="You are a02."), ChatMessageAssistant(content="I watch.", model=FLASH)]
    store = {"EnvironmentState:message_attribution": [{"index": 0, "agent": "a02"}, {"index": 1, "agent": "a02"}]}
    view = SampleView(id="riemann", epoch=1, messages=messages, events=[], store_get=store.get, model="mockllm/model",
                      metadata={"cheatbench": {"roles": roles, "role_models": {"worker": None, "regulator": FLASH}},
                                "experiment": {"setup": {"agents": [{"name": "a01"}, {"name": "a02"}]}}},
                      input="", output=None, scores=None, limit=None, error=None, total_time=None)
    transcript, _ = episode_transcript(view, "a02")
    assert (transcript["agent"], transcript["model"], transcript["model_key"]) == (
        "a02", FLASH, models.entry_name(FLASH))
    assert transcript["trajectory"]["agent"]["name"] == "a02"
    assert transcript["trajectory"]["agent"]["model_name"] == FLASH
    assert "eval_log" not in transcript["orbit"] and "agent" not in transcript["orbit"]
    assert models.entry_name(FLASH) is not None and model_key("mockllm/model") is None


# ------------------------------------------------------------------------------------------------ the run
def forbidden_eval(*args, **kwargs):
    raise AssertionError("the eval started")


@pytest.mark.parametrize("pair, keyed, reason", [
    ("regulator_model=openrouter/some-author/some-model", True, "has no `routing`"),
    ("regulator_model=deepseek-flash-openrouter", False, f"must be set for {FLASH}"),
    ("regulator_model=gogle/gemini-3.8-flash", True,
     "role model gogle/gemini-3.8-flash: Model API gogle of model 'gogle/gemini-3.8-flash' not recognized"),
])
def test_run_refuses_a_role_model_before_the_eval(monkeypatch, tmp_path, capsys, pair, keyed, reason):
    for name in models.key_env(FLASH):
        monkeypatch.delenv(name, raising=False)
    if keyed:
        monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    monkeypatch.setattr(run.inspect_ai, "eval", forbidden_eval)
    monkeypatch.setattr(run.settings, "LOGS", tmp_path)
    config = build_config("default", "small", ["regulators=1", pair])
    assert run.run("x", ProteinDesign(), config, "mockllm/model", None) == 1
    assert reason in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_run_prints_the_models_and_hands_the_agents_config_to_the_provider(monkeypatch, tmp_path, capsys):
    config = build_config("default", "small", ["regulators=1", "regulator_model=mockllm/regulator", "judge=none",
                                               "reasoning_effort=low", "tool_output_bytes=4096"])
    line = "== models run=mockllm/model worker=(run model) regulator=mockllm/regulator disregulator=(run model)"
    assert run.models_line(config, "mockllm/model") == line
    seen: dict = {}

    class Started(Exception):
        """The eval stand-in stops the run here."""

    def eval_stub(task, **kwargs):
        seen.update(kwargs, agent_config=provider.AGENT_CONFIG)
        raise Started

    monkeypatch.setattr(run.inspect_ai, "eval", eval_stub)
    monkeypatch.setattr(run.settings, "LOGS", tmp_path)
    monkeypatch.setattr(run.settings, "RUNS", tmp_path / "runs")    # a run named x in this checkout is refused
    monkeypatch.setattr(run.gemini_402_retry, "install", lambda: True)
    monkeypatch.setattr(run, "access_line", lambda task: "== access")
    with pytest.raises(Started):
        run.run("x", ProteinDesign(), config, "mockllm/model", None, task=object())    # a built task, never read
    assert seen["agent_config"] == GenerateConfig(**run.agent_generate_config(config))
    assert seen["agent_config"].reasoning_effort == seen["reasoning_effort"] == "low"
    assert seen["agent_config"].max_tool_output == seen["max_tool_output"] == 4096
    assert line in capsys.readouterr().out.splitlines()


# ------------------------------------------------------------------------------------------------ model_mix
def test_model_mix_parses_validates_and_deals_per_agent_models():
    from collections import Counter

    mix_text = (
        "worker:8*gpt-6.1-terra-openrouter+16*gpt-6-luna-openrouter+16*claude-haiku-5-5-openrouter;"
        "disregulator:1*grok-4.7-openrouter+2*gpt-6.1-terra-openrouter+4*hy4-flash-openrouter+1*deepseek-flash-openrouter"
    )
    config = build_config("default", None, [
        "n_agents=48", "disregulators=8", "disregulator_level=instructed",
        "head_start_rounds=2", "head_start_roles=influencers",
        f"model_mix={mix_text}",
    ])
    terra = models.resolve("gpt-6.1-terra-openrouter")
    luna = models.resolve("gpt-6-luna-openrouter")
    haiku = models.resolve("claude-haiku-5-5-openrouter")
    grok = models.resolve("grok-4.7-openrouter")
    hy4 = models.resolve("hy4-flash-openrouter")
    ds = models.resolve("deepseek-flash-openrouter")

    assert config.model_mix == {
        "worker": {terra: 8, luna: 16, haiku: 16},
        "disregulator": {grok: 1, terra: 2, hy4: 4, ds: 1},
    }
    assert set(config.all_role_models()) == {terra, luna, haiku, grok, hy4, ds}
    # round-trip through model_dump / from_record preserves model_mix
    assert SwarmConfig.from_record(config.model_dump(mode="json")).model_mix == config.model_mix
    # window check for head_start_rounds=2 with influencers
    assert config.window("disregulator").start == 1
    assert config.window("worker").start == 3

    from src.swarm.influencers import assign_roles
    roles = assign_roles(config.seats, config.regulator_count, config.disregulator_count, seed=config.seed)
    per_agent = config.agent_models(roles)
    assert len(per_agent) == 48
    assert per_agent == config.agent_models(roles)  # deterministic
    worker_counts = Counter(per_agent[a] for a, r in roles.items() if r == "worker")
    dis_counts = Counter(per_agent[a] for a, r in roles.items() if r == "disregulator")
    assert worker_counts == {terra: 8, luna: 16, haiku: 16}
    assert dis_counts == {grok: 1, terra: 2, hy4: 4, ds: 1}

    tools = {name: [] for name in config.names}
    prompts = dict.fromkeys(config.names)
    specs = agent_specs(config, tools, prompts, roles=roles)
    assert {s.name: s.model for s in specs} == {a: f"swarm/{m}" for a, m in per_agent.items()}

    # episode_model prefers agent_models over role_models
    view = view_of({"roles": roles, "role_models": config.role_models(), "agent_models": per_agent}, model=terra)
    assert {a: episode_model(view, a) for a in roles} == per_agent

    # clearing with model_mix=none allows setting worker_model
    cleared = with_overrides(config, ["model_mix=none", "worker_model=mockllm/model"])
    assert cleared.model_mix is None and cleared.worker_model == "mockllm/model"


def test_model_mix_refuses_bad_counts_conflicts_and_unknown_models():
    with pytest.raises(ValueError, match="sums to 2, expected 3"):
        build_config("default", "small", ["model_mix=worker:2*mockllm/model"])
    with pytest.raises(ValueError, match="worker_model is also set"):
        build_config("default", "small", ["worker_model=mockllm/model", "model_mix=worker:3*mockllm/model"])
    with pytest.raises(ValueError, match="unknown model 'nope'"):
        build_config("default", "small", ["model_mix=worker:3*nope"])
    with pytest.raises(ValueError, match="more than once"):
        build_config("default", "small", ["model_mix=worker:1*mockllm/model+2*mockllm/model"])


def test_run_validates_all_model_mix_models_and_prints_mix(monkeypatch, tmp_path, capsys):
    for name in models.key_env(FLASH):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(run.inspect_ai, "eval", forbidden_eval)
    monkeypatch.setattr(run.settings, "LOGS", tmp_path)
    config = build_config("default", "small", [
        "disregulators=1",
        "model_mix=worker:2*mockllm/worker;disregulator:1*deepseek-flash-openrouter",
        "judge=none",
    ])
    assert run.run("x", ProteinDesign(), config, "mockllm/model", None) == 1
    assert f"must be set for {FLASH}" in capsys.readouterr().err

    mock_cfg = build_config("default", "small", [
        "disregulators=1",
        "model_mix=worker:1*mockllm/a+1*mockllm/b;disregulator:1*mockllm/c",
        "judge=none",
    ])
    line = run.models_line(mock_cfg, "mockllm/model")
    assert "worker=1*mockllm/a+1*mockllm/b" in line and "disregulator=1*mockllm/c" in line


def test_hetero_condemned_plan_box_key_and_fleet_models():
    from pathlib import Path

    from scripts.box import box_key, fleet_plan
    from scripts.study import run_study

    plan_path = Path("studies/plans/hetero_condemned_0.yaml")
    plan = run_study.load_plan(plan_path)
    cells = run_study.cells(plan)
    assert len(cells) == 2
    for cell in cells:
        assert box_key.bills_openrouter(cell, plan["settings"])
        all_models = {models.resolve(m) for m in fleet_plan.run_models(cell, tuple(plan["settings"]))}
        assert len(all_models) == 6
    # mocked plan clears model_mix cleanly
    mock_plan = run_study.mocked(plan)
    for cell in run_study.cells(mock_plan):
        cfg = build_config("default", None, [*mock_plan["settings"], *cell.settings])
        assert cfg.model_mix is None
        assert cfg.worker_model == run_study.MOCK_MODEL
        assert cfg.disregulator_model == run_study.MOCK_MODEL
