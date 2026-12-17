"""Runtime configuration: parsing, backend construction, and credential handling."""

import json

import pytest

from llqm.config import BackendKind, BackendSpec, RuntimeConfig, build_backends, load_config, read_token


def test_json_and_toml_configurations_build_backends(tmp_path):
    data = {"backends": [{"id": "cpu", "kind": "local", "max_concurrency": 2},
                         {"id": "sim", "kind": "aer"}], "poll_interval_s": 0.01}
    (tmp_path / "c.json").write_text(json.dumps(data))
    (tmp_path / "c.toml").write_text('poll_interval_s = 0.01\n[[backends]]\nid = "cpu"\nkind = "local"\n'
                                     'max_concurrency = 2\n[[backends]]\nid = "sim"\nkind = "aer"\n')
    for name in ("c.json", "c.toml"):
        config = load_config(tmp_path / name)
        adapters = build_backends(config)
        assert [a.backend_id for a in adapters] == ["cpu", "sim"]
        assert adapters[0].max_concurrency == 2
        assert config.to_dict()["backends"][0] == {"id": "cpu", "kind": "local", "max_concurrency": 2}


def test_invalid_configurations_are_rejected():
    with pytest.raises(ValueError, match="unknown backend kind"):
        BackendSpec(backend_id="x", kind="cirq")  # pyright: ignore[reportArgumentType]  (deliberately invalid)
    with pytest.raises(ValueError, match="credentials must not appear"):
        BackendSpec(backend_id="x", kind=BackendKind.IBM, options={"token": "secret"})
    with pytest.raises(ValueError, match="unknown configuration keys"):
        RuntimeConfig.from_dict({"workers": 3})
    with pytest.raises(ValueError, match="classification is not implemented"):
        RuntimeConfig(classification=True)
    with pytest.raises(ValueError, match="unique"):
        RuntimeConfig(backends=(BackendSpec(backend_id="a", kind=BackendKind.AER), BackendSpec(backend_id="a", kind=BackendKind.LOCAL)))


def test_tokens_come_from_the_environment_or_a_key_file(tmp_path, monkeypatch):
    monkeypatch.setenv("LLQM_TEST_TOKEN", "abc")
    assert read_token({"token_env": "LLQM_TEST_TOKEN"}) == "abc"
    keys = tmp_path / "keys.json"
    keys.write_text(json.dumps({"apikey": "top", "_all_keys": [{"name": "alt", "apikey": "other"}]}))
    assert read_token({"token_file": str(keys)}) == "top"
    assert read_token({"token_file": str(keys), "token_name": "alt"}) == "other"
    with pytest.raises(ValueError, match="no key named"):
        read_token({"token_file": str(keys), "token_name": "missing"})
    with pytest.raises(ValueError, match="needs token_env or token_file"):
        read_token({})
    spec = BackendSpec(backend_id="hw", kind=BackendKind.IBM, options={"token_env": "LLQM_TEST_TOKEN"})
    assert "abc" not in json.dumps(RuntimeConfig(backends=(spec,)).to_dict())
