"""Tests for the peer-context retrieval knobs (searchTopK, maxConclusions, includeMostFrequent, searchMaxDistance)."""

import json
from types import SimpleNamespace

import pytest

from hermes_plugin_honcho.client import HonchoClientConfig
from hermes_plugin_honcho.session import HonchoSession, HonchoSessionManager


def _config(tmp_path, host_block=None, root=None):
    path = tmp_path / "config.json"
    payload = {"apiKey": "test-api-key-12345",
               "hosts": {"hermes": {"workspace": "w", "aiPeer": "a", "peerName": "p", **(host_block or {})}}}
    payload.update(root or {})
    path.write_text(json.dumps(payload))
    return HonchoClientConfig.from_global_config(host="hermes", config_path=path)


class TestParsing:
    def test_unset_keys_stay_none(self, tmp_path):
        cfg = _config(tmp_path)
        assert (cfg.search_top_k, cfg.max_conclusions, cfg.search_max_distance, cfg.include_most_frequent) == (
            None, None, None, None)

    def test_host_values_parse(self, tmp_path):
        cfg = _config(tmp_path, {"searchTopK": 40, "maxConclusions": "40",
                                 "includeMostFrequent": False, "searchMaxDistance": 0.4})
        assert cfg.search_top_k == 40
        assert cfg.max_conclusions == 40
        assert cfg.include_most_frequent is False
        assert cfg.search_max_distance == pytest.approx(0.4)

    def test_host_overrides_root(self, tmp_path):
        cfg = _config(tmp_path, {"searchTopK": 10}, root={"searchTopK": 30, "maxConclusions": 30})
        assert cfg.search_top_k == 10
        assert cfg.max_conclusions == 30

    def test_values_are_clamped_to_the_api_range(self, tmp_path):
        cfg = _config(tmp_path, {"searchTopK": 500, "maxConclusions": 0, "searchMaxDistance": 3})
        assert cfg.search_top_k == 100
        assert cfg.max_conclusions == 1
        assert cfg.search_max_distance == 1.0

    def test_string_flag(self, tmp_path):
        assert _config(tmp_path, {"includeMostFrequent": "false"}).include_most_frequent is False

    def test_invalid_number_is_ignored(self, tmp_path):
        assert _config(tmp_path, {"searchTopK": "many"}).search_top_k is None


class _RecordingPeer:
    def __init__(self, representation="rep"):
        self.context_calls, self.representation_calls = [], []
        self._representation = representation

    def context(self, **kwargs):
        self.context_calls.append(kwargs)
        return SimpleNamespace(representation=self._representation, peer_card=["fact"])

    def representation(self, **kwargs):
        self.representation_calls.append(kwargs)
        return "fallback"


def _manager(peer, **knobs):
    cfg = SimpleNamespace(
        write_frequency="turn", dialectic_reasoning_level="low", dialectic_dynamic=True,
        dialectic_max_chars=600, observation_mode="directional", user_observe_me=True,
        user_observe_others=True, ai_observe_me=True, ai_observe_others=True,
        message_max_chars=25000, dialectic_max_input_chars=10000, **knobs,
    )
    mgr = HonchoSessionManager(honcho=SimpleNamespace(), config=cfg)
    mgr._get_or_create_peer = lambda _peer_id: peer
    return mgr


class TestForwarding:
    def test_unset_knobs_send_nothing_extra(self):
        peer = _RecordingPeer()
        _manager(peer)._fetch_peer_context("p", "query", target="p")
        assert peer.context_calls == [{"target": "p", "search_query": "query"}]

    def test_knobs_reach_peer_context(self):
        peer = _RecordingPeer()
        mgr = _manager(peer, search_top_k=40, max_conclusions=40, include_most_frequent=False,
                       search_max_distance=None)
        mgr._fetch_peer_context("p", "query", target="p")
        assert peer.context_calls == [{"target": "p", "search_query": "query", "search_top_k": 40,
                                       "max_conclusions": 40, "include_most_frequent": False}]

    def test_knobs_reach_representation_fallback(self):
        peer = _RecordingPeer(representation="")
        mgr = _manager(peer, search_top_k=20, max_conclusions=20)
        result = mgr._fetch_peer_context("p", "query", target="p")
        assert result["representation"] == "fallback"
        assert peer.representation_calls == [{"target": "p", "search_query": "query",
                                              "search_top_k": 20, "max_conclusions": 20}]

    def test_current_query_recall_forwards_knobs(self):
        peer = _RecordingPeer()
        mgr = _manager(peer, search_top_k=40, max_conclusions=40, include_most_frequent=False)
        session = HonchoSession(key="k", user_peer_id="p", assistant_peer_id="a", honcho_session_id="k")
        mgr._cache[session.key] = session
        mgr.get_prefetch_context("k", "what changed?", current_query_only=True)
        assert peer.context_calls[0]["search_query"] == "what changed?"
        assert peer.context_calls[0]["search_top_k"] == 40
        assert peer.context_calls[0]["max_conclusions"] == 40
        assert peer.context_calls[0]["include_most_frequent"] is False
