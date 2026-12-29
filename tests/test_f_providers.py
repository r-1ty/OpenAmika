"""Named OpenAI-compatible providers (f_providers.py): config, per-provider keys, role options, session headers and
token-only usage accounting. Offline: fake HTTP and the real role/usage machinery from _role_transports."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "brain"))
sys.path.insert(0, str(ROOT / "tests"))
import f_providers  # noqa: E402
from f_compat import COMPAT, _model_row  # noqa: E402
from f_providers import (default_key_env, forget_key_provider, load_providers, provider_role_config, save_key_provider,
                         save_providers, saved_key_provider, slug_id, token_usage_summary)  # noqa: E402
from f_roles import ROLES  # noqa: E402
from _role_transports import Reply, roles  # noqa: E402

BASE = "https://opencode.ai/inference/go/openai/v1"
VERCEL = "https://ai-gateway.vercel.sh/v1"


class RecordingHTTP:
    def __init__(self):
        self.calls = []
        self.response = None

    def post(self, url, **kwargs):
        self.calls.append({"url": url, "body": json.loads(json.dumps(kwargs.get("json"))), "headers": kwargs.get("headers")})
        if self.response is None:
            raise AssertionError("no scripted response")
        return self.response


class ProviderConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "config").mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip_validation_and_slugs(self):
        providers = [
            {"id": "opencode-go", "name": "OpenCode Go", "base_url": BASE + "/chat/completions",
             "key_env": "OPENCODE_GO_API_KEY", "key_base_url": BASE, "models": [{"name": "glm-5.3"}, {"name": "x" * 201}],
             "options": {"session_header": "X-OpenCode-Session", "user_agent": "OpenAmika/1.0",
                         "headers": {"X-Test": "1"}}},
            {"id": "vercel", "name": "Vercel AI Gateway", "base_url": VERCEL, "models": [{"name": "anthropic/claude-sonnet-5"}]},
            {"id": "Bad Id", "name": "nope", "base_url": VERCEL},
            {"id": "plain", "name": "Plain HTTP", "base_url": "http://8.8.8.8/v1"},
        ]
        save_providers(self.root, providers)
        loaded = load_providers(self.root)
        self.assertEqual([p["id"] for p in loaded], ["opencode-go", "vercel"])
        self.assertEqual(loaded[0]["base_url"], BASE)                     # /chat/completions trimmed
        self.assertEqual(loaded[0]["models"], [{"name": "glm-5.3"}])
        self.assertEqual(loaded[0]["options"]["session_header"], "x-opencode-session")
        self.assertEqual(loaded[1]["key_env"], default_key_env("vercel"))
        self.assertEqual(slug_id("My Provider", {"my-provider"}), "my-provider-2")


class ProviderKeyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "config").mkdir()
        (self.root / "brain").mkdir()
        self.env = self.root / "brain" / ".env"
        self.addCleanup(os.environ.pop, "AMIKA_COMPAT_OPENCODE_GO_KEY", None)
        self.addCleanup(os.environ.pop, "AMIKA_COMPAT_VERCEL_KEY", None)

    def tearDown(self):
        self.tmp.cleanup()

    def provider(self, pid, base):
        return {"id": pid, "name": pid, "base_url": base, "key_env": default_key_env(pid),
                "key_base_url": base, "models": [{"name": "m"}], "options": {}}

    def test_keys_are_bound_to_their_own_address_and_removed_with_the_provider(self):
        env1 = default_key_env("opencode-go")
        save_key_provider(self.env, env1, "sk-one")
        save_providers(self.root, [self.provider("opencode-go", BASE)])
        ok = load_providers(self.root)[0]
        self.assertEqual(saved_key_provider(ok), "sk-one")
        self.assertEqual(saved_key_provider(ok, VERCEL), "")
        self.assertIn(env1 + "=sk-one", self.env.read_text(encoding="utf-8"))
        # a provider config read before the key is replaced gets no key
        save_key_provider(self.env, env1, "sk-two")
        self.assertEqual(saved_key_provider(ok), "")
        self.assertEqual(saved_key_provider(load_providers(self.root)[0]), "sk-two")
        forget_key_provider(self.env, env1)
        self.assertNotIn(env1, self.env.read_text(encoding="utf-8"))
        self.assertEqual(saved_key_provider(load_providers(self.root)[0]), "")

    def test_role_config_carries_provider_identity_and_refuses_unknown_models(self):
        provider = self.provider("opencode-go", BASE)
        provider["options"] = {"session_header": "x-opencode-session"}
        cfg = provider_role_config(provider, "m", "deep")
        self.assertEqual((cfg["provider_id"], cfg["provider_name"], cfg["base_url"]), ("opencode-go", "opencode-go", BASE))
        self.assertEqual(cfg["provider_options"]["session_header"], "x-opencode-session")
        with self.assertRaises(ValueError):
            provider_role_config(provider, "missing", "deep")


class ProviderRoleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "brain-root"
        self.http = RecordingHTTP()
        self.r = roles(self.root, http=self.http)
        self.addCleanup(self.r.memory.close)
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(os.environ.pop, "AMIKA_COMPAT_OPENCODE_GO_KEY", None)

    def configure(self):
        env = default_key_env("opencode-go")
        (self.root / "brain").mkdir(parents=True, exist_ok=True)
        save_key_provider(self.root / "brain" / ".env", env, "sk-opencode")
        save_providers(self.root, [{
            "id": "opencode-go", "name": "OpenCode Go", "base_url": BASE, "key_env": env,
            "key_base_url": BASE, "models": [{"name": "glm-5.3"}, {"name": "deepseek-v4.1-flash"}],
            "options": {"session_header": "x-opencode-session", "user_agent": "OpenAmika/1.0", "headers": {"X-Extra": "yes"}},
            "detected_at": "t"}])
        self.r.manager.reload_compat()

    def test_role_options_are_generated_per_provider_and_usable_together_with_legacy(self):
        self.configure()
        manager = self.r.manager
        self.assertIn("surface:compat:opencode-go:glm-5.3", manager.options["surface"])
        self.assertIn("deep:compat:opencode-go:deepseek-v4.1-flash", manager.options["deep"])
        self.assertIn("surface:compat:fast", manager.options["surface"])             # legacy slot kept
        result = manager.set({"surface": "surface:compat:opencode-go:glm-5.3", "deep": "deep:compat:opencode-go:deepseek-v4.1-flash",
                              "reflection": "reflection:compat:opencode-go:glm-5.3", "memory_write": "memory_write:compat:opencode-go:glm-5.3"})
        self.assertEqual(result["transport"], COMPAT)
        self.assertIn("opencode-go", result["options"]["surface"][0]["name"] + str(result["options"]))

    def test_request_uses_provider_key_headers_and_stable_session_and_records_tokens(self):
        self.configure()
        manager = self.r.manager
        manager.set({role: f"{role}:compat:opencode-go:glm-5.3" for role in ROLES})
        self.http.response = Reply({"model": "glm-5.3", "choices": [{"message": {"role": "assistant", "content": "ok"},
                                                                     "finish_reason": "stop"}],
                                    "usage": {"prompt_tokens": 400, "completion_tokens": 3,
                                              "prompt_tokens_details": {"cached_tokens": 100}}})
        cfg = manager.selected("surface")["config"]
        result = self.r.g["F_ROLE_COMPLETE"]("surface", [{"role": "user", "content": "hi"}], turn_id="turn-1")
        self.assertEqual(result["text"], "ok")
        call = self.http.calls[-1]
        self.assertEqual(call["url"], BASE + "/chat/completions")
        self.assertEqual(call["headers"]["Authorization"], "Bearer sk-opencode")
        self.assertEqual(call["headers"]["User-Agent"], "OpenAmika/1.0")
        self.assertEqual(call["headers"]["X-Extra"], "yes")
        first_session = call["headers"]["x-opencode-session"]

        self.http.response = Reply({"model": "glm-5.3", "choices": [{"message": {"role": "assistant", "content": "ok"},
                                                                     "finish_reason": "stop"}],
                                    "usage": {"prompt_tokens": 400, "completion_tokens": 3,
                                              "prompt_tokens_details": {"cached_tokens": 100}}})
        self.r.g["F_ROLE_COMPLETE"]("surface", [{"role": "user", "content": "again"}], turn_id="turn-1")
        self.assertEqual(self.http.calls[-1]["headers"]["x-opencode-session"], first_session)
        self.r.g["F_ROLE_COMPLETE"]("deep", [{"role": "user", "content": "other"}], turn_id="turn-2")
        self.assertNotEqual(self.http.calls[-1]["headers"]["x-opencode-session"], first_session)
        # the provider's name (not the legacy compat tag) is in the receipt and the ledger hangs on it
        with self.r.meter.read_connection() as conn:
            row = conn.execute("SELECT provider, model, tokens_json, pricing_status FROM requests ORDER BY rowid DESC LIMIT 1").fetchone()
        self.assertEqual(row["provider"], "openai_compat")
        self.assertEqual(row["model"], "opencode-go/glm-5.3")
        tokens = json.loads(row["tokens_json"])
        self.assertEqual((tokens["input_uncached_tokens"], tokens["cache_read_tokens"], tokens["output_tokens"]), (300, 100,3))
        self.assertIn(row["pricing_status"], ("priced", "unpriced", "partial"))

        summary = token_usage_summary(self.r.meter)
        self.assertTrue(summary["ok"])
        self.assertGreaterEqual(summary["lifetime"]["total_tokens"], 403)
        self.assertGreaterEqual(summary["display"]["total_tokens"], 403)
        models = {row["model"]: row for row in summary["by_model_lifetime"]}
        self.assertIn("opencode-go/glm-5.3", models)
        self.assertEqual(models["opencode-go/glm-5.3"]["cache_read_tokens"], 300)

    def test_reload_and_removal_fall_back_to_the_legacy_preset(self):
        self.configure()
        manager = self.r.manager
        manager.set({role: f"{role}:compat:opencode-go:glm-5.3" for role in ROLES})
        save_providers(self.root, [])
        result = manager.reload_compat()
        self.assertNotIn("deep:compat:opencode-go:glm-5.3", manager.options["deep"])
        self.assertIn(result["selections"]["deep"], manager.options["deep"])
        self.assertNotIn(":compat:opencode-go:", result["selections"]["deep"])


class ProviderRouteTests(unittest.TestCase):
    def setUp(self):
        from flask import Flask, jsonify, request
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "brain-root"
        (self.root / "brain").mkdir(parents=True, exist_ok=True)

        class HTTP(RecordingHTTP):
            def get(self, url, **kwargs):
                self.calls.append({"url": url, "method": "GET", "headers": kwargs.get("headers")})
                class Models:
                    status_code = 200
                    def json(self):
                        return {"data": [{"id": "m1"}, {"id": "m2"}]}
                    def close(self):
                        pass
                return Models()

        self.http = HTTP()
        self.r = roles(self.root, http=self.http)
        self.addCleanup(self.r.memory.close)
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(os.environ.pop, "AMIKA_COMPAT_OPENCODE_GO_KEY", None)
        app = Flask("test")
        self.r.g.update(app=app, request=request, jsonify=jsonify, __file__=str(self.root / "brain" / "webui.py"))
        f_providers.install_providers(self.r.g)
        self.web = app.test_client()

    def post(self, path, action, body):
        return self.web.post(path, json=body, headers={"X-Build-F-Action": action})

    def test_detect_use_and_delete_a_provider_through_the_routes(self):
        denied = self.web.post("/api/build_f/providers/detect", json={})
        self.assertEqual(denied.status_code, 403)
        reply = self.post("/api/build_f/providers/detect", "providers-detect",
                          {"name": "OpenCode Go", "base_url": "http://127.0.0.1:1234/v1", "api_key": "sk-test-key",
                           "options": {"session_header": "x-opencode-session"}})
        self.assertEqual(reply.status_code, 200, reply.get_json())
        data = reply.get_json()
        self.assertTrue(data["ok"] and data["reachable"])
        self.assertEqual(data["provider"]["id"], "opencode-go")
        self.assertTrue(data["provider"]["key_saved"])
        self.assertEqual(data["provider"]["models"], ["m1", "m2"])
        self.assertNotIn("sk-test-key", json.dumps(data))
        env_text = (self.root / "brain" / ".env").read_text(encoding="utf-8")
        self.assertIn("AMIKA_COMPAT_OPENCODE_GO_KEY=sk-test-key", env_text)
        listed = self.web.get("/api/build_f/providers").get_json()
        self.assertEqual([p["id"] for p in listed["providers"]], ["opencode-go"])
        self.assertNotIn("sk-test-key", json.dumps(listed))

        self.assertIn("deep:compat:opencode-go:m1", self.r.manager.options["deep"])
        use = self.post("/api/build_f/providers/use", "providers-use", {"provider": "opencode-go", "model": "m1"})
        self.assertEqual(use.status_code, 200, use.get_json())
        self.assertEqual(self.r.manager.selections["deep"], "deep:compat:opencode-go:m1")
        self.assertEqual(set(use.get_json()["providers"][0]["in_use"]), set(ROLES))

        removed = self.post("/api/build_f/providers/delete", "providers-delete", {"id": "opencode-go"})
        self.assertEqual(removed.status_code, 200, removed.get_json())
        self.assertEqual(removed.get_json()["providers"], [])
        self.assertNotIn("AMIKA_COMPAT_OPENCODE_GO_KEY=", (self.root / "brain" / ".env").read_text(encoding="utf-8"))
        self.assertNotIn("deep:compat:opencode-go:m1", self.r.manager.options["deep"])

    def test_token_summary_route_reports_tokens(self):
        body = self.web.get("/api/build_f/tokens").get_json()
        self.assertTrue(body["ok"])
        for group in ("lifetime", "display"):
            self.assertIn("total_tokens", body[group])
            self.assertIn("output_tokens", body[group])
        self.assertIn("by_model_lifetime", body)
