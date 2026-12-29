"""Named OpenAI-compatible model providers (OpenCode Go, Vercel AI Gateway, any other compatible gateway).

``config/providers.json`` (git-ignored) holds the provider entries: id, display name, base URL, the name of the env
variable holding the API key (brain/.env), the models detected there, and optional request options (extra headers,
a session header such as OpenCode Go's ``x-opencode-session``, a User-Agent). Keys are never stored in this file and
never returned to pages; each key is bound to the exact base URL it was entered for. The legacy single
``config/openai_compat.json`` slot in f_compat stays as it was; these are additional providers, and every one of them
uses the same CompatClient transport.

The role manager turns every model of every provider into a role option ``<role>:compat:<provider id>:<model>``.
Token counts reported by the gateways are recorded in the usage meter as usual; no cost estimate is made for these
providers (the ledger keeps the transport's existing unreported/local cost handling).
"""
from __future__ import annotations

import copy
import itertools
import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

from f_compat import (COMPAT, KEY_REFUSED, _KEY_RE, _model_row, compat_base_url, discover, ledger_name,
                      merged_models)
from f_memory import _write
from f_openrouter import OpenRouterError, ROLES

CONFIG_NAME = "providers.json"
KEY_HEADER_ENV = "AMIKA_SERVICE_TOKEN"          # unrelated; kept out of provider key names
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
KEY_ENV_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
HEADER_NAME_RE = re.compile(r"^[A-Za-z0-9-]{1,48}$")
OPTION_KEYS = ("headers", "session_header", "user_agent", "description")
_KEY_CHANGES = itertools.count(1)
_KEY_STAMPS: dict[str, int] = {}
SAVING = threading.Lock()


class Provider(dict):
    """One provider entry as load_providers read it; key_stamp is the state of its key env when it was read."""


def default_key_env(provider_id: str) -> str:
    return "AMIKA_COMPAT_" + re.sub(r"[^A-Z0-9]", "_", provider_id.upper()) + "_KEY"


def _provider_id(value) -> str:
    text = str(value or "").strip().lower()
    if not ID_RE.fullmatch(text):
        raise ValueError("Provider id must be 1-40 lowercase letters, digits, '-' or '_'.")
    if text in ("compat", "openai_compat", "openrouter", "alibaba", "ollama", "local"):
        raise ValueError("That provider id is reserved.")
    return text


def slug_id(name: str, taken=()) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", str(name or "").lower()).strip("-")[:32] or "provider"
    candidate, n = base, 2
    while candidate in taken:
        candidate = f"{base[:30]}-{n}"
        n += 1
    return candidate


def _options(value) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("options must be an object")
    out = {}
    headers = value.get("headers")
    if headers is not None:
        if not isinstance(headers, dict) or len(headers) > 16:
            raise ValueError("options.headers must be an object with at most 16 headers")
        clean = {}
        for name, val in headers.items():
            if not isinstance(name, str) or not HEADER_NAME_RE.fullmatch(name):
                raise ValueError("options.headers has an invalid header name")
            if not isinstance(val, str) or len(val) > 1024 or any(c in val for c in "\r\n"):
                raise ValueError("options.headers values must be one-line strings")
            clean[name] = val
        if clean:
            out["headers"] = clean
    session_header = value.get("session_header")
    if session_header not in (None, ""):
        if not isinstance(session_header, str) or not HEADER_NAME_RE.fullmatch(session_header):
            raise ValueError("options.session_header must be a header name")
        out["session_header"] = session_header.lower()
    ua = value.get("user_agent")
    if ua not in (None, ""):
        if not isinstance(ua, str) or len(ua) > 200 or any(c in ua for c in "\r\n"):
            raise ValueError("options.user_agent must be one line")
        out["user_agent"] = ua
    desc = value.get("description")
    if isinstance(desc, str) and desc.strip():
        out["description"] = desc.strip()[:400]
    return out


def _read_doc(root):
    path = Path(root) / "config" / CONFIG_NAME
    if not path.is_file():
        return {"version": 1, "providers": []}
    try:
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError:
        doc = {}
    if not isinstance(doc, dict) or not isinstance(doc.get("providers"), list):
        return {"version": 1, "providers": []}
    return doc


def load_providers(root) -> list[Provider]:
    """Valid provider entries from config/providers.json, in file order; malformed entries are skipped."""
    out: list[Provider] = []
    seen = set()
    for raw in _read_doc(root).get("providers") or []:
        if not isinstance(raw, dict):
            continue
        try:
            pid = _provider_id(raw.get("id"))
        except ValueError:
            continue
        if pid in seen:
            continue
        try:
            base = compat_base_url(raw.get("base_url"))
        except ValueError:
            continue
        name = str(raw.get("name") or pid).strip()[:80] or pid
        key_env = str(raw.get("key_env") or default_key_env(pid))
        if not KEY_ENV_RE.fullmatch(key_env):
            key_env = default_key_env(pid)
        try:
            options = _options(raw.get("options"))
        except ValueError:
            options = {}
        models = [m for m in (_model_row(r) for r in (raw.get("models") or [])) if m]
        bound = raw.get("key_base_url")
        provider = Provider({
            "id": pid, "name": name, "base_url": base, "key_env": key_env,
            "key_base_url": bound if isinstance(bound, str) else None,
            "detected_at": raw.get("detected_at"), "models": models, "options": options,
        })
        provider.key_stamp = _KEY_STAMPS.get(key_env, 0)
        out.append(provider)
        seen.add(pid)
    return out


def _plain(provider) -> dict:
    return {
        "id": provider["id"], "name": provider.get("name") or provider["id"],
        "base_url": provider["base_url"], "key_env": provider.get("key_env") or default_key_env(provider["id"]),
        "key_base_url": provider.get("key_base_url"),
        "detected_at": provider.get("detected_at"),
        "models": copy.deepcopy(provider.get("models") or []),
        "options": copy.deepcopy(provider.get("options") or {}),
    }


def save_providers(root, providers) -> None:
    doc = {"version": 1, "providers": [_plain(p) for p in providers]}
    _write(Path(root) / "config" / CONFIG_NAME, doc)


def saved_key_provider(provider, base_url=None) -> str:
    """The provider's key from brain/.env, only for the address it was entered for and only if not replaced since
    this provider config was read."""
    bound = provider.get("key_base_url")
    base = base_url or provider.get("base_url")
    if not bound or bound != base:
        return ""
    env = provider.get("key_env")
    if not env:
        return ""
    key = os.getenv(env) or ""
    stamp = getattr(provider, "key_stamp", _KEY_STAMPS.get(env, 0))
    return key if stamp == _KEY_STAMPS.get(env, 0) else ""


def save_key_provider(env_path, key_env, key) -> None:
    """Write one provider's key into brain/.env under key_env."""
    global _KEY_STAMPS
    from f_persona import _write_atomic
    if not KEY_ENV_RE.fullmatch(str(key_env or "")):
        raise ValueError("That provider's key variable name is not valid.")
    if not _KEY_RE.fullmatch(key):
        raise ValueError(KEY_REFUSED)
    env_path = Path(env_path)
    lines = env_path.read_text(encoding="utf-8-sig").splitlines() if env_path.is_file() else []
    entry = f"{key_env}={key}"
    for index, line in enumerate(lines):
        if line.strip().startswith(key_env + "="):
            lines[index] = entry
            break
    else:
        lines.append(entry)
    _write_atomic(env_path, "\n".join(lines) + "\n", private=True)
    _KEY_STAMPS[key_env] = next(_KEY_CHANGES)       # before the value: an earlier provider read gets no key
    os.environ[key_env] = key


def forget_key_provider(env_path, key_env) -> None:
    global _KEY_STAMPS
    from f_persona import _write_atomic
    env_path = Path(env_path)
    if not env_path.is_file():
        os.environ.pop(key_env, None)
        _KEY_STAMPS[key_env] = next(_KEY_CHANGES)
        return
    lines = env_path.read_text(encoding="utf-8-sig").splitlines()
    kept = [line for line in lines if not line.strip().startswith(str(key_env) + "=")]
    if kept != lines:
        _write_atomic(env_path, "\n".join(kept) + ("\n" if kept else ""), private=True)
    os.environ.pop(key_env, None)
    _KEY_STAMPS[key_env] = next(_KEY_CHANGES)


def provider_role_config(provider, model_name, role, *, max_tokens=None):
    """Role config for a named provider's model; the CompatClient reads provider_id/name/options from it."""
    from f_compat import compat_role_config
    config = compat_role_config(provider, model_name, role, max_tokens=max_tokens)
    config["provider_id"] = provider["id"]
    config["provider_name"] = provider.get("name") or provider["id"]
    config["provider_options"] = copy.deepcopy(provider.get("options") or {})
    config["key_env"] = provider.get("key_env")
    return config


def ledger_model(config) -> str:
    """Ledger label: the model name, prefixed with the provider id for named providers."""
    base = ledger_name(config["model_id"])
    pid = config.get("provider_id")
    if not pid:
        return base
    try:
        from f_usage import _label
        return _label(f"{pid}/{base}")
    except ValueError:
        return base


def _provider_status(provider, manager=None) -> dict:
    in_use = []
    if manager is not None:
        with getattr(manager, "lock", threading.RLock()):
            for role in ROLES:
                option = manager.options.get(role, {}).get(manager.selections.get(role), {})
                cfg = option.get("config") or {}
                if option.get("transport") == COMPAT and cfg.get("provider_id") == provider["id"]:
                    in_use.append(role)
    return {
        "id": provider["id"], "name": provider.get("name") or provider["id"],
        "base_url": provider["base_url"], "key_env": provider.get("key_env") or default_key_env(provider["id"]),
        "key_saved": bool(saved_key_provider(provider)),
        "detected_at": provider.get("detected_at"),
        "models": [m["name"] for m in provider.get("models") or []],
        "options": copy.deepcopy(provider.get("options") or {}),
        "in_use": in_use,
    }


def token_usage_summary(meter):
    """Compact token totals (lifetime and display window) plus per provider/model breakdown; no cost focus."""
    summary = meter.summary(recent_limit=0) if meter is not None else {}
    token_keys = ("total_tokens", "total_input_tokens", "input_uncached_tokens", "cache_read_tokens",
                  "output_tokens", "reasoning_tokens")

    def compact(group):
        tokens = (group or {}).get("tokens") or {}
        return {
            "requests": (group or {}).get("requests", 0),
            **{key: int(tokens.get(key) or 0) for key in token_keys},
            "cache_hit_pct": (group or {}).get("cache_hit_pct"),
            "cost_usd": (group or {}).get("total_estimated_usd", 0.0),
        }

    def by_model(group):
        rows = []
        for row in (group or {}).get("by_model") or []:
            tokens = row.get("tokens") or {}
            rows.append({"provider": row.get("provider"), "model": row.get("model"),
                         "requests": row.get("requests", 0),
                         **{key: int(tokens.get(key) or 0) for key in token_keys}})
        return sorted(rows, key=lambda r: (-r["total_tokens"], str(r["model"])))

    lifetime = compact(summary)
    display = compact(summary.get("display"))
    return {"ok": True, "lifetime": lifetime, "display": display,
            "by_model_lifetime": by_model(summary), "by_model_display": by_model(summary.get("display"))}


def install_providers(g):
    """Provider management routes + the token summary route."""
    app, request, jsonify = g["app"], g["request"], g["jsonify"]
    root = Path(g["__file__"]).resolve().parent.parent
    env_path = root / "brain" / ".env"

    def action_request(action):
        if request.headers.get("Origin") or request.headers.get("X-Build-F-Action") != action:
            raise PermissionError("Use the OpenAmika page for this action.")
        value = request.get_json(silent=True) if request.is_json else None
        if not isinstance(value, dict):
            raise ValueError("A JSON object is required.")
        return value

    def manager_reload():
        manager = g.get("F_ROLES")
        if manager is not None and hasattr(manager, "reload_compat"):
            manager.reload_compat()

    def list_status():
        manager = g.get("F_ROLES")
        providers = manager.providers if manager is not None and hasattr(manager, "providers") else load_providers(root)
        return {"ok": True, "providers": [_provider_status(p, manager) for p in providers]}

    @app.route("/api/build_f/providers", methods=["GET"])
    def providers_get():
        return jsonify(list_status())

    @app.route("/api/build_f/providers/detect", methods=["POST"])
    def providers_detect():
        try:
            value = action_request("providers-detect")
            raw_id = value.get("id")
            with SAVING:
                current = load_providers(root)
                taken = {p["id"] for p in current}
                if raw_id in (None, ""):
                    name = str(value.get("name") or "").strip()[:80]
                    if not name:
                        raise ValueError("Give the provider a name.")
                    pid = slug_id(name, taken)
                    existing = None
                else:
                    pid = _provider_id(raw_id)
                    existing = next((p for p in current if p["id"] == pid), None)
                    name = str(value.get("name") or (existing["name"] if existing else pid)).strip()[:80] or pid
                base = compat_base_url(value.get("base_url"))
                from f_compat import local_address
                local_address(base)                    # public over plain http is refused before anything is asked
                new_key = str(value.get("api_key") or "").strip()
                if new_key and not _KEY_RE.fullmatch(new_key):
                    raise ValueError(KEY_REFUSED)
                key_env = (existing["key_env"] if existing else
                           str(value.get("key_env") or default_key_env(pid)))
                if not KEY_ENV_RE.fullmatch(key_env):
                    raise ValueError("That provider's key variable name is not valid.")
                options = _options(value.get("options")) if "options" in value else (
                    copy.deepcopy(existing.get("options") or {}) if existing else {})
                key = new_key or (saved_key_provider(existing, base) if existing else "")
                try:
                    models = discover(g["http_requests"], base, key)
                except OpenRouterError as error:
                    return jsonify({"ok": False, "error": f"No usable answer from {base}: {str(error)[:160]}"}), 503
                except Exception:
                    return jsonify({"ok": False, "error": f"Nothing answers at {base} — is the provider running?"}), 503
                bound = existing.get("key_base_url") if existing else None
                entry = {**(dict(existing) if existing else {}), "id": pid, "name": name, "base_url": base,
                         "key_env": key_env, "key_base_url": bound, "options": options,
                         "models": merged_models(existing.get("models") if existing else [], models),
                         "detected_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                others = [p for p in current if p["id"] != pid]
                try:
                    if new_key:
                        if bound and bound != base:
                            save_providers(root, others + [{**entry, "key_base_url": None}])
                        save_key_provider(env_path, key_env, new_key)
                        bound = base
                        entry["key_base_url"] = base
                    save_providers(root, others + [entry])
                finally:
                    manager_reload()
                fresh = next((p for p in load_providers(root) if p["id"] == pid), None)
                out = list_status()
                out["provider"] = _provider_status(fresh, g.get("F_ROLES")) if fresh else None
                out["reachable"] = True
                return jsonify(out)
        except PermissionError as error:
            return jsonify({"ok": False, "error": str(error)}), 403
        except ValueError as error:
            return jsonify({"ok": False, "error": str(error)}), 400

    @app.route("/api/build_f/providers/delete", methods=["POST"])
    def providers_delete():
        try:
            value = action_request("providers-delete")
            pid = _provider_id(value.get("id"))
            with SAVING:
                current = load_providers(root)
                target = next((p for p in current if p["id"] == pid), None)
                if target is None:
                    raise ValueError("No such provider.")
                save_providers(root, [p for p in current if p["id"] != pid])
                forget_key_provider(env_path, target["key_env"])
                manager_reload()
            return jsonify(list_status())
        except PermissionError as error:
            return jsonify({"ok": False, "error": str(error)}), 403
        except ValueError as error:
            return jsonify({"ok": False, "error": str(error)}), 400

    @app.route("/api/build_f/providers/use", methods=["POST"])
    def providers_use():
        manager = g.get("F_ROLES")
        if manager is None:
            return jsonify({"ok": False, "error": "Model choices are not installed yet."}), 503
        try:
            value = action_request("providers-use")
            pid = _provider_id(value.get("provider"))
            model = value.get("model")
            roles = value.get("roles") if isinstance(value.get("roles"), dict) else {}
            force = value.get("force", False)
            if not isinstance(force, bool):
                raise ValueError("force must be true or false.")
            selections = {}
            for role in ROLES:
                name = roles.get(role, model)
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("Pick a detected model (one for all four roles, or one per role).")
                key = f"{role}:compat:{pid}:{name.strip()}"
                if key not in manager.options[role]:
                    raise ValueError(f"{name} is not a detected model of provider {pid} for the {role} role — detect models first.")
                selections[role] = key
            result = manager.set(selections, force=True) if force else manager.set(selections)
            return jsonify({"ok": True, "selections": result["selections"], "transport": result["transport"],
                            "providers": list_status()["providers"]})
        except PermissionError as error:
            return jsonify({"ok": False, "error": str(error)}), 403
        except ValueError as error:
            return jsonify({"ok": False, "error": str(error)}), 400
        except RuntimeError as error:
            reasons = list(getattr(error, "reasons", None) or [])
            message = ("Model selection is busy: " + "; ".join(reasons) + ". Wait a moment, or press Unlock (she stops "
                       "what she is doing).") if reasons else "Model selection is busy. Wait for all speech and memory work to finish."
            return jsonify({"ok": False, "error": message, "code": "model_busy", "busy": reasons}), 409

    @app.route("/api/build_f/tokens", methods=["GET"])
    def tokens_get():
        return jsonify(token_usage_summary(g.get("F_METER")))
