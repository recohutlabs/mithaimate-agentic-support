from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Mapping

import yaml

from support_bot.config import get_settings


class PolicyConfigurationError(RuntimeError):
    pass


class PolicyService:
    """Generic loader and evaluator. Business rules live only in policies.yaml."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path or get_settings().policy_path).resolve()
        self._mtime: float | None = None
        self._store: Dict[str, Any] = {}
        self.reload(force=True)

    def reload(self, force: bool = False) -> None:
        if not self.path.exists():
            raise PolicyConfigurationError(f"Policy file not found: {self.path}")
        mtime = self.path.stat().st_mtime
        if not force and self._mtime == mtime:
            return
        with self.path.open("r", encoding="utf-8") as handle:
            store = yaml.safe_load(handle) or {}
        self._validate_store(store)
        self._store = store
        self._mtime = mtime

    def _fresh(self) -> Dict[str, Any]:
        self.reload()
        return self._store

    @staticmethod
    def _validate_store(store: Mapping[str, Any]) -> None:
        if "settings" not in store or "policies" not in store:
            raise PolicyConfigurationError("Policy file must contain settings and policies.")
        settings = store["settings"]
        for key in ("default_confidence_threshold", "clarification_confidence_threshold"):
            value = float(settings.get(key, -1))
            if not 0.0 <= value <= 1.0:
                raise PolicyConfigurationError(f"{key} must be between 0 and 1.")

        valid_routes = {"clarify", "customer_confirmation", "hitl", "execute", "respond"}
        for issue_type, policy in store["policies"].items():
            required = {"id", "version", "required_fields", "allowed_agent_actions", "rules"}
            missing = required - set(policy)
            if missing:
                raise PolicyConfigurationError(
                    f"Policy '{issue_type}' is missing: {sorted(missing)}"
                )
            if policy["id"] != issue_type:
                raise PolicyConfigurationError(
                    f"Policy key '{issue_type}' must match id '{policy['id']}'."
                )
            threshold = float(
                policy.get("confidence_threshold", settings["default_confidence_threshold"])
            )
            if not 0.0 <= threshold <= 1.0:
                raise PolicyConfigurationError(
                    f"Policy '{issue_type}' confidence_threshold must be between 0 and 1."
                )
            rules = policy["rules"]
            if not rules:
                raise PolicyConfigurationError(f"Policy '{issue_type}' has no rules.")
            seen_rule_ids: set[str] = set()
            for rule in rules:
                rule_id = rule.get("id")
                if not rule_id or rule_id in seen_rule_ids:
                    raise PolicyConfigurationError(
                        f"Policy '{issue_type}' contains a missing or duplicate rule id: {rule_id!r}."
                    )
                seen_rule_ids.add(rule_id)
                outcome = rule.get("outcome") or {}
                preferred = outcome.get("preferred_action")
                allowed = list(outcome.get("allowed_actions") or [])
                policy_allowed = set(policy.get("allowed_agent_actions") or [])
                undeclared = set(allowed) - policy_allowed
                if undeclared:
                    raise PolicyConfigurationError(
                        f"Rule '{rule_id}' contains actions not declared by policy "
                        f"'{issue_type}': {sorted(undeclared)}"
                    )
                if not preferred or preferred not in allowed:
                    raise PolicyConfigurationError(
                        f"Rule '{rule_id}' preferred_action must appear in allowed_actions."
                    )
                route = outcome.get("route")
                if route not in valid_routes:
                    raise PolicyConfigurationError(
                        f"Rule '{rule_id}' has invalid route: {route!r}."
                    )

    def settings(self) -> Dict[str, Any]:
        return copy.deepcopy(self._fresh()["settings"])

    def issue_types(self) -> list[str]:
        return list(self._fresh()["policies"].keys())

    def get_policy(self, issue_type: str) -> Dict[str, Any]:
        policies = self._fresh()["policies"]
        return copy.deepcopy(policies.get(issue_type, policies["unknown"]))

    def get_policy_for_agent(self, issue_type: str) -> Dict[str, Any]:
        policy = self.get_policy(issue_type)
        return {
            "id": policy["id"],
            "version": str(policy["version"]),
            "effective_from": policy.get("effective_from"),
            "description": policy.get("description"),
            "required_fields": policy.get("required_fields", []),
            "allowed_agent_actions": policy.get("allowed_agent_actions", []),
            "prohibited_actions": policy.get("prohibited_actions", []),
            "confidence_threshold": policy.get("confidence_threshold"),
            "rules": policy.get("rules", []),
        }

    @staticmethod
    def _present(facts: Mapping[str, Any], field: str) -> bool:
        value = facts.get(field)
        return value not in (None, "", [], {})

    @staticmethod
    def _normalized(value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value

    def _condition_matches(self, condition: Mapping[str, Any], facts: Mapping[str, Any]) -> bool:
        if condition.get("always") is True:
            return True

        for key, expected in condition.items():
            if key == "always":
                continue
            if key.endswith("_present"):
                field = key[: -len("_present")]
                if self._present(facts, field) is not bool(expected):
                    return False
                continue
            if key.endswith("_in"):
                field = key[: -len("_in")]
                actual = self._normalized(facts.get(field))
                allowed = {self._normalized(item) for item in (expected or [])}
                if actual not in allowed:
                    return False
                continue
            if self._normalized(facts.get(key)) != self._normalized(expected):
                return False
        return True

    def resolve_rule(self, issue_type: str, facts: Mapping[str, Any]) -> Dict[str, Any]:
        policy = self.get_policy(issue_type)
        for rule in policy.get("rules", []):
            if self._condition_matches(rule.get("when", {}), facts):
                outcome = copy.deepcopy(rule.get("outcome", {}))
                return {
                    "policy_id": policy["id"],
                    "policy_version": str(policy["version"]),
                    "policy_name": policy.get("name", policy["id"]),
                    "policy_rule_id": rule["id"],
                    "required_fields": policy.get("required_fields", []),
                    "policy_allowed_actions": policy.get("allowed_agent_actions", []),
                    "policy_prohibited_actions": policy.get("prohibited_actions", []),
                    **outcome,
                }
        raise PolicyConfigurationError(f"No policy rule matched issue type '{issue_type}'.")

    def required_fields(self, issue_type: str) -> list[str]:
        return list(self.get_policy(issue_type).get("required_fields", []))

    def field_prompt(self, issue_type: str, field: str) -> str | None:
        prompts = self.get_policy(issue_type).get("field_prompts", {}) or {}
        value = prompts.get(field)
        return str(value) if value else None

    def clarification_for_fields(self, issue_type: str, fields: list[str]) -> str:
        if not fields:
            return "Could you confirm the exact issue and the action you want us to take?"
        prompts = [self.field_prompt(issue_type, field) for field in fields]
        prompts = [prompt for prompt in prompts if prompt]
        if prompts:
            return prompts[0]
        if len(fields) == 1:
            return f"Please share {fields[0]}."
        return "Please share: " + ", ".join(fields) + "."

    def missing_required_fields(
        self,
        issue_type: str,
        facts: Mapping[str, Any],
    ) -> list[str]:
        policy = self.get_policy(issue_type)
        return [
            field for field in policy.get("required_fields", []) if not self._present(facts, field)
        ]

    def is_always_hitl_action(self, action_name: str) -> bool:
        return action_name in set(self.settings().get("always_hitl_actions", []))

    def is_write_action(self, action_name: str) -> bool:
        return action_name in set(self.settings().get("write_actions", []))

    def is_globally_prohibited(self, action_name: str) -> bool:
        return action_name in set(self.settings().get("globally_prohibited_actions", []))

    def confidence_threshold(self, issue_type: str) -> float:
        policy = self.get_policy(issue_type)
        return float(
            policy.get(
                "confidence_threshold",
                self.settings().get("default_confidence_threshold", 0.86),
            )
        )

    def clarification_threshold(self) -> float:
        return float(self.settings().get("clarification_confidence_threshold", 0.70))

    def max_clarification_rounds(self) -> int:
        return max(1, int(self.settings().get("max_clarification_rounds", 2)))

    @staticmethod
    def action_allowed(action: str, resolution: Mapping[str, Any]) -> bool:
        allowed = set(resolution.get("allowed_actions", []))
        return action in allowed


@lru_cache(maxsize=1)
def get_policy_service() -> PolicyService:
    return PolicyService()
