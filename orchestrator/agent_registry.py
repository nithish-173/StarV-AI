from types import MappingProxyType


AGENT_DEFINITIONS = MappingProxyType({
    "main_chat": MappingProxyType({
        "name": "Main Chat",
        "status": "active",
        "allowed_actions": None,
        "can_prepare_plans": True,
    }),

    "coding_agent": MappingProxyType({
        "name": "Coding Agent",
        "status": "active",
        "allowed_actions": frozenset({
            "create_project",
            "create_folder",
            "create_file",
            "write_file",
            "read_file",
            "run_python",
        }),
        "can_prepare_plans": True,
    }),

    "research_agent": MappingProxyType({
        "name": "Research Agent",
        "status": "active",
        "allowed_actions": frozenset(),
        "can_prepare_plans": False,
    }),

    "memory_agent": MappingProxyType({
        "name": "Memory Agent",
        "status": "active",
        "allowed_actions": frozenset(),
        "can_prepare_plans": False,
    }),

    "browser_agent": MappingProxyType({
        "name": "Browser Agent",
        "status": "unavailable",
        "allowed_actions": frozenset(),
        "can_prepare_plans": False,
    }),

    "task_agent": MappingProxyType({
        "name": "Task Agent",
        "status": "active",
        "allowed_actions": frozenset(),
        "can_prepare_plans": False,
    }),

    "system_agent": MappingProxyType({
        "name": "System Agent",
        "status": "active",
        "allowed_actions": frozenset({
            "open_application",
            "type_text",
            "press_key",
            "open_android_application",
            "close_android_application",
        }),
        "can_prepare_plans": True,
    }),
})


def validate_agent_id(agent_id):
    if not isinstance(agent_id, str) or agent_id not in AGENT_DEFINITIONS:
        raise ValueError(f"Unsupported agent_id: {agent_id!r}")

    return agent_id


def get_agent_definition(agent_id):
    validate_agent_id(agent_id)
    return AGENT_DEFINITIONS[agent_id]


def is_agent_available(agent_id):
    definition = get_agent_definition(agent_id)
    return definition["status"] == "active"


def authorize_agent_plan(agent_id, plan):
    definition = get_agent_definition(agent_id)

    if definition["status"] != "active":
        return {
            "allowed": False,
            "reason": f"{definition['name']} is currently unavailable.",
        }

    if not definition["can_prepare_plans"]:
        return {
            "allowed": False,
            "reason": f"{definition['name']} cannot prepare executable plans.",
        }

    if not isinstance(plan, list) or not plan:
        return {
            "allowed": False,
            "reason": "An executable plan must be a non-empty list.",
        }

    allowed_actions = definition["allowed_actions"]

    if allowed_actions is None:
        return {
            "allowed": True,
            "reason": "Main Chat retains its existing action routing.",
        }

    for step in plan:
        if not isinstance(step, dict):
            return {
                "allowed": False,
                "reason": "Invalid action step.",
            }

        action = step.get("action")

        if not isinstance(action, str) or action not in allowed_actions:
            return {
                "allowed": False,
                "reason": (
                    f"{definition['name']} is not authorized "
                    f"to prepare action: {action!r}"
                ),
            }

    return {
        "allowed": True,
        "reason": "All plan actions are within the agent capability.",
    }
