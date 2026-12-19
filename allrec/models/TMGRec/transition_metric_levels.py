# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 TMGRec contributors.

"""Shared switches for hierarchical transition-metric logging."""


TRANSITION_LEVEL_GROUPS = {
    "Seen transition": 1,
    "Unseen transition": 1,
    "Unseen + SID2 seen": 2,
    "Unseen + SID2 unseen": 2,
    "Unseen + SID2 unseen + SID1 seen": 3,
    "Unseen + SID2 unseen + SID1 unseen": 3,
}


def transition_metric_levels(config):
    """Return the three logging switches with repository-wide defaults."""
    return (
        bool(config.get("log_transition_level1_metrics", True)),
        bool(config.get("log_transition_level2_metrics", False)),
        bool(config.get("log_transition_level3_metrics", False)),
    )


def transition_metrics_enabled(config):
    """Whether at least one transition-metric level is requested."""
    return any(transition_metric_levels(config))


def transition_level_enabled(config, level):
    """Return one 1-based transition logging switch."""
    if level not in (1, 2, 3):
        raise ValueError(f"transition metric level must be 1, 2, or 3, got {level}.")
    return transition_metric_levels(config)[level - 1]


def transition_group_enabled(config, group_name):
    """Whether a formatted transition row belongs to an enabled level.

    Unknown rows, such as frequency parents or model-specific ``Overall``
    summaries, are left untouched by the hierarchical switches.
    """
    normalized_name = str(group_name).strip()
    level = TRANSITION_LEVEL_GROUPS.get(normalized_name)
    if level is None:
        return True
    return transition_level_enabled(config, level)
