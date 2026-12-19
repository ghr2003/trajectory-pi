"""Exact EgoDex/ARKit 25-joint to MediaPipe/MANO-like 21-joint mapping."""

from __future__ import annotations

from typing import Literal

HandSide = Literal["left", "right"]

CANONICAL_NAMES = (
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
)


def egodex_joint_names(side: HandSide) -> tuple[str, ...]:
    """Return source datasets in canonical order.

    EgoDex exposes 24 finger joints plus ``{side}Hand``.  The explicit
    metacarpals of index/middle/ring/little are intentionally omitted: their
    knuckles correspond to the four MediaPipe/MANO MCP landmarks.  The thumb
    already has exactly four joints.
    """
    p = side
    return (
        f"{p}Hand",
        f"{p}ThumbKnuckle",
        f"{p}ThumbIntermediateBase",
        f"{p}ThumbIntermediateTip",
        f"{p}ThumbTip",
        f"{p}IndexFingerKnuckle",
        f"{p}IndexFingerIntermediateBase",
        f"{p}IndexFingerIntermediateTip",
        f"{p}IndexFingerTip",
        f"{p}MiddleFingerKnuckle",
        f"{p}MiddleFingerIntermediateBase",
        f"{p}MiddleFingerIntermediateTip",
        f"{p}MiddleFingerTip",
        f"{p}RingFingerKnuckle",
        f"{p}RingFingerIntermediateBase",
        f"{p}RingFingerIntermediateTip",
        f"{p}RingFingerTip",
        f"{p}LittleFingerKnuckle",
        f"{p}LittleFingerIntermediateBase",
        f"{p}LittleFingerIntermediateTip",
        f"{p}LittleFingerTip",
    )


FINGER_CHAINS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

PALM_BASES = (1, 5, 9, 13, 17)

# The 16 human vectors used by Sharpa's official vision-retargeting YAML.
SHARPA_VECTOR_INDICES = (
    (0, 4),
    (0, 8),
    (0, 12),
    (0, 16),
    (0, 20),
    (0, 2),
    (2, 3),
    (6, 7),
    (10, 11),
    (14, 15),
    (18, 19),
    (3, 4),
    (7, 8),
    (11, 12),
    (15, 16),
    (19, 20),
)

# Hardware SDK order used by Sharpa's official TeleopHand.command_robot().
SHARPA_JOINT_SUFFIXES = (
    "thumb_CMC_FE",
    "thumb_CMC_AA",
    "thumb_MCP_FE",
    "thumb_MCP_AA",
    "thumb_IP",
    "index_MCP_FE",
    "index_MCP_AA",
    "index_PIP",
    "index_DIP",
    "middle_MCP_FE",
    "middle_MCP_AA",
    "middle_PIP",
    "middle_DIP",
    "ring_MCP_FE",
    "ring_MCP_AA",
    "ring_PIP",
    "ring_DIP",
    "pinky_CMC",
    "pinky_MCP_FE",
    "pinky_MCP_AA",
    "pinky_PIP",
    "pinky_DIP",
)
