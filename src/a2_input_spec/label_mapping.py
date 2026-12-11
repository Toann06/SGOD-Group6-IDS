"""Binary and Multiclass label mapping for SGOD IDS.

STATUS: MOCK / PROPOSED mapping (awaiting official Group B labels and
A1/Mentor decision on Binary vs Multiclass).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Literal, Optional, Sequence, Tuple

import numpy as np


class InvalidLabelError(ValueError):
    """Raised when an unknown, null, or invalid label is encountered."""


TaskMode = Literal["binary", "multiclass"]


@dataclass(frozen=True)
class LabelMapper:
    """Deterministic bidirectional mapper for Binary or Multiclass IDS labels."""

    mode: TaskMode
    label_to_index: Dict[str, int]
    benign_labels: Tuple[str, ...] = ("Benign", "Normal")

    def __post_init__(self) -> None:
        if self.mode not in ("binary", "multiclass"):
            raise ValueError(f"Unsupported task mode '{self.mode}'. Use 'binary' or 'multiclass'.")
        if not self.label_to_index:
            raise ValueError("label_to_index mapping cannot be empty.")
        indices = sorted(set(self.label_to_index.values()))
        if self.mode == "binary":
            if not set(indices).issubset({0, 1}) or 0 not in indices or 1 not in indices:
                raise ValueError(
                    f"Binary mode requires mapped indices {{0, 1}}, got {indices}."
                )
        else:
            expected = list(range(len(indices)))
            if indices != expected:
                raise ValueError(
                    f"Multiclass indices must be contiguous 0..C-1, got {indices}."
                )

    @property
    def num_classes(self) -> int:
        return len(set(self.label_to_index.values()))

    @property
    def index_to_label(self) -> Dict[int, str]:
        if self.mode == "binary":
            return {0: "Normal", 1: "Attack"}
        inv: Dict[int, str] = {}
        for k, v in self.label_to_index.items():
            inv.setdefault(v, k)
        return inv

    @classmethod
    def create_default(
        cls,
        mode: TaskMode = "multiclass",
        known_attack_labels: Optional[Sequence[str]] = None,
        benign_labels: Tuple[str, ...] = ("Benign", "Normal"),
    ) -> "LabelMapper":
        """Build a default mapper (PROPOSED / MOCK based on R01 Table 2 p.19)."""
        attacks = tuple(
            known_attack_labels
            if known_attack_labels is not None
            else (
                "DoS",
                "Spoofing-GAS",
                "Spoofing-RPM",
                "Spoofing-SPEED",
                "Spoofing-STEERING_WHEEL",
            )
        )
        if mode == "binary":
            mapping: Dict[str, int] = {b: 0 for b in benign_labels}
            for atk in attacks:
                mapping[atk] = 1
            mapping["Attack"] = 1
            return cls(mode="binary", label_to_index=mapping, benign_labels=benign_labels)

        # Multiclass: index 0 reserved for Benign/Normal; 1..K for attacks
        mapping = {b: 0 for b in benign_labels}
        idx = 1
        for atk in attacks:
            if atk not in mapping:
                mapping[atk] = idx
                idx += 1
        return cls(mode="multiclass", label_to_index=mapping, benign_labels=benign_labels)

    @classmethod
    def for_hcrl(
        cls,
        mode: TaskMode = "binary",
    ) -> "LabelMapper":
        """Build an HCRL Car-Hacking mapper strictly faithful to B1/B2 contracts.

        NOTE: DEC-003 (Binary vs Multiclass) is PENDING mentor approval.
        This helper NEVER merges classes or converts Binary <-> Multiclass automatically.
        - binary     : B1/B2 `label` (0=normal, 1=attack; also accepts 'R'/'T' or 'normal').
        - multiclass : B1/B2 `attack_type` exact tokens: normal=0, dos=1, fuzzy=2, gear=3, rpm=4.
        """
        if mode == "binary":
            mapping: Dict[str, int] = {
                "0": 0,
                "R": 0,
                "r": 0,
                "normal": 0,
                "Normal": 0,
                "Benign": 0,
                "1": 1,
                "T": 1,
                "t": 1,
                "attack": 1,
                "Attack": 1,
            }
            return cls(
                mode="binary",
                label_to_index=mapping,
                benign_labels=("normal", "Normal", "Benign"),
            )

        if mode == "multiclass":
            mapping = {
                "normal": 0,
                "dos": 1,
                "fuzzy": 2,
                "gear": 3,
                "rpm": 4,
            }
            return cls(
                mode="multiclass",
                label_to_index=mapping,
                benign_labels=("normal",),
            )

        raise ValueError(f"Unsupported task mode '{mode}'. Use 'binary' or 'multiclass'.")

    def transform(self, raw_labels: Iterable[object]) -> np.ndarray:
        """Convert raw string (or already-mapped int) labels into int64 class indices."""
        out = []
        valid_int_set = set(self.label_to_index.values())
        for val in raw_labels:
            if val is None or (isinstance(val, float) and np.isnan(val)):
                raise InvalidLabelError("Encountered missing/NaN label.")
            key = str(val).strip()
            if key in self.label_to_index:
                out.append(self.label_to_index[key])
            elif isinstance(val, (int, np.integer)) and int(val) in valid_int_set:
                out.append(int(val))
            else:
                raise InvalidLabelError(
                    f"Invalid label '{val}' for mode='{self.mode}'. "
                    f"Allowed labels: {sorted(self.label_to_index.keys())}"
                )
        if not out:
            raise InvalidLabelError("Label sequence is empty.")
        return np.asarray(out, dtype=np.int64)

    def inverse_transform(self, indices: Iterable[int]) -> Tuple[str, ...]:
        """Convert class indices back to human-readable class names."""
        inv = self.index_to_label
        result = []
        for idx in indices:
            int_idx = int(idx)
            if int_idx not in inv:
                raise InvalidLabelError(
                    f"Unknown class index {int_idx}. Valid indices: {sorted(inv.keys())}"
                )
            result.append(inv[int_idx])
        return tuple(result)
