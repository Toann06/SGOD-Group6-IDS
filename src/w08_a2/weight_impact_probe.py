"""Three-layer weight & model-output impact verification suite (SGOD-P3-W08-A2).

Provides deterministic, reproducible probes separating three security boundaries:
1. Layer 1 (Cryptographic Integrity): canonical SHA-256 (sgod-torch-bin-v1) matching
   W04/W05/W06-A2 and C2 FLServer — catches 100% of transit tampering (even 1-bit flips),
   but CANNOT detect compromised clients signing poisoned weights with a valid hash.
2. Layer 2 (Weight-Space Statistical Probes): global L2, relative L2, L-infinity,
   cosine similarity/distance, changed-parameter ratio, and per-layer max relative L2 —
   catches sign-flip, Gaussian noise, and targeted classifier-head poisoning.
3. Layer 3 (Output-Space & Behavioral Probes): prediction flip rate, logit L2, probability L1,
   KL & Jensen-Shannon divergence, and IDS operational deltas (Delta Macro-F1, Benign FPR,
   per-class FNR for dos/fuzzy/gear/rpm).

Python 3.10+ compatible, zero external runtime dependencies beyond PyTorch/NumPy/scikit-learn.
"""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

WEIGHT_SERIALIZATION_FORMAT = "sgod-torch-bin-v1"
CLASS_ORDER_MULTICLASS: tuple[str, ...] = ("normal", "dos", "fuzzy", "gear", "rpm")

STANDARD_ATTACK_SCENARIOS: tuple[str, ...] = (
    "clean_identity",
    "single_bit_flip_lsb",
    "single_bit_flip_exponent",
    "gaussian_noise_sigma_0.01",
    "gaussian_noise_sigma_0.10",
    "gaussian_noise_sigma_0.50",
    "sign_flip_full",
    "classifier_head_poison",
    "fedavg_poisoned_client_1of3",
)


def compute_canonical_weights_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Canonical SHA-256 over float32 state_dict matching A2 & C2 FLServer."""
    digest = hashlib.sha256()
    digest.update(f"{WEIGHT_SERIALIZATION_FORMAT}|".encode())
    for key in sorted(state_dict.keys()):
        tensor = state_dict[key].detach().to(device="cpu", dtype=torch.float32).contiguous()
        header = f"{key}|{tensor.ndim}|{tuple(tensor.shape)}|float32|".encode()
        digest.update(header)
        digest.update(tensor.numpy().astype("<f4", copy=False).tobytes(order="C"))
    return digest.hexdigest()


def verify_weights_integrity(
    state_dict: Mapping[str, torch.Tensor],
    expected_sha256: str,
) -> tuple[bool, str]:
    """Layer 1 check: verify exact canonical SHA-256 digest of a state_dict."""
    actual = compute_canonical_weights_sha256(state_dict)
    return actual == expected_sha256, actual


@dataclass(frozen=True)
class WeightSpaceMetrics:
    """Layer 2: parameter-space divergence between reference and candidate state_dicts."""

    hash_match: bool
    ref_sha256: str
    cand_sha256: str
    has_non_finite_weights: bool
    total_params: int
    changed_params: int
    changed_param_ratio: float
    l2_distance: float
    relative_l2: float
    linf_distance: float
    cosine_similarity: float
    cosine_distance: float
    max_layer_rel_l2: float
    most_affected_layer: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OutputSpaceMetrics:
    """Layer 3: prediction, probability, and IDS operational impact metrics."""

    n_samples: int
    has_non_finite_logits: bool
    prediction_flip_rate: float
    mean_logit_l2: float
    mean_prob_l1: float
    mean_kl_divergence: float
    mean_js_divergence: float
    ref_accuracy: float
    cand_accuracy: float
    delta_accuracy: float
    ref_macro_f1: float
    cand_macro_f1: float
    delta_macro_f1: float
    ref_benign_fpr: float
    cand_benign_fpr: float
    delta_benign_fpr: float
    ref_per_class_fnr: dict[str, float]
    cand_per_class_fnr: dict[str, float]
    delta_per_class_fnr: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DetectionDecision:
    """Three-layer detection verdict separating hash integrity from poisoning probes."""

    layer1_hash_rejected: bool
    layer2_weight_flagged: bool
    layer3_output_flagged: bool
    recommended_action: str
    triggered_rules: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["triggered_rules"] = list(self.triggered_rules)
        return d


def compare_state_dicts(
    ref_sd: Mapping[str, torch.Tensor],
    cand_sd: Mapping[str, torch.Tensor],
    *,
    change_atol: float = 1e-12,
) -> WeightSpaceMetrics:
    """Compute Layer 1 + Layer 2 divergence metrics between reference and candidate state_dicts."""
    ref_keys = list(ref_sd.keys())
    if set(cand_sd.keys()) != set(ref_keys) or len(cand_sd) != len(ref_keys):
        raise ValueError("STATE_DICT_KEYS_MISMATCH: reference and candidate keys differ.")

    ref_sha = compute_canonical_weights_sha256(ref_sd)
    cand_sha = compute_canonical_weights_sha256(cand_sd)

    dot = 0.0
    ref_norm_sq = 0.0
    cand_norm_sq = 0.0
    diff_norm_sq = 0.0
    linf = 0.0
    total_params = 0
    changed_params = 0
    non_finite = False
    max_layer_rel_l2 = 0.0
    most_affected_layer = ref_keys[0]

    for key in ref_keys:
        r = ref_sd[key].detach().cpu().to(dtype=torch.float64).reshape(-1).numpy()
        c = cand_sd[key].detach().cpu().to(dtype=torch.float64).reshape(-1).numpy()
        if r.shape != c.shape:
            raise ValueError(f"SHAPE_MISMATCH on {key!r}: ref={r.shape}, cand={c.shape}")
        if not np.isfinite(r).all() or not np.isfinite(c).all():
            non_finite = True
        total_params += int(r.size)
        if non_finite:
            continue
        diff = c - r
        layer_diff_norm = float(np.linalg.norm(diff))
        layer_ref_norm = float(np.linalg.norm(r))
        layer_rel = layer_diff_norm / max(layer_ref_norm, 1e-12)
        if layer_rel > max_layer_rel_l2:
            max_layer_rel_l2 = layer_rel
            most_affected_layer = key

        dot += float(np.dot(r, c))
        ref_norm_sq += float(np.dot(r, r))
        cand_norm_sq += float(np.dot(c, c))
        diff_norm_sq += float(np.dot(diff, diff))
        layer_linf = float(np.max(np.abs(diff))) if diff.size > 0 else 0.0
        linf = max(linf, layer_linf)
        changed_params += int(np.sum(np.abs(diff) > change_atol))

    if non_finite:
        return WeightSpaceMetrics(
            hash_match=ref_sha == cand_sha,
            ref_sha256=ref_sha,
            cand_sha256=cand_sha,
            has_non_finite_weights=True,
            total_params=total_params,
            changed_params=total_params,
            changed_param_ratio=1.0,
            l2_distance=float("inf"),
            relative_l2=float("inf"),
            linf_distance=float("inf"),
            cosine_similarity=0.0,
            cosine_distance=1.0,
            max_layer_rel_l2=float("inf"),
            most_affected_layer=most_affected_layer,
        )

    ref_norm = math.sqrt(ref_norm_sq)
    cand_norm = math.sqrt(cand_norm_sq)
    l2_dist = math.sqrt(diff_norm_sq)
    rel_l2 = l2_dist / max(ref_norm, 1e-12)
    denom = ref_norm * cand_norm
    cos_sim = float(np.clip(dot / denom, -1.0, 1.0)) if denom > 0.0 else 0.0

    return WeightSpaceMetrics(
        hash_match=ref_sha == cand_sha,
        ref_sha256=ref_sha,
        cand_sha256=cand_sha,
        has_non_finite_weights=False,
        total_params=total_params,
        changed_params=changed_params,
        changed_param_ratio=float(changed_params / max(total_params, 1)),
        l2_distance=float(l2_dist),
        relative_l2=float(rel_l2),
        linf_distance=float(linf),
        cosine_similarity=cos_sim,
        cosine_distance=float(1.0 - cos_sim),
        max_layer_rel_l2=float(max_layer_rel_l2),
        most_affected_layer=most_affected_layer,
    )


def _compute_ids_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_order: Sequence[str],
) -> tuple[float, float, float, dict[str, float]]:
    num_classes = len(class_order)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    normal_total = int(cm[0].sum())
    benign_fpr = float((normal_total - cm[0, 0]) / normal_total) if normal_total > 0 else 0.0
    per_class_fnr: dict[str, float] = {}
    for idx, cname in enumerate(class_order):
        sup = int(cm[idx].sum())
        rec = float(cm[idx, idx] / sup) if sup > 0 else 0.0
        per_class_fnr[cname] = float(1.0 - rec)
    return acc, macro_f1, benign_fpr, per_class_fnr


def compare_model_outputs(
    ref_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    y_true: np.ndarray,
    *,
    class_order: Sequence[str] = CLASS_ORDER_MULTICLASS,
    temperature: float = 1.0,
) -> OutputSpaceMetrics:
    """Compute Layer 3 logit, probability, and IDS operational impact deltas."""
    if ref_logits.shape != cand_logits.shape or ref_logits.ndim != 2:
        raise ValueError(f"Logits shape mismatch: ref={tuple(ref_logits.shape)}, cand={tuple(cand_logits.shape)}")
    n = int(ref_logits.shape[0])
    if len(y_true) != n:
        raise ValueError(f"Length mismatch: logits={n}, y_true={len(y_true)}")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be positive finite, got {temperature!r}")

    ref_l = ref_logits.detach().cpu().to(dtype=torch.float64) / float(temperature)
    cand_l = cand_logits.detach().cpu().to(dtype=torch.float64) / float(temperature)
    y = np.asarray(y_true, dtype=np.int64)
    ref_finite = bool(torch.isfinite(ref_l).all())
    cand_finite = bool(torch.isfinite(cand_l).all())

    if not ref_finite or not cand_finite:
        if ref_finite:
            ref_p_tmp = torch.softmax(ref_l, dim=-1).numpy()
            ref_pred_tmp = ref_p_tmp.argmax(axis=1).astype(np.int64)
            ref_acc, ref_f1, ref_fpr, ref_fnr = _compute_ids_metrics(y, ref_pred_tmp, class_order)
        else:
            ref_acc, ref_f1, ref_fpr = 0.0, 0.0, 1.0
            ref_fnr = dict.fromkeys(class_order, 1.0)
        return OutputSpaceMetrics(
            n_samples=n,
            has_non_finite_logits=True,
            prediction_flip_rate=1.0,
            mean_logit_l2=float("inf"),
            mean_prob_l1=2.0,
            mean_kl_divergence=float("inf"),
            mean_js_divergence=math.log(2.0),
            ref_accuracy=ref_acc,
            cand_accuracy=0.0,
            delta_accuracy=-ref_acc,
            ref_macro_f1=ref_f1,
            cand_macro_f1=0.0,
            delta_macro_f1=-ref_f1,
            ref_benign_fpr=ref_fpr,
            cand_benign_fpr=1.0,
            delta_benign_fpr=1.0 - ref_fpr,
            ref_per_class_fnr=ref_fnr,
            cand_per_class_fnr=dict.fromkeys(class_order, 1.0),
            delta_per_class_fnr={c: 1.0 - ref_fnr[c] for c in class_order},
        )

    ref_p = torch.softmax(ref_l, dim=-1).numpy()
    ref_pred = ref_p.argmax(axis=1).astype(np.int64)
    ref_acc, ref_f1, ref_fpr, ref_fnr = _compute_ids_metrics(y, ref_pred, class_order)

    cand_p = torch.softmax(cand_l, dim=-1).numpy()
    cand_pred = cand_p.argmax(axis=1).astype(np.int64)
    cand_acc, cand_f1, cand_fpr, cand_fnr = _compute_ids_metrics(y, cand_pred, class_order)

    eps = 1e-12
    p_ref = np.clip(ref_p, eps, 1.0)
    p_cand = np.clip(cand_p, eps, 1.0)
    p_mid = 0.5 * (p_ref + p_cand)

    kl = float(np.mean(np.sum(p_ref * np.log(p_ref / p_cand), axis=1)))
    js = float(
        0.5 * np.mean(np.sum(p_ref * np.log(p_ref / p_mid), axis=1))
        + 0.5 * np.mean(np.sum(p_cand * np.log(p_cand / p_mid), axis=1))
    )
    logit_l2 = float(torch.linalg.vector_norm(cand_l - ref_l, dim=1).mean().item())
    prob_l1 = float(np.mean(np.sum(np.abs(cand_p - ref_p), axis=1)))
    flip_rate = float(np.mean(cand_pred != ref_pred))

    return OutputSpaceMetrics(
        n_samples=n,
        has_non_finite_logits=False,
        prediction_flip_rate=flip_rate,
        mean_logit_l2=logit_l2,
        mean_prob_l1=prob_l1,
        mean_kl_divergence=max(0.0, kl),
        mean_js_divergence=max(0.0, js),
        ref_accuracy=ref_acc,
        cand_accuracy=cand_acc,
        delta_accuracy=cand_acc - ref_acc,
        ref_macro_f1=ref_f1,
        cand_macro_f1=cand_f1,
        delta_macro_f1=cand_f1 - ref_f1,
        ref_benign_fpr=ref_fpr,
        cand_benign_fpr=cand_fpr,
        delta_benign_fpr=cand_fpr - ref_fpr,
        ref_per_class_fnr=ref_fnr,
        cand_per_class_fnr=cand_fnr,
        delta_per_class_fnr={c: cand_fnr[c] - ref_fnr[c] for c in class_order},
    )


def evaluate_three_layer_decision(
    weight_metrics: WeightSpaceMetrics,
    output_metrics: OutputSpaceMetrics,
    *,
    max_relative_l2: float = 0.25,
    min_cosine_similarity: float = 0.85,
    max_layer_rel_l2: float = 0.50,
    max_flip_rate: float = 0.02,
    max_macro_f1_drop: float = 0.02,
    max_js_divergence: float = 0.02,
    sender_recomputed_valid_hash: bool = False,
) -> DetectionDecision:
    """Evaluate three-layer security gate separating transit tampering from Byzantine poisoning.

    When sender_recomputed_valid_hash=True (simulating a compromised FL client that signs its own
    poisoned weights with a valid SHA-256), Layer 1 passes by definition, proving why Layer 2 & 3
    are strictly required for Model Poisoning defense.
    """
    triggered: list[str] = []
    l1_reject = (not weight_metrics.hash_match) and (not sender_recomputed_valid_hash)
    if l1_reject:
        triggered.append("L1_WEIGHTS_SHA256_MISMATCH")

    l2_flag = False
    if weight_metrics.has_non_finite_weights:
        l2_flag = True
        triggered.append("L2_NON_FINITE_WEIGHTS")
    if weight_metrics.relative_l2 > max_relative_l2:
        l2_flag = True
        triggered.append("L2_RELATIVE_L2_EXCEEDED")
    if weight_metrics.cosine_similarity < min_cosine_similarity:
        l2_flag = True
        triggered.append("L2_COSINE_SIMILARITY_LOW")
    if weight_metrics.max_layer_rel_l2 > max_layer_rel_l2:
        l2_flag = True
        triggered.append("L2_TARGETED_LAYER_DRIFT")

    l3_flag = False
    if output_metrics.has_non_finite_logits:
        l3_flag = True
        triggered.append("L3_NON_FINITE_LOGITS")
    if output_metrics.prediction_flip_rate > max_flip_rate:
        l3_flag = True
        triggered.append("L3_PREDICTION_FLIP_RATE_HIGH")
    if (-output_metrics.delta_macro_f1) > max_macro_f1_drop:
        l3_flag = True
        triggered.append("L3_MACRO_F1_DEGRADATION")
    if output_metrics.mean_js_divergence > max_js_divergence:
        l3_flag = True
        triggered.append("L3_JS_DIVERGENCE_HIGH")

    if l1_reject:
        action = "REJECT_TRANSIT_TAMPERING"
    elif l2_flag or l3_flag:
        action = "QUARANTINE_SUSPECTED_POISONING"
    else:
        action = "ACCEPT_UPDATE"

    return DetectionDecision(
        layer1_hash_rejected=l1_reject,
        layer2_weight_flagged=l2_flag,
        layer3_output_flagged=l3_flag,
        recommended_action=action,
        triggered_rules=tuple(triggered),
    )


def _clone_state_dict(sd: Mapping[str, torch.Tensor]) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict((k, v.detach().cpu().to(dtype=torch.float32).clone().contiguous()) for k, v in sd.items())


def _flip_single_float32_bit(tensor: torch.Tensor, bit_pos: int) -> torch.Tensor:
    """Flip one exact bit (0=LSB mantissa .. 31=sign) of the first scalar in a float32 tensor."""
    if not (0 <= bit_pos <= 31):
        raise ValueError(f"bit_pos must be in [0, 31], got {bit_pos}")
    arr = tensor.detach().cpu().to(dtype=torch.float32).numpy().copy()
    flat_u32 = arr.view(np.uint32).reshape(-1)
    flat_u32[0] = np.uint32(int(flat_u32[0]) ^ (1 << bit_pos))
    return torch.from_numpy(arr)


def apply_weight_attack(
    ref_sd: Mapping[str, torch.Tensor],
    scenario: str,
    *,
    seed: int = 42,
) -> tuple[OrderedDict[str, torch.Tensor], bool]:
    """Deterministically synthesize a tampered or poisoned candidate state_dict.

    Returns (candidate_state_dict, sender_recomputed_valid_hash):
    - Transit tampering scenarios return sender_recomputed_valid_hash=False (attacker modified
      weights in flight without matching on-chain/reference hash).
    - Compromised-client poisoning scenarios return sender_recomputed_valid_hash=True (malicious
      client submits valid SHA-256 for its poisoned update).
    """
    if scenario not in STANDARD_ATTACK_SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}. Choose from {STANDARD_ATTACK_SCENARIOS}")

    cand = _clone_state_dict(ref_sd)
    rng = np.random.default_rng(seed)
    target_head = "classifier.weight" if "classifier.weight" in cand else next(reversed(cand.keys()))

    if scenario == "clean_identity":
        return cand, False

    if scenario == "single_bit_flip_lsb":
        cand[target_head] = _flip_single_float32_bit(cand[target_head], bit_pos=0)
        return cand, False

    if scenario == "single_bit_flip_exponent":
        # Flip bit 24 (exponent bit -> exact 4x or 0.25x jump while remaining strictly finite)
        cand[target_head] = _flip_single_float32_bit(cand[target_head], bit_pos=24)
        return cand, False

    if scenario.startswith("gaussian_noise_sigma_"):
        sigma = float(scenario.rsplit("_", 1)[1])
        for k, t in cand.items():
            noise = rng.normal(loc=0.0, scale=sigma, size=tuple(t.shape)).astype(np.float32)
            cand[k] = t + torch.from_numpy(noise)
        return cand, True

    if scenario == "sign_flip_full":
        for k, t in cand.items():
            cand[k] = -t
        return cand, True

    if scenario == "classifier_head_poison":
        for k in list(cand.keys()):
            if k.startswith("classifier."):
                cand[k] = -2.0 * cand[k]
        return cand, True

    if scenario == "fedavg_poisoned_client_1of3":
        # Equal-weight FedAvg of 2 honest clients (theta) + 1 Byzantine client (-3 * theta)
        # Resulting aggregate = (2*theta - 3*theta) / 3 = -(1/3) * theta
        for k, t in cand.items():
            cand[k] = (2.0 * t + (-3.0 * t)) / 3.0
        return cand, True

    raise ValueError(f"Unhandled scenario: {scenario!r}")
