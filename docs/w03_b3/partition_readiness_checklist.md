# FL partition readiness checklist

| Gate | W03 status | Owner/decision |
|---|---|---|
| Tensor and batch consistency | Review script validates C2 export | B3/C2 |
| Full normalized dataset, not the 18-row smoke sample | Pending | B2/C1 |
| Purged temporal train/val/test split and source-line manifest | Pending | B2, DEC-008 |
| Shared-tail handling | Pending; W02 sample used proposed exclude | DEC-002, A2/A3/Mentor |
| Binary vs multiclass label target | Pending; preserve both mappings | DEC-003, A2/A3 |
| FL client definition and IID/Non-IID scenario | Pending; source file is not an official client | DEC-004, A2/A3/Mentor |
| Feature profile and normalization contract | `hcrl_frame_18` proposed; train-only/federated scaling unresolved | A2/B2 |
| Per-client non-overlap and distribution audit | Pending until partition exists | B1/B2/B3 |

No client partition may overlap global test data. No oversampling occurs before global split. Temporal state must reset at source/split boundaries. Client manifests must include seed, approved config version, source-line identity hash, class/type/provenance counts, and train/val/test counts.
