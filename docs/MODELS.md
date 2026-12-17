# Models

## TabICLv2 (`name: tabicl`)
`pip install tabicl` (BSD-3, open weights; checkpoint downloads from Hugging Face on first use).
Supports `device="mps"` and >10 classes (`support_many_classes=True` by default). We call it with
`n_estimators=1` per view; the `default_ensemble_*` baseline uses its default internal ensemble.
Extra constructor kwargs can be passed in the config, e.g. `{name: tabicl, checkpoint_version: "..."}`.

## TabPFN-3.5 (`name: tabpfn`, `version: V3_5`)
Installed: `tabpfn` 10.5.0, whose `ModelVersion` enum is `V2, V2_5, V2_6, V3, V3_5, V3_5_FAST`
(verified from the installed source). TabPFN-3.5 is the package default; we pin it explicitly via
`TabPFNClassifier.create_default_for_version(ModelVersion.V3_5, ...)`. `V3_5_FAST` is a smaller,
faster variant (useful for cost checks).

**Authorization.** The Hugging Face repo (https://huggingface.co/Prior-Labs/tabpfn_3_5) is not gated;
it only names the license (`tabpfn-3-5-license-v1.0`). Acceptance happens inside the `tabpfn` package
(`tabpfn/browser_auth.py`): before loading 3.5 weights it asks the Prior Labs server whether your
account has accepted that license; if not, it opens a browser to the Prior Labs login page, then caches
a token in `~/.cache/tabpfn/auth_token` (or reads `TABPFN_TOKEN`). **Run `python scripts/smoke.py` once
interactively** so this happens in a terminal you're watching — unattended runs would stall at login.

`n_estimators`: tabpfn 10.x defaults to `"auto"` (scaled with feature count). We pass
`n_estimators=1` for every view (respected as-is); the `default_ensemble` / `rofe_faithful`
baselines leave it at `"auto"`.

Weights license: non-commercial (research, evaluation and internal benchmarking allowed).

## Adding another TFM
Subclass `BaseModel` in `src/tfmens/models.py`, implement `_predict(x_ctx, y_ctx, x_q, seed) ->
(probs, classes_seen)`, and register it in `REGISTRY`. Candidates: Lattice (Nanjing, Dec 2026),
TabFM, Mitra, LimiX-2M, Inpriora.
