# ATHENA Phase 4 — Architecture Specification

- **Master Specification**: [`PHASE4_MASTER_BLUEPRINT.md`](PHASE4_MASTER_BLUEPRINT.md)
- **Governance Engine**: `packages/athena_registry/` (`evaluate_workstream_gates` + `evaluate_capability_gates`)

---

## 1. Six-Origin Immutable Provenance Contract (`athena_contracts.ProvenanceOrigin`)

Every datum, feature, parameter, trajectory, and API response carries exactly one of six origins:
1. `OBSERVED_EXTERNAL`
2. `DERIVED_FROM_OBSERVED`
3. `PRIOR_HEURISTIC`
4. `INFERRED_MECHANISTIC`
5. `SIMULATED_MECHANISTIC`
6. `SIMULATOR_TRAINED`

## 2. Dual-Layer Governance Topology

1. **Phase 3 Workstream Gate Layer (Preserved Unchanged)**:
   - `evaluate_workstream_gates()` and `require_ws1_to_ws4_gates()` govern `WS1`–`WS4` $\to$ `WS5` (`H5.1`), returning HTTP `423` on `/api/v1/intelligence/synthesize` whenever any workstream is unpassed.
2. **Phase 4 Capability Gate Layer (`configs/capabilities/*.yaml`)**:
   - Declarative `CapabilityGateSpec` entries evaluated live against hypothesis statuses, workstream gates, and on-disk evidence artifacts via `evaluate_capability_gates()` and `require_capability(capability_id)`.
   - **Anti-spoofing invariant**: Declaring `declared_status: ACTIVE` in YAML is rejected and downgraded automatically whenever any `required_hypotheses`, `required_workstreams`, or `evidence_artifacts` check fails.
   - Exposed via `GET /api/v1/capabilities`.

## 3. Package Boundaries & New Modules

- **Core Governance**: `athena_contracts`, `athena_registry`, `configs/capabilities/`, `configs/hypotheses/`
- **Shared Biological Semantics (Phase 4.1)**: `packages/athena_biology/` (canonical nuclear taxonomy, tissue compartment enum, physical-vs-pixel unit guard)
- **Biological Intelligence**: `athena_vision` (`WS-BIO`), `athena_longitudinal` (`WS-LONG`), `athena_omics` & `athena_knowledge` (`WS-MOL`)
- **Patient State & Modelling**: `athena_twin` (`WS-TWIN` probabilistic $p(z_t, \theta \mid E_{1:t})$), `athena_simulation` (reduced ODE library), `athena_multimodal`, `athena_transport` (`WS-VALID`)
- **Causal, Policy & Intelligence (Downstream Phases 5–6)**: `athena_causal`, `athena_rl`, `athena_intelligence`, future `athena_orchestration`
- **Service & Observatory Surfaces**: `apps/api/athena_api/main.py`, `apps/web/`
