# SNN step-contract mapping: cortex-hybrid `src/snn` ↔ hybrid-fusion

- **Status:** Accepted (2026-10-26)
- **Tracking:** Linear
  [RM-2360](https://linear.app/rpd-34/issue/RM-2360/snn-keep-cortex-hybrids-snn-step-contract-in-sync-with-hybrid-fusions).
  Decision context: [RM-2205](https://linear.app/rpd-34/issue/RM-2205)
  (hybrid-fusion became an owner), [RM-2206](https://linear.app/rpd-34/issue/RM-2206)
  (cortex-hybrid **keeps** its SNN code — that crate is meant to handle both
  ANN and SNN; the removal plan, PRs #137 and #141, was closed unmerged).
- **Twin document:** hybrid-fusion
  [`docs/adr/0002-snn-step-contract-parity.md`](https://github.com/rmems/hybrid-fusion/blob/main/docs/adr/0002-snn-step-contract-parity.md)
  ("ADR 0002"). The two documents change together: edit both in the same PR
  series, or record a new intentional difference in both.

## Direction

Each crate keeps its own traits — cortex-hybrid does not implement or depend
on hybrid-fusion's contract, and hybrid-fusion does not depend on
cortex-hybrid's. The dependency direction forbids it (an orchestrator may
consume a backend, never the reverse), and the two contracts serve different
callers:

- **cortex-hybrid `src/snn`** is the ANN+SNN reference path inside one crate:
  `SpikingMoeRouter` composes the concrete `MoeRouter` and returns a
  `MoeOutput` (a scaled hidden state sized by `EMBEDDING_DIM`).
- **hybrid-fusion's contract** is the orchestrator's pluggable boundary:
  generic over any `ExpertRouter` + `SpikingNetwork`, with capability
  negotiation, plan-port metadata, telemetry, and its own error vocabulary.

Drift between the two is prevented mechanically, not by prose: the mapping
below is the record, and hybrid-fusion's
`smoke/cortex-neuromod/tests/snn_contract_parity.rs` (CI: the smoke package
runs in both of hybrid-fusion's CI jobs) drives the **same seeded inputs**
through both trait sets. The tests assert shared behavior and the intentional
differences exercised by that harness. **Scope of the gate:** the smoke
package uses the published cortex-hybrid 0.2 series and neuromod 0.7. Its
results apply to that dependency set. A change to a shared contract must
ship with a mapping-doc update, extended parity tests, and a dependency update
that exercises the changed behavior in the same PR series.

## Mapping

| cortex-hybrid | hybrid-fusion | Mapping |
|---|---|---|
| `SnnBackend::channels()` | `SpikingNetwork::num_channels()` | stimulus width |
| — (implied: one neuron per channel; `NeuromodNetwork` enforces one LIF per channel) | `SpikingNetwork::num_neurons()` | output population; a **separate axis** in hybrid-fusion |
| `SnnBackend::step(&[f32])` | `SpikingNetwork::step(&[f32], &NeuroModulators)` | modulators are adapter state here (`NeuromodNetwork.modulators`, `neuromod::NeuroModulators::default()`), an explicit per-call argument there (mapped per-field: `aux_dopamine` folded into `dopamine` clamped to `[0, 1]`, `cortisol → norepinephrine`, `acetylcholine` direct, `tempo` dropped, `serotonin` pinned to `0.0`) |
| `SnnBackend::step_frozen` (required; a backend without a frozen path may delegate to `step` and report `frozen_evaluation = false`) | `SpikingNetwork::step_frozen` (default **fails closed**; overriders must advertise the `frozen_evaluation` feature, and `SpikingExpertRouter::forward_frozen` gates on it) | same held-out contract, different enforcement |
| `SnnBackend::reset()` (infallible) | `SpikingNetwork::reset() -> Result<()>` (default: unsupported error) | see reset semantics below |
| `SnnCapabilities { backend_name, frozen_evaluation, plasticity, caller_rng, neuromodulation }` | `BackendCapabilities::snn(..)` + `RequiredFeature` strings `step`, `frozen_evaluation`, `plasticity`, `caller_rng`, `neuromodulation` | two vocabularies for the same facts; both adapters report identical values |
| `SnnStepOutput { spikes: Vec<usize> }` | `Vec<usize>` fired IDs | same index space (`0..` output population) |
| `SnnEncoder::encode(&ann_signal, channels)`, `reset()` | `SpikeEncoder::encode`, `reset()`, plus `encoding()` (`SpikeEncoding` plan-port metadata) | identical semantics; hybrid-fusion adds declared metadata |
| `SnnDecoder::decode(&SnnStepOutput, channels) -> Result<Vec<f32>>`, capped at `MAX_SNN_CHANNELS` | `SpikeDecoder::decode(&[usize], num_neurons) -> Result<Vec<f32>>`, plus `decoding()` metadata | both fallible; sized by channel count vs output population |
| `RateEncoder { gain }` | `RateEncoder { gain }` | identical tiling semantics |
| `SpikeCountDecoder` | `SpikeCountDecoder` | counts per channel / per neuron; out-of-range IDs silently dropped vs rejected (see below) |
| `SpikingMoeRouter<B, E, D>` over the concrete `MoeRouter` | `SpikingExpertRouter<R, S, E, D>` over any `ExpertRouter` | same pipeline: gate scores → encode → step → decode → additive spike boost → top-k |
| `DEFAULT_SPIKE_BOOST = 1.0`, `with_spike_boost` (finite, ≥ 0) | identical | shared routing constant and validation |
| `MoeOutput { expert_weights, selected_experts, hidden: Vec<f32> }` | `SpikingRouteOutput { route, fired_neurons, num_neurons, hidden_gain: f32 }` | same boosted softmax weights and selection; scaled hidden state here, scalar gain there (plus entropy and fired IDs there) |
| `NeuromodNetwork` (`new(num_lif, num_izh, num_channels)`, `from_network`, `with_seed`) | `NeuromodSnn` (`with_seed(channels, neurons, seed)`, `identity_wired(channels, seed)`, `reseed`) | cortex-hybrid wraps `neuromod` 0.8 and hybrid-fusion wraps 0.7. Callers of `NeuromodNetwork::from_network` need a 0.8 `SpikingNetwork`. |
| `AxonEncoder` (`axon-encoder` feature) | — | cortex-hybrid-only; no counterpart, out of parity scope |
| `CortexError::{SnnBackend, SnnChannelMismatch, SnnNan, SnnInvalidStimulus, SnnSpikeOutOfRange, SnnDuplicateSpike, InputLengthMismatch, SnnReadoutLength, SnnInvalidReadout}` | `HybridError::{SnnStep, ConfigMismatch, NonFinite, SnnSpikeOutOfRange, SnnDuplicateSpike, InputLengthMismatch, SnnInvalidReadout}` | same failure conditions except the ±Inf stimulus policy (item 6); both hosts reject NaN before the tick and validate spikes/readouts after it. `neuromod::StepError` mapping: here `InputLenMismatch` → `InputLengthMismatch` and `NonFiniteStimulus` → `SnnInvalidStimulus`, the rest stay `SnnBackend` (RM-2364); hybrid-fusion maps `InputLenMismatch` → `InputLengthMismatch` and every other variant, `NonFiniteStimulus` included, to `SnnStep` |

## Intentional differences

The parity tests assert differences observable through both crates' public
APIs within the harness's dependency set. For item 5, the parity tests cover
this crate's public rejection and hybrid-fusion's in-crate tests cover its
private rejection path. Item 7 describes a neuromod 0.8 behavior outside the
current harness's coverage.

1. **Width axes.** Here `channels()` is the whole width contract — the
   adapter requires **one LIF neuron per channel**
   (`NeuromodNetwork::new(8, 1, 4)` is an `InvalidConfig` error) because
   `neuromod` reports LIF spikes only. hybrid-fusion separates stimulus width
   from output population (`NeuromodSnn::with_seed(4, 8, ..)` is fine), and
   its `identity_wired` is the one-neuron-per-channel special case.
2. **Decoder sizing.** `SnnDecoder` is fallible and sized by the channel
   count (capped at `MAX_SNN_CHANNELS`), and `SpikeCountDecoder` silently
   drops out-of-range IDs; `SpikingMoeRouter` validates the spike list
   before decoding, so a compliant flow never reaches the decoder with a bad
   ID. hybrid-fusion's decoder is sized by `num_neurons` and **rejects**
   out-of-range fired IDs. Both *hosts* reject out-of-range and duplicate
   fired IDs with equivalent typed errors; only standalone-decoder behavior
   differs.
3. **Reset and replay.** `NeuromodNetwork::reset` rewinds the replay RNG to
   its seed and keeps learned weights (neuromod's reset does not touch them);
   replay after `reset` is exact for frozen-only stepping.
   `NeuromodSnn::reset` restores construction-time weights/thresholds and
   does **not** reseed — its replay recipe is `reset(); reseed(seed)`.
4. **Output shape.** `SpikingMoeRouter` returns the scaled hidden state
   (`embedding × spiking_mass`). `SpikingExpertRouter` returns the scalar
   `hidden_gain` in `[0, 1]` and the caller scales. Both compute the identical
   bounded gain (selected softmax mass weighted by activity normalized to the
   tick's peak; silent tick falls back to the dense selected mass).
5. **Adapter boundary.** `NeuromodNetwork::from_network` is public, which is
   where the never-spiking-neuron rejection (#91) is observable here — and
   what the parity tests assert. hybrid-fusion's equivalent is `pub(crate)`
   (no `neuromod` type may cross its public API) and its public constructors
   always seed strictly positive weights, so its rejection path and its
   64 MiB matrix budget are covered by that crate's in-crate tests, not by
   the cross-crate gate. Its adapter maps `neuromod::StepError`
   exhaustively (`InputLenMismatch` → `InputLengthMismatch`, every other
   variant → `SnnStep`); this crate's adapter maps the two structural
   cases (`InputLenMismatch` → `InputLengthMismatch`, `NonFiniteStimulus`
   → `SnnInvalidStimulus`) and keeps the rest in `SnnBackend` (RM-2364).

6. **±Inf stimulus policy.** `SpikingMoeRouter::forward` / `forward_frozen`
   reject a ±Inf gate score, or a ±Inf encoded stimulus sample, with
   `SnnInvalidStimulus` **before** the encoder or backend runs; NaN keeps
   `NanRoutingScore` / `SnnNan` (RM-2364, #155). `SpikingExpertRouter`
   ranks ±Inf gate logits — its finite-value policy rejects only NaN
   pre-tick — and passes the encoded ±Inf stimulus to the backend, whose
   own preflight rejects it (`neuromod::StepError::NonFiniteStimulus`
   mapped to a `HybridError` variant) after the encoder has advanced. Both
   hosts fail closed on ±Inf; they differ in the rejecting layer (router
   preflight here, backend preflight there), in the error variant, and in
   whether the encoder consumes a tick. The parity tests assert all three.

7. **Frozen refractory timing.** With neuromod 0.8, cortex-hybrid advances
   the LIF refractory countdown during frozen evaluation while preserving
   learning state. For example, a neuron with `refractory_steps = 1` skips
   the next frozen tick after it spikes. hybrid-fusion's `NeuromodSnn` uses
   neuromod 0.7, which has no refractory hold. A configured hold can change
   per-tick spike counts and routing boosts. The default period is zero.
   The pinned smoke harness uses cortex-hybrid 0.2 and neuromod 0.7, so it
   cannot exercise the 0.8 behavior. The cortex-hybrid regression
   `neuromod_adapter_frozen_ticks_advance_refractory_state` covers it locally.

## Fix parity (#91–#93)

All four fixes exist on **both** sides; the parity tests keep it that way:

| Fix | cortex-hybrid | hybrid-fusion |
|---|---|---|
| #91 never-spiking channel rejection + drivable identity wiring | `NeuromodNetwork::checked` / `new` (PR #131) | `NeuromodSnn::from_network` (`pub(crate)`) + seeded constructors (PR #65) |
| #92 real frozen step + truthful `caller_rng` | `step_frozen_with_rng`, `with_seed`/`set_seed`, `caller_rng` reflects the installed seed (PR #131) | `step_frozen_with_rng`, always-owned seeded RNG, `frozen_evaluation` + `caller_rng` features (PR #65) |
| #92-style held-out never runs the learning path | trait contract: backends without a frozen path may delegate | trait default fails closed + host capability gate |
| #93 additive spike boost on gate logits (`gate + spike_boost × activity`, saturating at `f32::MAX`, `±Inf` gates keep their value — though RM-2364 now rejects a ±Inf *gate score* in this crate's router before the boost runs, item 6) | `SpikingMoeRouter` | `SpikingExpertRouter` (PR #65) |
| #93 bounded hidden gain (activity normalized to the tick peak, silent-tick fallback) | same formula | same formula |

## Consequences

- No document here may claim hybrid-fusion is the *single* owner of the
  ANN↔SNN step contract or that this crate is ANN-only. cortex-hybrid is
  deliberately ANN+SNN capable; that is why this module exists.
- A change to one contract that should apply to both must now say so: edit
  both crates and both mapping documents, extend the parity tests, and update
  hybrid-fusion's smoke dependencies to exercise the changed behavior. Record
  intentional differences in both documents.
- hybrid-fusion's `smoke/cortex-neuromod` package runs parity tests in CI
  against its pinned dependencies. A green gate validates the Cortex version
  selected by that harness.
