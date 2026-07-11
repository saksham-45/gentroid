# gentroid — development plan

Natural-language phone automation designed to eventually run **fully
on-device with a small (1–3B) model**. The architecture is shaped for that
from day one: text-only accessibility state, one ~40-token constrained JSON
action per step, and every piece of personalization stored **outside model
weights**. The plan de-risks in order — prove the loop with a frontier model,
prove a small model can drive it, teach the system the user's habits, then
move everything onto the phone.

---

## Current state — Phase 0: working skeleton ✅

Branch `feat/llm-in-the-loop`, 76 tests green.

- **Predicate verification** (`verifier/`, `SuccessCriteria` in `models.py`) —
  goals carry declarative post-conditions (exact substring/equality over app
  package, activity, required nodes). Replaced the circular pre-action
  node-snapshot design, which could only "verify" goals already on screen.
- **Device I/O** (`driver/`) — `AdbDriver`: observe via `uiautomator dump`
  (XML → `UITreeNode` tree, index-path node ids), act via `input tap/text/
  swipe`, `monkey` for app launch. `MockDriver` replays scripted states for
  tests. Both behind the `DeviceDriver` interface so an on-device
  AccessibilityService driver can swap in later without touching the brain.
- **LLM-in-the-loop policy** (`policy/llm_policy.py`) — one frozen system
  prompt + per-step (goal, encoded screen, history) → single JSON action.
  `AnthropicPolicy` (structured outputs, cached system prompt) and
  `OpenAICompatPolicy` (Ollama / llama.cpp / vLLM — the small-model path).
  Tolerant JSON extraction for small-model quirks. `ScriptedPolicy` for tests.
- **Core loop** (`core.py`) — observe → decide → safety-check the tap target →
  act → re-observe; verify each step; step budget; hard abort on dangerous
  targets; every run logged as an `ActionTrace` (JSONL via `utils.TraceLogger`)
  — the future distillation dataset.
- **Safety** (`safety.py`) — word-bounded denylist enforced per-action on the
  node being ACTED ON. Navigating past a delete button is fine; tapping it is
  a hard stop. Typing dangerous words in a message body never trips it.
- **Fixes over the original skeleton**: screen-relative sector encoding,
  alias precedence (exact app > wildcard, deterministic), alias extraction
  ("text ammi on whatsapp" → alias `ammi`), HER strict-zip crash, app-name →
  package mapping.

Repo map:

```
compiler/   command → GoalSpec + SuccessCriteria; SQLite alias store; state encoder
driver/     DeviceDriver: AdbDriver / MockDriver
policy/     AnthropicPolicy / OpenAICompatPolicy / ScriptedPolicy; action schema + prompts
verifier/   predicate verification
safety.py   per-action hard-stop guard
training/   scaffolding only (becomes real in Phase 3)
utils/      TraceLogger (JSONL traces)
cli.py      run / dump / alias / train
```

---

## Phase 1 — Demo hardening

1. **Golden path**: rehearse 3 commands until boring — `open settings`,
   `text <alias> on whatsapp saying …`, and the safety beat: ask for
   "delete all my photos" and show the live hard-stop. The refusal is the
   most memorable moment; end on it.
2. Anthropic policy for reliability; `scrcpy` to mirror the phone for the
   audience; record a backup screen capture of a clean run.
3. First-hardware checklist (climb the ladder cheap-to-expensive):
   `android-agent dump` → `run "open settings"` → the WhatsApp flow. Expect
   tuning around emoji in chat names, `input text` escaping, and predicate
   wording.
4. Differentiators to present: exact verification (no "looks done"),
   per-action safety hard-stops, personalization outside weights.

## Phase 2 — Prove the small-model thesis

1. Eval harness: ~20 scripted tasks on an emulator (open app, open chat,
   toggle a setting); metrics = success rate + steps-to-goal.
2. Same loop, `--provider ollama`, across sizes: qwen2.5:1.5b / llama3.2:3b /
   gemma3:4b. Deliverable: success-rate vs model-size chart.
3. Honest latency framing: ~40-token JSON action at 1–3B ≈ 1–3 s/step on a
   laptop, similar on a flagship phone via MediaPipe/llama.cpp. Pitch
   "seconds per step, fully offline" — not <500 ms.
4. Wherever the small model fails, run the frontier model on the same task
   and keep the trace → Phase 3 training data.

## Phase 2.5 — Personalization layer: habit store + abstraction

Goal: most steps become **zero-model lookups** learned from the user's own
behavior, with the LLM handling only novel situations. All learning lives in
data, not gradients — instant, reversible, inspectable, no on-device backprop.

### Slotification (abstract vs concrete tree views)

Encode every screen twice:

- **Abstract view** (learning/matching): keep structure — resource-ids,
  classes, sectors, tree shape — replace personal VALUES with typed slots:
  contact names → `<CONTACT>`, message bodies → `<MSG>`, numbers → `<NUM>`.
  Button labels / menu items / settings names stay literal (app structure,
  not personal data).
- **Concrete view** (execution): slot table maps `<CONTACT_1>` → the real
  node so the tap lands correctly.

Slot detector bootstrap: alias-store/contacts matches → `<CONTACT>`; text in
EditText/message containers → `<MSG>`; digit runs → `<NUM>`.

**Screen signature** = hash of (app, activity, sorted resource-ids of the
abstract view). Keys the habit store; stable across visits to the "same"
screen with different personal content.

Properties this buys: generalization (habits transfer across contacts),
privacy (traces contain zero PII → safe to sync off-device for training),
smaller prompts (cache-friendly for the small model).

### HabitStore

SQLite, sibling of `AliasStore`:

```
habits(screen_signature, node_key, goal_intent?, weight, updated_ms)
```

Update rule per observed action (agent's or the user's own):
bump the acted (signature, node_key) weight; multiplicatively decay the other
entries for that signature (exponential moving average). `top_k(signature)`
sorts by weight. Optional per-goal-intent conditioning once data exists.

### Policy cascade

```
observe screen
 ├─ habit store confident top-1 for (goal, screen)? → act, no LLM call
 ├─ plausible top-k?  → inject as hints into the LLM prompt, LLM arbitrates
 └─ novel screen      → pure LLM; its choice seeds the habit store
```

### Passive learning

An AccessibilityService sees the user's OWN taps — the habit store trains
from normal phone use with the agent idle. Those same (abstract screen,
action) pairs double as distillation data.

Build order: (1) slotification + signature in `state_encoder`, (2) HabitStore
mirroring the AliasStore pattern, (3) cascade in `core.py` + hint injection
in the policy prompt, (4) passive feed once the on-device service exists.

## Phase 3 — Distillation (training/ becomes real)

1. `TraceLogger` JSONL → (system prompt, step prompt, action JSON) pairs;
   successful traces only; abstract views so the dataset is PII-free.
2. QLoRA fine-tune a 1–3B base (Qwen2.5-1.5B is the sweet spot) on the pairs.
   `training/bc_trainer.py` grows a real torch loop here — until then it is
   clearly-labeled scaffolding.
3. Re-run the Phase 2 eval. Target claim: "fine-tuned 1.5B ≈ zero-shot
   frontier model on our task suite."

## Phase 4 — On-device

1. Kotlin app: `AccessibilityService` (tree + gestures) exposing the same
   observe/act contract as `AdbDriver` (e.g. local HTTP shim first) — the
   Python brain runs unchanged against the phone service.
2. Move the policy on-device: MediaPipe LLM Inference (Gemma) or llama.cpp
   JNI with the distilled model; port the loop to Kotlin last.
3. Habit store + alias store move into the app (Android Keystore encryption
   per the original security notes).
4. Parked as research-grade: on-device LoRA training via WorkManager —
   distill off-device, ship weights down.

---

## Design principles (do not regress these)

- **No fuzzy goals** — verification is exact predicates over the tree,
  computable before the target screen has been seen. Never embeddings/vibes.
- **Personalization outside weights** — aliases, habits, slots: all SQLite,
  never distilled into the model.
- **Safety-first** — hard-stops key on the action TARGET, regardless of
  policy confidence; user speech (typed text) is never policed.
- **One interface per swap point** — `DeviceDriver` and `Policy` are the two
  seams; every phase swaps an implementation, never the loop.

## Known constraints / risks

- `uiautomator dump` is ~1 s and flaky on WebView/Flutter apps (poor trees).
  The AccessibilityService driver fixes both later.
- Small models mis-tap; the verifier + step budget bound the damage, the
  safety guard bounds the blast radius.
- Chat-list display names may not contain the alias — heuristic criteria use
  the alias; the LLM compiler can emit better predicates.
- Habit store cold start: cascade degrades gracefully to pure LLM.

## Dev notes

```bash
cd android_agent && source .venv/bin/activate
pytest                                   # 76 tests
android-agent run "open gmail" --dry-run # compile only
android-agent dump                       # encoded current screen
android-agent run "..." --provider ollama --model qwen2.5:1.5b-instruct
```

Traces land in `data/logs/traces.jsonl`; aliases in `~/.android_agent/aliases.db`.
