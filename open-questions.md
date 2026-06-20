# Open Questions

## 1. Pretrained LLM Backbone
**Status: DECIDED**
Using 1-2B parameter model (Mistral-7B or Llama-3-8B) with 4-bit quantization. Provides language understanding without vision encoder overhead.

## 2. Initial App Prioritization
**Status: PLANNED**
Start with: WhatsApp, Gmail, Settings, Phone/Dialer - covers 80% of daily navigation tasks.

## 3. β-Decay Schedule
**Status: TODO**
Implement cosine decay from β=1.0 to β=0.1 over 4 weeks:
```python
beta = 0.1 + 0.9 * 0.5 * (1 + cos(pi * week / 4))
```

## 4. On-Device LoRA Training Triggers
**Status: PLANNED**
- Trigger: device plugged in + screen off for 30+ min
- Minimum buffer: 50 unique command-state-action triples
- Use `WorkManager` for Android background scheduling

## 5. Safety Guardrail Implementation
**Status: IMPLEMENTED**
Hard-stop denylist in `safety.py`:
- Delete/factory reset dialogs
- Payment confirmations
- Permission grants
- Account deletion

Pattern-matched via accessibility-tree text/content-desc.

## 6. Alias Resolution Strategy
**Status: IMPLEMENTED**
SQLite-backed with wildcard `*` support. Users seed during onboarding or via settings.

## 7. Goal Verification Specificity
**Status: IMPLEMENTED**
Exact node matching via `target_node_json` - node_id, text, resource_id, clickable, bounds hash.

## 8. State Encoding Design
**Status: IMPLEMENTED**
Text-based with sector tags (top/mid/bot x left/center/right) for spatial generalization.

## 9. Reward Function Design
**Status: TODO**
```python
reward = -steps + goal_bonus - beta * kl_div
```
- Steps: -1 per action
- Goal bonus: +10 on verification
- KL penalty: weighted divergence from IL policy

## 10. Infrastructure Scaling
**Status: PARTIAL**
- M1 Mac: 2-3 concurrent Redroid instances
- Cloud: GCE n1-standard-8 for self-play scaling

## 11. Security Model
**Status: PLANNED**
- Encrypt alias DB with Android Keystore
- Never log raw PII
- Opt-in telemetry only

## 12. Testing Strategy
**Status: IN PROGRESS**
- Unit tests for all components
- Property-based tests for verifier
- Integration tests with mock simulators

## 13. Documentation Requirements
**Status: TODO**
- API docs for each module
- Architecture decision records (ADRs)
- User guide for alias setup

## 14. Performance Constraints
**Status: TODO**
- Target: <500ms inference on Pixel 8
- Model size: <1.5GB (1-2B params, 4-bit)

## 15. User Experience
**Status: PLANNED**
- Visual feedback: overlay showing action highlights
- Interruption: volume-down or back button stops chain