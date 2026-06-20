# Open Questions

## 1. Pretrained LLM Backbone
- Should we use a pretrained LLM (e.g., Llama 3, Mistral) for command parsing, or train a custom small model from scratch?
- What's the optimal model size for on-device command understanding (1B vs 3B vs 7B parameters)?

## 2. Initial App Prioritization
- Which Android apps should be included in the initial curated self-play set?
- Should we focus on system apps, popular consumer apps, or specific categories (messaging, productivity, utilities)?

## 3. β-Decay Schedule
- What concrete schedule should we implement for the KL penalty decay?
- Should it be time-based (weeks), iteration-based, or event-based (e.g., after N successful sessions)?

## 4. On-Device LoRA Training Triggers
- Should we trigger LoRA fine-tuning only on charging + idle, or also on specific usage patterns (e.g., after N unique commands)?
- What minimum number of training examples should be buffered before triggering a fine-tune pass?

## 5. Safety Guardrail Implementation
- How should we detect payment confirmation dialogs in the accessibility tree?
- Should we maintain a denylist of action class patterns or use semantic understanding of dialog contexts?

## 6. Alias Resolution Strategy
- Should aliases be user-defined only, or should we include system aliases (e.g., "ammi" for Ammi Patel)?
- How should we handle alias conflicts across different apps?

## 7. Goal Verification Specificity
- Should we allow partial matches (e.g., "open chat" matching any chat screen) or require exact node signatures?
- How do we handle cases where the target node changes between app updates?

## 8. State Encoding Design
- Should we include bounding box coordinates or just sector tags for spatial reasoning?
- How do we handle dynamic UI elements (e.g., floating action buttons that appear conditionally)?

## 9. Reward Function Design
- Should we normalize step counts by estimated task difficulty?
- How do we prevent reward hacking when the verifier becomes too lenient?

## 10. Infrastructure Scaling
- What's the optimal number of Redroid instances for M1 MacBook Pro?
- Should we implement automatic load balancing for cloud training?
- How do we handle Android OS version fragmentation in testing?

## 11. Security Model
- Should we encrypt the alias database at rest?
- How do we handle credential rotation for OAuth2 tokens on-device?

## 12. Testing Strategy
- Should we implement fuzz testing for command parsing?
- How do we test the goal verifier against OOD (out-of-distribution) scenarios?

## 13. Documentation Requirements
- What level of detail is needed for the command → goal compiler documentation?
- What error messages should we surface to users when goals cannot be verified?

## 14. Performance Constraints
- What's the maximum allowable inference latency for command → action sequence on device?
- How do we balance model size vs. accuracy for command understanding?

## 15. User Experience
- Should we provide visual feedback during action sequences?
- How should we handle user interruption of in-progress action chains?