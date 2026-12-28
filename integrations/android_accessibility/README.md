# Android Accessibility Bridge (`hasm-decision-ui`)

Apache-2.0 Kotlin bridge connecting Android `AccessibilityService` to `Hasm-decision`'s `POST /v1/decide/ui` endpoint.

- `HasmAccessibilitySerializer.kt`: serializes `AccessibilityNodeInfo` into `docs/schemas/ui_state.schema.json` with Arabic RTL bounds and SHA-256 `screen_hash`.
- `HasmDecisionBridge.kt`: fails closed (`BLOCK`) on network errors and enforces `EXECUTE | DRY_RUN | CONFIRM | BLOCK` before any `performAction`.
