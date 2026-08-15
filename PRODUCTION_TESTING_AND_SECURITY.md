# Production Testing & Security (Objective 2, Task 9)

## Testing / experimentation in production — Shadow Deployment (chosen approach)

For this reactivation model we would use **shadow deployment** to validate a new model
version before it influences any business decision.

**How it works.** The new (candidate) model is deployed alongside the current (production)
model. Live traffic is sent to both, but only the production model's output is used to drive
marketing actions. The candidate model's predictions are logged silently ("in the shadow")
and compared offline against the production model and, once outcomes are known, against
ground truth.

**Why it suits this system.**
- **Zero business risk:** the candidate never affects real campaigns, so a bad model cannot
  waste marketing budget or annoy customers.
- **Realistic evaluation:** the candidate is judged on the same live traffic distribution the
  production model sees, not just a static test set.
- **Natural fit with our architecture:** the API/logging service already records every
  prediction, so shadow predictions can be logged and compared with minimal change.

**Decision rule.** Promote the candidate to production only if, over a sufficient traffic
sample, it matches or beats the production model on the key metrics (precision on the
high-propensity segment, AUC) without a rise in error/latency.

*Alternatives considered:* **Canary release** (route a small % of real traffic to the new
model, increase gradually) and **A/B testing** (split users into control/treatment and
compare business outcomes such as reactivation rate). Both are valid; shadow deployment is
preferred here because it carries the least risk for a model whose false positives directly
cost marketing spend.

## One security consideration — Input validation against adversarial / malformed inputs

The inference API is the system's public surface, so **strict input validation** is the
primary security control.

**Threat.** A caller (buggy client or malicious actor) could send malformed, out-of-range,
or adversarially crafted feature values (e.g. a negative credit limit, a utilisation ratio of
5.0, a wrong data type) to force errors, probe the model, or skew predictions.

**Mitigation implemented.** The API uses **Pydantic schemas** (`CustomerFeatures`) that
enforce types and value ranges (`ge`/`le`/`gt` bounds) on every field. Any request that
violates the schema is rejected with **HTTP 422 before it reaches the model**, so invalid or
adversarial payloads never touch inference. This is verified by the integration tests
(`test_predict_rejects_out_of_range_value`, `test_predict_rejects_missing_field`).

**Complementary controls (production).** Authentication/authorization on the endpoint
(API keys or OAuth), rate limiting to prevent probing/DoS, and access control on the model
artifact and training data so the model and PII cannot be exfiltrated or tampered with.
