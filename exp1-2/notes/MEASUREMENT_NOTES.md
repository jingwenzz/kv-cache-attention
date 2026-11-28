# Measurement notes

- Workload: FP16 AutoModel backbone prefill, no vocabulary logits.
- Batch=1 primary sweep; separate batch stress tests.
- Baseline includes model parameters and input tensors.
- KV payload: sum of logical K/V tensor bytes.
- Cache storage: unique backing storage retained by K/V tensors.
- Retained delta: allocated memory after discarding non-cache outputs,
  minus the pre-forward baseline.
- Peak delta: peak allocated memory during prefill minus baseline.
- Storage may exceed logical payload when cache tensors retain larger views.
- OOM describes the complete configured workload, not cache alone.
- Two models differ in layer count, dimensions, and other architecture details.
- FP8 figure is theoretical raw payload only.
- Extrapolated curves are not measured and may exceed context limits.
- Warm-up: one short forward before each worker's measurements.
- Raw trial CSV files, metadata, logs and figures are included.
