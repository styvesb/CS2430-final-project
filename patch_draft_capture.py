from pathlib import Path

path = Path(".venv/lib/python3.14/site-packages/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py")
source = path.read_text()

if "# CS2430_DRAFT_CAPTURE" in source:
    raise SystemExit("Already patched; no changes made.")

backup = Path("speculator.py.backup")
if not backup.exists():
    backup.write_text(source)

# Store the first draft hidden states immediately before sampling.
old = """        self.draft_tokens[:num_reqs, 0] = self.sample_draft(
"""
new = """        # CS2430_DRAFT_CAPTURE: first speculative token's representation.
        if not hasattr(self, "_cs2430_features"):
            self._cs2430_features = {}
        self._cs2430_features[0] = sample_hidden_states.detach().cpu().numpy().copy()

""" + old
assert source.count(old) == 1
source = source.replace(old, new)

# Store the subsequent draft hidden states.
old = """        draft_tokens = self.sample_draft(
"""
new = """        # CS2430_DRAFT_CAPTURE: subsequent speculative representation.
        self._cs2430_features[int(self.current_draft_step.item())] = (
            sample_hidden_states.detach().cpu().numpy().copy()
        )

""" + old
assert source.count(old) == 1
source = source.replace(old, new)

# Save the complete proposal after all draft tokens have been generated.
old = """        return self.draft_tokens[:num_reqs]
"""
new = """        # CS2430_DRAFT_CAPTURE: save one record per proposal.
        if not dummy_run and hasattr(self, "_cs2430_features"):
            import os
            import numpy as np

            trace_dir = os.path.expanduser("~/cs2430-project/draft_traces")
            os.makedirs(trace_dir, exist_ok=True)
            trace_id = len(os.listdir(trace_dir))

            np.savez_compressed(
                os.path.join(trace_dir, f"draft_{trace_id:06d}.npz"),
                features=np.stack([
                    self._cs2430_features[i]
                    for i in range(num_speculative_tokens)
                ], axis=1),
                draft_tokens=self.draft_tokens[:num_reqs].detach().cpu().numpy(),
            )
            self._cs2430_features.clear()

""" + old

# There are multiple returns; instrument the final one only.
position = source.rfind(old)
assert position != -1
source = source[:position] + source[position:].replace(old, new, 1)

path.write_text(source)
print("Patch applied successfully.")
