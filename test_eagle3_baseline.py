from vllm import LLM, SamplingParams

llm = LLM(
    model="models/qwen3-target",
    trust_remote_code=True,
    tensor_parallel_size=1,
    enforce_eager=True,
    dtype="bfloat16",
    cpu_offload_gb=30,
    disable_log_stats=False,
    gpu_memory_utilization=0.85,
    max_model_len=2048,
    max_num_seqs=1,
    speculative_config={
        "method": "eagle3",
        "model": "models/eagle3-draft",
        "num_speculative_tokens": 2,
    },
)

outputs = llm.generate(
    ["Explain what a mixture-of-experts model is in two sentences."],
    SamplingParams(temperature=0, max_tokens=64),
)

print("\n=== GENERATED OUTPUT ===")
print(outputs[0].outputs[0].text)
