from vllm import LLM, SamplingParams

prompts = [
    "Explain how TCP congestion control works, including slow start and congestion avoidance.",
    "Write a Python function that implements binary search and explain its time complexity.",
    "Describe the main causes of the French Revolution and their historical significance.",
    "Explain the difference between supervised and unsupervised machine learning.",
    "Solve step by step: A train travels 180 miles in 3 hours. How far does it travel in 7 hours at the same speed?",
    "Write a short story about an astronaut discovering an abandoned space station.",
    "Explain how photosynthesis converts sunlight into chemical energy.",
    "Compare the economic effects of inflation and deflation on households.",
    "Translate the following sentence into Spanish and explain the grammar: 'I would have visited if I had known.'",
    "Discuss the ethical challenges of deploying autonomous vehicles in cities.",
]

llm = LLM(
    model="models/qwen3-target",
    trust_remote_code=True,
    tensor_parallel_size=1,
    enforce_eager=True,
    dtype="bfloat16",
    cpu_offload_gb=30,
    aux_output_config={
        "enable_return_routed_experts": True,
    },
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

params = SamplingParams(temperature=0, max_tokens=128)

for i, prompt in enumerate(prompts):
    print(f"\n=== PROMPT {i+1}/{len(prompts)} ===", flush=True)

    outputs = llm.generate([prompt], params)
    output = outputs[0].outputs[0]

    print("Generated tokens:", len(output.token_ids), flush=True)
    print("Routing shape:", (
        output.routed_experts.shape
        if output.routed_experts is not None else None
    ), flush=True)

print("\nCollection complete.", flush=True)
