# Real activation input

Compare accepts a binary sequence of little endian float32 vectors. Each vector must be the input to the selected layer's dense SwiGLU gate and up projections, after the appropriate normalization, in the exact model's native hidden dimension. Qwen3.5 9B uses 4096 floats per vector. Do not use token embeddings, logits or arbitrary layer output as substitutes.

Instrument a compatible inference backend at its graph evaluation callback to capture the input tensor of the selected FFN gate/up matrix multiplication. Copy the tensor to CPU and emit contiguous F32 vectors in token order, converting from its actual data type if necessary. Use a distinct calibration corpus and evaluation corpus; record model hash, layer, prompt and token indices separately. The backend capture integration is not implemented here. Neurothera verifies file dimensions and finite values but cannot verify provenance.

The nearest vector predictor uses only independent calibration data at evaluation time. Its output ranking is the contribution norm ranking of the nearest calibration vector. It is a deliberately simple research baseline, not a trained neural router. Exact duplicate calibration and evaluation vectors are rejected. Calibration costs must be amortized separately.

The contribution norm and greedy residual oracle compute all groups and are diagnostics, not practical online optimizations. The greedy oracle is not globally optimal. Tolerance counts use known dense output and cannot guarantee error during deployment. Replay timings for gate and activation selection exclude offline ranking work.

The contiguous buffer gathers one group at a time from the original GGUF. Down columns still require multiple file reads; persistent packed layouts and GPU caching remain future work. The estimated workspace budget does not bound process RSS or filesystem cache.
