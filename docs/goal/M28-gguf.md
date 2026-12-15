# M28: the certified head on a real GGUF-quantized head

The product question: can the certified head run on a model people actually
ship - a llama.cpp quantized file - instead of a float checkpoint rounded by us?

`benchmarks/gguf_head.py` is a minimal GGUF v3 reader (header, metadata, tensor
info, Q8_0 / F16 / F32 dequantization). It reads `output.weight` - the head - from
`qwen2.5-0.5b-instruct-q4_k_m.gguf`, then builds the same integer head as every
other benchmark and runs `certified_topk(k=1)` on a real hidden state of the
matching transformers model.

Verification (the reason to trust the reader, not just the decode):

- dequantized Q8_0 head vs `Qwen/Qwen2.5-0.5B-Instruct` lm_head: **relative L2
  error 0.0055** - the expected Q8 quantization error, so the block layout
  (fp16 scale + 32 int8) is read correctly;
- dense integer winner 12095, float winner 12095, certified support (12095,) in
  **0 shard evaluations** - the certificate is exact on the quantized head
  (support contains the dense argmax, asserted).

So the head of a real quantized model is a valid input: no need for the float
checkpoint to build the integer head, the GGUF file carries it. Only the head is
read; the rest of the model (token embedding, blocks) is not loaded - the
certificate is a head decision, and this shows it plugs into a shipped file.

Honest limits: one file, one quant type for the head (Q8_0); the reader decodes
Q8_0/F16/F32 and raises on anything else (`shortcut:` in the code names when to
add Q4_K/Q6_K). The hidden state comes from the float Instruct model, so this is
"the GGUF head on a real hidden state", not end-to-end GGUF inference.
