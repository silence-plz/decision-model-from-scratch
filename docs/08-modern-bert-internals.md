# Module 08 — ModernBERT Architecture & Internals

*Decision Models from Scratch · Module 8 of 36 · Phase 2: Architecture*

We have completed the mathematical foundations. From today onwards, we'll start building our own Laya-style decision model.

The first question is: **why would we build a decision model on top of ModernBERT instead of Qwen, Llama or DeepSeek?**

Today, we'll understand ModernBERT's architecture, inspect its actual components, load its pretrained weights and understand exactly what representations we will use to make decisions.

## **1. Where are we going?**

This is the architecture we are gradually going to implement over the next eight modules.

![Proposed decision-model stack, with ModernBERT providing contextual token representations before task-specific heads are added.](assets/module-08/proposed-decision-architecture.png)

*Figure 1. The diagram is a project design proposal; the later decision layers are not part of the pretrained ModernBERT checkpoint.*

We will not pretrain ModernBERT from scratch. Instead, we'll use its existing pretrained weights and build our own decision-specific components on top of it.

This keeps our training requirements manageable.

## **2. Why an encoder instead of a decoder?**

You have already implemented a decoder-only architecture while building DeepSeek. ModernBERT uses many familiar Transformer components, but there is one fundamental difference: **the direction of attention.**

Suppose we have the following input:

```
Product: Red Nike running shoes

Question: What is the product brand?

Options:
A. Nike
B. Adidas
C. Puma
```

A decoder-only model uses causal attention. Each token can attend only to itself and previous tokens.

ModernBERT uses bidirectional attention. Tokens can attend to information both before and after them, subject to the attention window.

**Decoder — causal**

**Encoder — bidirectional**

![Causal attention permits each token to attend to itself and earlier tokens; bidirectional attention permits both earlier and later tokens.](assets/module-08/causal-vs-bidirectional-attention.png)

*Figure 2. Attention masks for the same short sequence. Local attention also looks in both directions, but only within a configured neighborhood.*

Attention matrices for causal attention and global bidirectional attention. Colored cells indicate permitted attention.

Why is this useful for decision models?

When we represent option A using ModernBERT, its representation can incorporate information about option B and option C as well.

Each option can be understood in the context of the entire decision.

| Property                   | ModernBERT               | Llama / Qwen / DeepSeek           |
| -------------------------- | ------------------------ | --------------------------------- |
| Architecture               | Encoder                  | Decoder                           |
| Attention                  | Bidirectional            | Causal                            |
| Original training          | Masked language modeling | Next-token prediction             |
| Primary strength           | Understanding input      | Generating output                 |
| Typical decision inference | Single forward pass      | Single forward pass or generation |
| Autoregressive KV cache    | Not required             | Useful during generation          |

A decoder can also be used as a non-generative decision model by reading its logits directly. So an encoder is not strictly necessary; it is simply a natural architecture for our particular design.

## **3. ModernBERT — Actual architecture**

ModernBERT was introduced in December 2024 by Answer.AI, LightOn and collaborators. It was pretrained on approximately 2 trillion tokens of English text and code.

It modernizes BERT with architectural changes for efficient long-context encoding. The figures below describe the published model family; confirm the exact configuration from the checkpoint you load.



| Parameter         | BERT-base | ModernBERT-base | ModernBERT-large |
| ----------------- | --------- | --------------- | ---------------- |
| Parameters        | 110M      | 149M            | 395M             |
| Layers            | 12        | 22              | 28               |
| Hidden dimensions | 768       | 768             | 1024             |
| Attention heads   | 12        | 12              | 16               |
| Head dimension    | 64        | 64              | 64               |
| Context length    | 512       | 8192            | 8192             |
| Vocabulary        | 30,522\*  | 50,368          | 50,368           |
| Position encoding | Learned   | RoPE            | RoPE             |
| FFN               | GELU      | GeGLU           | GeGLU            |
| Normalization     | Post-Norm | Pre-Norm        | Pre-Norm         |
| Attention         | Global    | Local + Global  | Local + Global   |

\*Original uncased BERT-base vocabulary. ModernBERT specifications are checkpoint-specific; the table summarizes the published base and large configurations.

For our experiments, we'll start with **ModernBERT-base (149M)** because it is much easier to train on an NVIDIA T4.

Once our implementation works, switching to ModernBERT-large should require relatively few architectural changes.

## **4. What happens inside one Transformer block?**

Most of this should look familiar from our DeepSeek implementation.

Simplified ModernBERT-base Transformer block. The first attention block has a minor normalization exception in the reference implementation.

Mathematically, a typical block looks like:

\\[ x'=x+\operatorname{Attention}(\operatorname{LN}(x)) \\]

\\[ x''=x'+\operatorname{MLP}(\operatorname{LN}(x')) \\]

The most important observation is that the input and output shapes remain the same.

```text
Input:    [B, L, 768]
Layer 1:  [B, L, 768]
Layer 2:  [B, L, 768]
...
Layer 22: [B, L, 768]
```

As we move deeper into the model, the representations become increasingly contextualized.

## **5. Alternating local and global attention**

This is one of the most interesting architectural choices in ModernBERT.

Ordinary BERT uses global attention in every layer.

If we have 8192 tokens, each token can attend to all 8192 tokens. This becomes computationally expensive.

ModernBERT instead alternates global attention with local attention.

### Attention pattern across 22 layers

![ModernBERT-base alternates one global-attention layer with two local-attention layers across its 22 blocks.](assets/module-08/modernbert-attention-pattern.png)

*Figure 3. The base model's attention schedule; the local-attention window and implementation details should be checked against the checkpoint configuration used in an experiment.*

| Layer | Attention | Layer | Attention | Layer | Attention |
| ---: | --- | ---: | --- | ---: | --- |
| 1 | Global | 9 | Local | 17 | Local |
| 2 | Local | 10 | Global | 18 | Local |
| 3 | Local | 11 | Local | 19 | Global |
| 4 | Global | 12 | Local | 20 | Local |
| 5 | Local | 13 | Global | 21 | Local |
| 6 | Local | 14 | Local | 22 | Global |
| 7 | Global | 15 | Local | | |
| 8 | Local | 16 | Global | | |

**Global attention**

Every token sees the entire input.

**Local attention**

Every token sees nearby tokens in both directions.

ModernBERT alternates global attention every third layer (starting at layer 1) with local attention. The meaning of the configured local window is implementation-specific; check the loaded checkpoint configuration rather than treating 128 as a universal radius.

### **Why does this make sense?**

Imagine reading a 20-page document.

To understand one particular sentence, you generally need the sentences around it. But occasionally you need information from another section of the document.

Local attention handles nearby relationships. Global attention periodically allows information exchange across the entire sequence.

## **6. How much computation does local attention save?**

For global attention, the number of attention interactions per head is approximately:

\\[ L^2 \\]

For local attention with effective window size \\(W\\):

\\[ L\times W \\]

Let's visualize this.

Sequence length

5121024204840968192

Approximate attention interactions per head, per layer

Global attention

**67,108,864**

Local attention

**1,048,576**

Across all 22 layers

All global layers

**1476.40M**

ModernBERT pattern

**551.55M**

Approximate attention interaction reduction

# **62.6%**

Ignoring sequence boundaries and kernel overhead. This is not an estimate of end-to-end latency or total model FLOPs.

For an 8192-token sequence, a single local attention layer performs dramatically fewer attention interactions.

However, ModernBERT still contains global attention layers. Therefore, the architecture as a whole retains a quadratic attention component.

For our short product decision inputs of perhaps 128–512 tokens, this advantage will be less dramatic than for long documents.

## **7. RoPE in ModernBERT**

We have already studied Rotary Positional Embeddings in our previous courses.

Original BERT adds a learned positional embedding to each token embedding:

\\[ x_i=E\_{\text{token}}+E\_{\text{position}} \\]

ModernBERT instead applies rotation to Queries and Keys inside attention.

\\[ Q_i=\operatorname{RoPE}(W_Qx_i,i) \\]

\\[ K_j=\operatorname{RoPE}(W_Kx_j,j) \\]

The Value vectors are not rotated.

Interestingly, ModernBERT uses different RoPE base frequencies for different attention types.

| Attention type   | RoPE theta |
| ---------------- | ---------- |
| Local attention  | 10,000     |
| Global attention | 160,000    |

A larger theta makes the lower-frequency components rotate more slowly across positions, which can be useful for representing longer distances.

The main thing to understand is that **ModernBERT brings modern relative-position mechanisms into an encoder architecture.**

We don't need to implement RoPE again because the pretrained backbone already handles it.

## **8. GeGLU — The feed-forward network**

In our DeepSeek implementation, we used SwiGLU.

ModernBERT uses a closely related mechanism called GeGLU.

The difference is primarily the activation function.

\\[ \operatorname{SwiGLU}(x) =\operatorname{SiLU}(W_gx)\odot W_vx \\]

\\[ \operatorname{GeGLU}(x) =\operatorname{GELU}(W_gx)\odot W_vx \\]

The two forms differ in their gate activation: SiLU for SwiGLU and GELU for GeGLU. For ModernBERT-base, the hidden width is 768 and the gated intermediate width is 1152. The input projection produces both branches at once, so its output width is $2\\times1152=2304$.

| Step | Operation | Shape |
| --- | --- | --- |
| Input | Hidden states | $[B,L,768]$ |
| Project | Linear $768\\to2304$ | $[B,L,2304]$ |
| Split | Gate branch and value branch | two tensors of shape $[B,L,1152]$ |
| Activate | GELU on gate; identity on value | each $[B,L,1152]$ |
| Multiply | Element-wise gate × value | $[B,L,1152]$ |
| Project back | Linear $1152\\to768$ | $[B,L,768]$ |

The sequence and batch dimensions stay fixed. Only the final feature dimension expands, splits, and contracts.

Here is a simplified implementation from scratch.

```python
import torch
from torch import nn
from torch.nn import functional as F

class GeGLU(nn.Module):
    def __init__(self, hidden_dim=768, intermediate_dim=1152):
        super().__init__()
        self.input_projection = nn.Linear(hidden_dim, 2 * intermediate_dim, bias=False)
        self.output_projection = nn.Linear(intermediate_dim, hidden_dim, bias=False)

    def forward(self, x):
        gate, value = self.input_projection(x).chunk(2, dim=-1)
        return self.output_projection(F.gelu(gate) * value)
```

Test it:

```python
mlp = GeGLU()
x = torch.randn(4, 128, 768)
output = mlp(x)
print(output.shape)
```

Expected:

```
torch.Size([4, 128, 768])
```

This is a mathematically equivalent style of GeGLU computation for learning purposes, not a weight-compatible replacement for the pretrained implementation.

## **9. Unpadding — Avoiding unnecessary computation**

This is especially relevant from an inference engineering perspective.

Suppose our batch contains four decision questions with different input lengths.

| Example | Actual tokens | Padded length |
| ------- | ------------- | ------------- |
| 1       | 20            | 100           |
| 2       | 40            | 100           |
| 3       | 60            | 100           |
| 4       | 100           | 100           |

Ordinary padded batching creates a tensor:

```
[B, L] = [4, 100]
```

That's 400 token positions, although only 220 contain useful information.

**Ordinary padded batch**

Seq 1

20

Seq 2

40

Seq 3

60

Seq 4

100

**Packed, unpadded representation**

20

40

60

100

Padded positions

# **400**

Real tokens

# **220**

Padding waste

# **45%**

ModernBERT's optimized execution path can remove padding tokens, process only real tokens, and use sequence-boundary metadata so that one example cannot attend to another.

This is similar in spirit to the packed-token execution techniques we studied in vLLM, although the actual workloads and kernels differ.

ModernBERT implementations can use optimized attention and unpadding paths. The available backend depends on the installed library, CUDA build, and GPU. For a portable starting point, request PyTorch SDPA and verify that the selected backend runs on your machine.

# **Practical implementation**

Now let's stop discussing the architecture and actually load it.

## **10. Load ModernBERT on Lightning AI**

Install the necessary libraries.

```bash
%pip install -U "transformers>=4.48,<5" accelerate safetensors
```

Restart your notebook kernel if required after installation.

```
import torchfrom transformers import (    AutoModel,    AutoTokenizer)checkpoint = "answerdotai/ModernBERT-base"device = "cuda" if torch.cuda.is_available() else "cpu"tokenizer = AutoTokenizer.from_pretrained(    checkpoint)model = AutoModel.from_pretrained(    checkpoint,    attn_implementation="sdpa").to(device)model.eval()print("Device:", device)
```

Notice that we're using `AutoModel`, not `AutoModelForMaskedLM`.

### **Why?**

**AutoModelForMaskedLM**

ModernBERT encoder

Vocabulary prediction head

**[B, L, 50368]**

Vocabulary logits

**AutoModel**

ModernBERT encoder

**[B, L, 768]**

Hidden representations

Our custom decision head

We don't want ModernBERT to predict vocabulary tokens.

We want its internal representations so that we can train our own scoring mechanism.

## **11. Inspect the real model configuration**

```
config = model.configkeys = [    "vocab_size",    "hidden_size",    "num_hidden_layers",    "num_attention_heads",    "intermediate_size",    "max_position_embeddings",    "global_attn_every_n_layers",    "local_attention",    "global_rope_theta",    "local_rope_theta"]for key in keys:    print(key, ":", getattr(config, key, None))
```

Expected configuration:

```
vocab_size                 : 50368
hidden_size                : 768
num_hidden_layers          : 22
num_attention_heads        : 12
intermediate_size          : 1152
max_position_embeddings    : 8192
global_attn_every_n_layers : 3
local_attention            : 128
global_rope_theta          : 160000
local_rope_theta           : 10000
```

Inspect the model itself:

```
print(model)
```

Count the actual parameters:

```
total_params = sum(    p.numel()    for p in model.parameters())print(f"Parameters: {total_params / 1e6:.2f}M")
```

The exact parameter count can differ slightly from the advertised checkpoint size because we have loaded the encoder without its original MLM prediction head.

## **12. Run our first decision input**

Let's use a simple e-commerce example.

```
text = """Product: Red Nike running shoes.Question: What is the brand?Options:[MASK] Nike[MASK] Adidas[MASK] Puma"""inputs = tokenizer(    text,    return_tensors="pt",    truncation=True,    max_length=512).to(device)
```

Inspect the tokens.

```
tokens = tokenizer.convert_ids_to_tokens(    inputs["input_ids"][0].tolist())for i, token in enumerate(tokens):    print(i, token)
```

Now pass everything through ModernBERT.

```
with torch.inference_mode():    outputs = model(**inputs)    hidden = outputs.last_hidden_stateprint(hidden.shape)
```

Suppose the input contains 32 tokens.

Our output would be:

```
torch.Size([1, 32, 768])
```

ModernBERT has produced a contextual embedding for every token.

The actual sequence length will depend on the tokenizer.

## **13. Extract the three option representations**

This is the first step towards our actual Laya-style decision model.

Find the positions corresponding to `[MASK]`.

```
mask_positions = (    inputs["input_ids"][0]    == tokenizer.mask_token_id).nonzero(as_tuple=True)[0]print(mask_positions)
```

Then extract the hidden representations at those positions.

```
option_embeddings = hidden[    0,    mask_positions,    :]print(option_embeddings.shape)
```

Expected:

```
torch.Size([3, 768])
```

Look at what we've achieved.

### **From tokens to option embeddings**

![Three option marker hidden states are selected from the contextual token sequence to form a three-by-768 option embedding matrix.](assets/module-08/option-embedding-extraction.png)

*Figure 4. Marker extraction is illustrative; the exact prompt and marker tokens must match the tokenizer and training format.*

Only the hidden states at the option marker positions are extracted.

The first `[MASK]` representation corresponds to Nike.

The second corresponds to Adidas.

The third corresponds to Puma.

All three representations come from the **same forward pass**.

However, they are not yet trained to represent decision quality. The pretrained model merely provides useful contextual information. Our fine-tuning process will teach these representations how to support decision-making.

## **14. Why is this better than a conventional classifier?**

Consider a traditional classification architecture:

```
classifier = nn.Linear(768, 3)
```

It can predict three classes.

But what happens if tomorrow we want to add Reebok as a fourth class?

We would need to change the classifier.

Instead, our decision model will use a shared scoring head:

```
scorer = nn.Linear(768, 1)scores = scorer(option_embeddings)print(scores.shape)
```

Output:

```
torch.Size([3, 1])
```

If we add another option, the same scoring head can process four embeddings.

**Traditional classifier**

One pooled embedding

[768]

Linear(768, 3)

[3]

Fixed output classes

**Decision model**

One embedding per option

[K, 768]

Linear(768, 1)

[K, 1]

Variable number of options

This is a fundamental architectural difference between our decision model and an ordinary fixed-class classifier.

The option space itself becomes part of the input.

Of course, supporting arbitrary options architecturally does not guarantee that the model will generalize accurately to unseen options. We need suitable training data for that.

## **15. Hands-on experiment — Inspect contextual option embeddings**

I want you to perform a small experiment.

Keep the options exactly the same, but change the product description.

```
@torch.inference_mode()def get_option_embeddings(product):    text = f"""    Product: {product}    Question: What is the brand?    Options:    [MASK] Nike    [MASK] Adidas    [MASK] Puma    """    inputs = tokenizer(        text,        return_tensors="pt"    ).to(device)    hidden = model(**inputs).last_hidden_state    mask = (        inputs["input_ids"]        == tokenizer.mask_token_id    )    return hidden[mask]
```

Now obtain the option embeddings for two different products.

```
emb_a = get_option_embeddings(    "Red Nike running shoes")emb_b = get_option_embeddings(    "Blue Adidas running shoes")similarity = F.cosine_similarity(    emb_a,    emb_b,    dim=-1)print("Nike:", similarity[0].item())print("Adidas:", similarity[1].item())print("Puma:", similarity[2].item())
```

What are we measuring?

| Comparison           | Meaning                                                     |
| -------------------- | ----------------------------------------------------------- |
| Nike A vs Nike B     | Effect of changing product context on Nike's representation |
| Adidas A vs Adidas B | Effect on Adidas's representation                           |
| Puma A vs Puma B     | Effect on Puma's representation                             |

Even though the option text is identical, its hidden representation can change because the surrounding context has changed.

That's what we want from a contextual decision model.

Do not interpret higher or lower cosine similarity here as a direct relevance score. We haven't trained the scoring head yet.

## **16. GPU experiment — Measure latency and memory**

Since we're building this on Lightning AI, let's also understand the inference characteristics of the backbone.

```python
import time

if device == "cuda":
    model = model.half()
    for seq_len in [128, 256, 512, 1024]:
        ids = torch.randint(0, config.vocab_size, (8, seq_len), device=device)
        mask = torch.ones_like(ids)
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            for _ in range(5):
                model(input_ids=ids, attention_mask=mask)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(20):
                model(input_ids=ids, attention_mask=mask)
            torch.cuda.synchronize()
        elapsed_ms = 1000 * (time.perf_counter() - start) / 20
        peak_mb = torch.cuda.max_memory_allocated() / 1024**2
        print(f"L={seq_len:4d}: {elapsed_ms:.2f} ms/batch, {peak_mb:.0f} MiB peak")
else:
    print("CUDA unavailable; skip GPU latency and memory measurements.")
```

### **Theoretical weight memory**

Using the advertised parameter counts:

| Model            | FP32 weights | FP16 weights |
| ---------------- | ------------ | ------------ |
| ModernBERT-base  | 596 MB       | 298 MB       |
| ModernBERT-large | 1580 MB      | 790 MB       |

These estimates contain only the model weights. Activations, gradients, optimizer states and temporary tensors require additional memory.

For training, we'll initially use FP16 automatic mixed precision with gradient scaling on T4 rather than native BF16.

### **What to observe**

Look at how latency increases as we double the sequence length.

Also experiment with batch sizes of 1, 8, 16 and 32. You should measure whether increasing batch size improves throughput at the cost of higher memory usage and batch latency.

This information will help us decide the maximum input length for our actual decision model.

## **17. Fine-tuning strategy for our model**

We have three possible approaches.

| Strategy           | Backbone          | New decision layers | Cost   |
| ------------------ | ----------------- | ------------------- | ------ |
| Feature extraction | Frozen            | Trainable           | Low    |
| LoRA               | Partially adapted | Trainable           | Medium |
| Full fine-tuning   | Trainable         | Trainable           | Higher |

My proposed research sequence is to start with a frozen backbone, validate our architecture and data pipeline, and then perform full fine-tuning.

This will help us answer whether ModernBERT's existing representations are already sufficient for decision-making or whether its internal representation space needs substantial adaptation.

Eventually, we'll compare all three approaches.

## **18. Module 08 — Research references**

**Harder, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference**

Original ModernBERT paper · 2024

[Read the paper](https://arxiv.org/abs/2412.13663?utm_source=chatgpt.com)

**Introducing ModernBERT**

Easier architectural overview. Read this before the full paper.[Hugging Face article](https://huggingface.co/blog/modernbert?utm_source=chatgpt.com)

**Pretrained checkpoint**

[ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base?utm_source=chatgpt.com) · [ModernBERT-large](https://huggingface.co/answerdotai/ModernBERT-large?utm_source=chatgpt.com)

The architecture specifications are grounded in the published ModernBERT sources. The decision-specific input format, training strategy and scoring components are our educational design choices. The notebook code has not been executed on a T4 here, so actual latency, memory consumption and library compatibility still need to be verified.

## **Module 08 — What you should remember**

| Component               | Purpose                                    |
| ----------------------- | ------------------------------------------ |
| Bidirectional attention | Understand the entire decision context     |
| Local-global attention  | Reduce long-sequence attention computation |
| RoPE                    | Encode positional relationships            |
| GeGLU                   | Gated feature transformation               |
| Unpadding               | Avoid unnecessary padding computation      |
| Pretrained encoder      | Provide contextual token representations   |
| Option markers          | Extract individual option representations  |
| Shared scoring head     | Support dynamic option sets                |

The most important transformation today was:

\\[ \boxed{ [B,L,768]\longrightarrow[B,K,768] } \\]

Where \\(L\\) is the number of input tokens and \\(K\\) is the number of decision options.

This is the foundation of the architecture we're building.

Course progress

**8 / 36 modules**

## **Next — Module 09: Input Representation & Tokenization**

In the next module, we'll start building our actual decision-model input pipeline.

We'll study how to represent Choice, Score and Noul questions, design the State–Question–Options format, introduce special tokens, handle variable numbers of options, avoid truncating option markers and build a proper batch collator.

We'll write our first reusable `DecisionTokenizer` class, which will become a permanent component of our own Laya-style model.
