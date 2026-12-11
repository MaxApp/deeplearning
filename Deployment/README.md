# Model Optimize and Deployment

Once a model is well trained, the next step is to use it in practical scenarios. The model should not only run on your own machine but should also serve predictions efficiently through model compression and deployment with a suitable inference engine. This helps reduce latency, manage memory and save resources.

## Save Model

### Save checkpoints during training

Training can be time-consuming, and an interruption or code change should not require starting over from the beginning. PyTorch provides methods for saving the model's state together with the optimizer, scheduler, epoch, loss, and random-number states. This checkpoint contains everything needed to resume training from a specific point.

```python
def save_checkpoint(epoch, model, optimizer, scheduler, loss, path):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        # save scheduler state if exists
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'loss': loss,
        # save random seed for reproducible
        'rng_state': torch.get_rng_state(),
    }
    torch.save(checkpoint, path)
```

### Save the model after training

After training is complete, you can save the learned parameters to disk. A `state_dict` contains the model's weights and other learnable parameters. Before loading it, you must create the same model architecture and then call `load_state_dict()`.

```python
# Save the trained model parameters.
torch.save(model.state_dict(), "my_model.pt")

# Recreate the model with the same architecture, then load its parameters.
model = MyModel()
model.load_state_dict(torch.load("my_model.pt", weights_only=True))
model.eval()
```

## Lightning and MLFlow tool

#### lightning_and_mlflow.py

We could refine our code with `Lightning` framework to seperate training, testing, validating progress and code could be easily written and managed.

`MLFlow` could help us logging, managing model state while training with various parameters. It could record those metrics to let you make comparison between trials.

## ONNX Deployment

Make your model run cross platforms by `onnx runtime`. Save and convert your model to `.onnx` file, then you can even use it as `TensorFlow` model.

```python
model.eval()
# Export to ONNX format
torch.onnx.export(
         model, # PyTorch model
         dummy_input, # Input tensor
         "model.onnx", # Output file name
         export_params = True,
         opset_version = 11, # ONNX version
         do_constant_folding = True, # Optimize constant folding
         input_names = ['input'], # Name inputs
         output_names = ['output'], # Name outputs
         dynamic_axes = { 
            # Support variable batch size
             'input': {0: 'batch_size'}, 
             'output': {0: 'batch_size'}
             }
)
```

Inference in ONNX runtime environment.

```python
import onnxruntime as ort
import numpy as np

# Load ONNX model
session = ort.InferenceSession("model.onnx")

# Prepare input
input_name = session.get_inputs()[0].name
input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)

# Run inference
outputs = session.run(None, {input_name: input_data})
prediction = outputs[0]
```

## Model Compression

Optimize your model to use less space, less memory and run faster. There're two kinds of methods. `Pruning` and `Quantization`.

### Pruning

* Unstructured pruning
* Structured pruning

The core idea is dropout or cut off the tiny weights or neurons that influence prediction little to shrink the model.

### Quantization

Lower precision is important for training because of gradients and parameter updates, but is not always necessary for inference. Quantization reduces model memory and can improve inference speed and efficiency.

For floating-point formats, a value is typically encoded as **sign × significand × 2^exponent**. The sign bit indicates positive or negative, the exponent stores the scale and the fraction stores the significant digits. More exponent bits provide a wider dynamic range, while more fraction bits provide greater precision.

| Numeric type | Advantages / usage | Notes |
| --- | --- | --- |
| FP32 | General-purpose training and high-precision computation. | 8 exponent bits, 23 fraction bits. |
| FP16 | Faster, memory-efficient training and inference on supported hardware. | 5 exponent bits, 10 fraction bits. |
| BF16 | Training with a range close to FP32 and reduced memory use. | 8 exponent bits, 7 fraction bits. |
| INT8 | Compact, efficient inference through quantization. | Integer format; no exponent or fraction. |

For integer types, there is no separate floating-point sign/exponent/fraction partition: signed integers are commonly stored in two's-complement form. In quantized models, integer values are typically interpreted using a scale and, for asymmetric quantization, a zero point.

**Quantization maps floating-point values to integer levels.** Directly rounding to integers loses fractional information and may exceed the target range. Practical quantization scales values, rounds and clips them, then approximately recovers them:

```text
q = clip(round(x / scale) + zero_point)
x_approx = scale * (q - zero_point)
```

Two common schemes differ in their `zero_point`:

* **Symmetric** uses `zero_point = 0` and a shared scale around zero; it's often effective for centered weights.
* **Asymmetric** uses a nonzero `zero_point` to cover the data range; it can better represent shifted values, such as activations.

Quantization **granularity** determines how many values share a scale and zero point:

* **Per-tensor:** one pair for the whole tensor; simplest, but less adaptable to varying value ranges.
* **Per-channel:** one pair per channel; often used for weights to better fit each channel's range.
* **Per-group:** one pair per group of values; balances range fit and metadata, with group size and layout depending on the format and backend.

Finer granularity can reduce quantization error but adds metadata and may affect inference support or efficiency.

Quantization methods use different workflows, they are not interchangeable:

* **Post-training quantization (PTQ)** quantizes a trained model without retraining. Some PTQ methods need representative calibration inputs to estimate activation ranges or other statistics; weight-only methods may instead derive scales from weights.
    * **AWQ (Activation-aware Weight Quantization)** uses activation statistics from calibration inputs to identify important weight channels and protect them during low-bit weight quantization.
    * **GPTQ** quantizes weights layer by layer and uses approximate second-order information to reduce quantization error. Implementations typically use calibration inputs to estimate that information.
    * **SmoothQuant** shifts part of the quantization difficulty from activations to weights using scaling, enabling weight-and-activation quantization such as INT8. Calibration inputs are generally used to select the scaling factors.
    * **QuIP (Quantization with Incoherence Processing)** uses Hessian-aware weight quantization and incoherence processing for low-bit models. Its usual workflow uses calibration data to estimate the Hessian.
* **Quantization-aware training (QAT)** simulates quantization during training or fine-tuning so the model can adapt to low-precision values. It requires training data and additional compute; it does not necessarily require a separate PTQ-style calibration set.
* **QLoRA** is a parameter-efficient fine-tuning approach, not simply another PTQ algorithm: it loads a frozen base model in low-bit form (commonly 4-bit) and trains LoRA adapters. It needs task fine-tuning data, but not a separate calibration set in the usual PTQ sense.

Most of these methods were developed or are commonly used for language models, and support depends on the model architecture, quantization format, tooling, and inference backend. They should not be assumed to work unchanged for vision, audio, or multimodal models.

### Load quantized weights without a full-precision copy

Constructing a model normally allocates its parameters before loading the checkpoint. For a large model, this can temporarily require memory for both the initialized model and the checkpoint weights. Prefer a loader that streams weights and creates them in the target quantized format, rather than loading a full-precision model first and quantizing it afterward.

For a supported Hugging Face model, for example, configure quantization when loading:

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(load_in_4bit=True)
model = AutoModelForCausalLM.from_pretrained(
    "model-name",
    quantization_config=quantization_config,
    device_map="auto",
    low_cpu_mem_usage=True,
)
```

This avoids first creating a separate, fully materialized full-precision model in host memory. The loader still needs access to the source checkpoint and exact behavior depends on the model, quantization format and supported hardware.

For custom PyTorch models, `with torch.device("meta"):` can create a model skeleton without allocating parameter storage. A meta-device model cannot be used directly for inference or loaded with the default copy-based `load_state_dict()` workflow; use a compatible materializing loader (for example, `load_state_dict(..., assign=True)` when appropriate, or Accelerate's checkpoint dispatch APIs). Meta initialization only saves allocation during construction—it does not quantize weights by itself. Use a quantization-aware loader or load an already quantized checkpoint.

### weights packing

Weight packing stores multiple low-bit values in a wider integer container instead of assigning a full-byte storage unit to each weight. For example, two 4-bit weights can share one byte, while four 2-bit weights can share the same byte.

Packed weights are typically grouped with quantization metadata such as scales and zero points. They must be unpacked or interpreted by a low-bit-aware kernel during inference. Such kernels can run directly on packed representations on supported hardware, or dequantize values as needed.

Packing reduces checkpoint and memory-transfer size, but the actual savings are smaller than the nominal bit-width reduction because metadata and padding can consume additional space. It also adds packing, unpacking, and kernel-execution overhead, so throughput and accuracy should be benchmarked on the target model and device.

## Deployment with Inference Engine

**What is inference engine?**

An inference engine is optimized software that runs a trained model to make predictions on new data. It loads the model, preprocesses inputs, performs forward computation and returns outputs efficiently.

Use an inference engine to reduce latency and memory use, scale requests reliably, and deploy models across different hardware and platforms. It also provides useful production features such as batching, quantization, acceleration, monitoring, and version management.

**Popular inference and serving tools**

These tools overlap but they do not all operate at the same layer. Some execute models directly, others package a runtime behind a convenient local workflow or manage production serving across models and hardware.

| Tool | Main strengths | Typical fit and relationship to other tools |
|---|---|---|
| **llama.cpp** | Runs quantized GGUF language models with a small footprint; supports CPU inference and several GPU backends. | A good choice for local, edge, or resource-constrained inference. It is a runtime, not a model-hosting service by itself. |
| **Ollama** | Simple model download, configuration, and local API workflow. | Good for trying models and building local applications. It is a packaging and serving layer, rather than a single inference kernel; it commonly uses llama.cpp-based runners for GGUF models. |
| **vLLM** | High-throughput GPU serving with continuous batching, PagedAttention, and prefix caching. | Suited to concurrent production LLM requests. It is a serving engine, and can expose an API that applications use directly. |
| **SGLang** | High-throughput LLM serving with request scheduling and optimizations for structured or multi-step generation. | Another production GPU serving option, comparable in role to vLLM; evaluate both with your models and workload. |
| **Hugging Face TGI** | Serves supported text-generation models with production features such as batching and streaming. | A ready-made serving option for supported Hugging Face models; like vLLM and SGLang, it is aimed more at hosted inference than desktop use. |
| **TensorRT-LLM** | NVIDIA-focused model optimization and inference, with performance features for supported NVIDIA hardware. | A strong option when targeting NVIDIA GPUs and willing to use its model preparation and deployment workflow. |
| **ONNX Runtime** | Executes ONNX models across CPU, GPU, and other supported execution providers. | Useful for portable deployment of exported models, including non-LLM workloads; it is not tied to the GGUF format or an LLM-specific serving workflow. |
| **NVIDIA Triton Inference Server** | Hosts and manages inference models behind serving interfaces, with batching and deployment features. | A serving platform rather than one model execution engine: it can serve models through supported backends, such as TensorRT or ONNX Runtime. |
| **Hugging Face Transformers** | Broad model and hardware ecosystem with a straightforward model-loading and generation API. | Convenient for experimentation and custom applications; for high-concurrency production serving, it is often paired with a serving engine such as vLLM or TGI. |

**How they fit together**

* **Runtime vs. serving platform**: llama.cpp, ONNX Runtime, and TensorRT-LLM execute model workloads. vLLM and SGLang combine optimized execution with LLM request serving. Triton manages serving and can use supported runtimes as backends.
* **Convenience layer vs. runtime**: Ollama simplifies obtaining, configuring, and serving models locally. It should not be treated as interchangeable with a particular runtime; the runner depends on the model and supported backend.
* **Model format matters**: GGUF is commonly used with llama.cpp and compatible tools; ONNX Runtime runs ONNX exports. vLLM, SGLang, and TensorRT-LLM each support particular model architectures and weight formats, so check compatibility before choosing.
* **Choose for the workload**: use Ollama for a simple local workflow, llama.cpp for lightweight and quantized local inference, vLLM or SGLang for concurrent GPU serving, TensorRT-LLM for NVIDIA-focused optimization, and ONNX Runtime for portable ONNX deployment. Triton is useful when you need a common serving layer for multiple models or backends.

### More about vLLM

vLLM is a popular open-source LLM inference engine designed for high-throughput serving and efficient GPU memory use. It is especially useful when an application needs to handle many concurrent requests while keeping latency and infrastructure costs under control.

* **Continuous batching**: vLLM dynamically adds and removes requests during generation, keeping the GPU busy instead of waiting for fixed batches to finish.
* **PagedAttention**: It manages the KV cache in paged memory blocks, reducing fragmentation and wasted GPU memory as request lengths vary.
* **Prefix caching**: Shared prompt prefixes are reused instead of recomputed, improving performance for prompts or system instructions that are repeated across requests.
* **Quantization support**: vLLM can run compressed model weights in formats such as FP8 or GPTQ, reducing memory use and potentially improving throughput while trading off some accuracy.
* **OpenAI-compatible API**: It provides familiar chat-completion and text-generation interfaces, making it easier to integrate and switch from hosted services.
* **Production observability**: vLLM exposes metrics for latency, throughput, memory use, cache utilization and request activity, helping operators tune and monitor deployments.

[llm-compressor](https://github.com/vllm-project/llm-compressor) is the production quantization toolkit from the vLLM project. It takes a trained model and reduces precision in a single pass, no retraining required.

```python
recipe = GPTQModifier(
    scheme="W4A16",
    targets="Linear",
    ignore=["lm_head"],
)

oneshot(
    model="model-name",           # HuggingFace model ID
    dataset="dataset-name",       # Calibration dataset
    recipe=recipe,                # Quantization configuration
    output_dir="./output",        # Where to save
    num_calibration_samples=256,  # Samples for calibration
    max_seq_length=4096,          # Sequence length
)
```

[GuideLLM](https://github.com/neuralmagic/guidellm) is a benchmarking tool from the vLLM project for evaluating inference performance. It sends requests at controlled rates and records per-request timing.

[lm_eval](https://github.com/EleutherAI/lm-evaluation-harness) measures **task performance**: how well a model answers on standardized academic benchmarks.



