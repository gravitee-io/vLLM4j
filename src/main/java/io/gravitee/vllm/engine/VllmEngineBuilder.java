/*
 * Copyright © 2015 The Gravitee team (http://gravitee.io)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package io.gravitee.vllm.engine;

import io.gravitee.vllm.binding.VllmException;
import io.gravitee.vllm.platform.PlatformResolver;
import io.gravitee.vllm.platform.VllmBackend;
import io.gravitee.vllm.runtime.PythonRuntime;
import java.lang.foreign.Arena;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Fluent builder for {@link VllmEngine}.
 *
 * <p>Provides auto-detection of the {@code .venv} directory and compute
 * backend when not specified explicitly.
 *
 * <h2>Example</h2>
 * <pre>{@code
 * try (VllmEngine engine = VllmEngine.builder()
 *         .model("Qwen/Qwen3-0.6B")
 *         .dtype("auto")
 *         .build()) {
 *     // ...
 * }
 * }</pre>
 */
public final class VllmEngineBuilder {

  private Path venvPath;
  private String model = "Qwen/Qwen3-0.6B";
  private String dtype = "auto";
  private VllmBackend backend;

  private String tokenizer;
  private String hfConfigPath;

  // Engine configuration (nullable = use vLLM defaults)
  private Double gpuMemoryUtilization;
  private Integer maxModelLen;
  private Integer maxNumSeqs;
  private Integer maxNumBatchedTokens;
  private Boolean enforceEager;
  private Boolean trustRemoteCode;
  private String quantization;
  private Integer blockSize;
  private Boolean enableExtensibleKvCache;
  private Long kvCacheMemoryBytes;
  private Integer seed;
  private Boolean enablePrefixCaching;
  private Boolean enableLora;
  private Integer maxLoras;
  private Integer maxLoraRank;
  private Boolean enableChunkedPrefill;
  private String kvCacheDtype;
  private Boolean enableSleepMode;

  // Distributed inference configuration
  private Integer tensorParallelSize;
  private Integer pipelineParallelSize;
  private String distributedExecutorBackend;

  /** Runtime initialized by {@link #initRuntime()}, reused by {@link #build()}. */
  private PythonRuntime runtime;

  /**
   * Shared arena for all native memory allocations. Must outlive the engine.
   * If not set, the builder creates a {@link Arena#ofAuto()} arena.
   */
  private Arena arena;

  /** Package-private: obtain via {@link VllmEngine#builder()}. */
  VllmEngineBuilder() {}

  /**
   * Sets the absolute path to the uv-managed {@code .venv} directory.
   * When not set, {@link #build()} will auto-detect.
   */
  public VllmEngineBuilder venvPath(Path venvPath) {
    this.venvPath = venvPath;
    return this;
  }

  /** Sets the HuggingFace model id, e.g. {@code "Qwen/Qwen3-0.6B"}. */
  public VllmEngineBuilder model(String model) {
    this.model = model;
    return this;
  }

  /**
   * Loads an already-downloaded model from disk instead of resolving a
   * HuggingFace repo id.
   *
   * <p>vLLM takes the same {@code model} argument for both, so this is
   * {@link #model(String)} with the path validated up front. That validation is
   * the point: HuggingFace treats anything that is not an existing local path
   * as a repo id, so a typo'd or relative path does not fail as "no such
   * directory" — it fails much later, and from the wrong layer, as
   * {@code HFValidationError: Repo id must be in the form 'repo_name' or
   * 'namespace/repo_name'}. Worse, a path that exists but is incomplete sends
   * vLLM to the network for the missing files.
   *
   * <p>Two shapes are accepted:
   * <ul>
   *   <li>A <strong>directory</strong> in HuggingFace format — the usual case.
   *       Must contain {@code config.json}. A snapshot directory from the HF
   *       cache ({@code ~/.cache/huggingface/hub/models--org--name/snapshots/<rev>})
   *       works as-is, symlinked blobs and all. The tokenizer is read from the
   *       same directory unless {@link #tokenizer(String)} says otherwise.</li>
   *   <li>A <strong>regular file</strong>, for single-file formats such as GGUF.
   *       Passed through unvalidated beyond existence — these carry no
   *       {@code config.json}, and vLLM generally needs
   *       {@link #tokenizer(String)} pointed at a repo or directory alongside
   *       it.</li>
   * </ul>
   *
   * <p>Nothing is downloaded for a complete local directory, so this is the
   * path to use in an air-gapped deployment or when the model is baked into an
   * image or mounted volume.
   *
   * @param modelPath directory (or single-file model) to load from
   * @return this
   * @throws VllmException if the path does not exist, or is a directory without
   *                       a {@code config.json}
   */
  public VllmEngineBuilder modelPath(Path modelPath) {
    if (modelPath == null) {
      throw new VllmException("modelPath must not be null");
    }
    Path resolved = modelPath.toAbsolutePath().normalize();

    if (Files.isDirectory(resolved)) {
      if (!Files.isRegularFile(resolved.resolve("config.json"))) {
        throw new VllmException(
          "No config.json in '" +
            resolved +
            "' — not a HuggingFace model directory. For a HF cache entry point at the " +
            "snapshot directory (…/models--org--name/snapshots/<revision>), not at the " +
            "repo root."
        );
      }
    } else if (!Files.isRegularFile(resolved)) {
      throw new VllmException(
        "Model path '" +
          resolved +
          "' does not exist. Pass a HuggingFace repo id to model(String) instead if you " +
          "meant to download it."
      );
    }

    this.model = resolved.toString();
    return this;
  }

  /**
   * Sets an explicit tokenizer id, overriding the model's built-in tokenizer.
   * Recommended for GGUF models where the tokenizer conversion is slow and
   * unreliable — use the base model's tokenizer instead.
   *
   * <p>Example: {@code .tokenizer("Qwen/Qwen3.5-0.8B")}
   */
  public VllmEngineBuilder tokenizer(String tokenizer) {
    this.tokenizer = tokenizer;
    return this;
  }

  /**
   * Sets an explicit HuggingFace config path, overriding the config resolved
   * from the GGUF metadata. Useful when HuggingFace cannot auto-convert the
   * GGUF metadata to a model config.
   *
   * <p>Example: {@code .hfConfigPath("Qwen/Qwen3.5-0.8B")}
   */
  public VllmEngineBuilder hfConfigPath(String hfConfigPath) {
    this.hfConfigPath = hfConfigPath;
    return this;
  }

  /**
   * Sets the torch dtype string, e.g. {@code "auto"} or {@code "float32"}.
   * Defaults to {@code "auto"}.
   */
  public VllmEngineBuilder dtype(String dtype) {
    this.dtype = dtype;
    return this;
  }

  /**
   * Sets the compute backend explicitly. When not set, auto-detected via
   * {@link VllmBackend#detect()}.
   */
  public VllmEngineBuilder backend(VllmBackend backend) {
    this.backend = backend;
    return this;
  }

  /**
   * Sets the fraction of GPU memory to use for model weights and KV cache.
   *
   * <p>Left unset, vLLM picks it: since vLLM 0.34 that is {@code 1.0} on CUDA,
   * where the {@linkplain #enableExtensibleKvCache(boolean) extensible KV cache}
   * sizes the cache from the memory actually free after warmup, and
   * {@code 0.92} elsewhere. Set it when something vLLM does not measure needs
   * device memory: another process on the same GPU, or the CPU side of a
   * unified-memory machine such as Apple Silicon.
   */
  public VllmEngineBuilder gpuMemoryUtilization(double fraction) {
    this.gpuMemoryUtilization = fraction;
    return this;
  }

  /**
   * Overrides the model's maximum context length. Useful for limiting
   * memory usage or supporting longer contexts.
   */
  public VllmEngineBuilder maxModelLen(int maxModelLen) {
    this.maxModelLen = maxModelLen;
    return this;
  }

  /**
   * Sets the maximum number of concurrent sequences (batch size cap).
   */
  public VllmEngineBuilder maxNumSeqs(int maxNumSeqs) {
    this.maxNumSeqs = maxNumSeqs;
    return this;
  }

  /**
   * Sets the maximum number of tokens per batch.
   */
  public VllmEngineBuilder maxNumBatchedTokens(int maxNumBatchedTokens) {
    this.maxNumBatchedTokens = maxNumBatchedTokens;
    return this;
  }

  /**
   * When {@code true}, disables CUDA graphs and uses eager execution.
   * Useful for debugging or when CUDA graphs cause issues.
   */
  public VllmEngineBuilder enforceEager(boolean enforceEager) {
    this.enforceEager = enforceEager;
    return this;
  }

  /**
   * When {@code true}, allows loading models with custom code from
   * HuggingFace Hub. Required for many vision-language models.
   */
  public VllmEngineBuilder trustRemoteCode(boolean trustRemoteCode) {
    this.trustRemoteCode = trustRemoteCode;
    return this;
  }

  /**
   * Sets the quantization method, e.g. {@code "awq"}, {@code "gptq"},
   * {@code "squeezellm"}.
   */
  public VllmEngineBuilder quantization(String quantization) {
    this.quantization = quantization;
    return this;
  }

  /**
   * Sets the KV cache block size, in tokens.
   *
   * <p>vLLM 0.34 raised the CUDA default from 16 to 64; vllm-metal keeps 16.
   * Smaller blocks waste less memory on short sequences and share prefixes at
   * a finer grain under {@link #enablePrefixCaching(boolean) prefix caching};
   * larger ones mean fewer blocks to manage. Some attention backends accept
   * only certain sizes.
   */
  public VllmEngineBuilder blockSize(int blockSize) {
    if (blockSize <= 0) {
      throw new IllegalArgumentException(
        "blockSize must be positive, got " + blockSize
      );
    }
    this.blockSize = blockSize;
    return this;
  }

  /**
   * Turns vLLM's extensible KV cache on or off.
   *
   * <p>With it, vLLM reserves the KV cache address range up front and commits
   * physical pages after warmup, so the cache is sized from the memory that is
   * actually free rather than from a profiling estimate. Left unset, vLLM 0.34
   * enables it on CUDA where the driver supports virtual memory management,
   * and {@link #gpuMemoryUtilization(double)} then defaults to {@code 1.0}.
   * Pass {@code false} to get the estimate-based sizing of earlier versions.
   * Requesting {@code true} on a backend without support (Metal, CPU) fails
   * the engine build.
   */
  public VllmEngineBuilder enableExtensibleKvCache(boolean enable) {
    this.enableExtensibleKvCache = enable;
    return this;
  }

  /**
   * Sizes the KV cache in bytes, per device, instead of from
   * {@link #gpuMemoryUtilization(double)}.
   *
   * <p>A fixed size keeps an engine's footprint the same from one machine to
   * the next, which a JVM sharing the GPU with other work may want. It also
   * turns the {@linkplain #enableExtensibleKvCache(boolean) extensible KV
   * cache} off unless that was asked for explicitly.
   */
  public VllmEngineBuilder kvCacheMemoryBytes(long bytes) {
    if (bytes <= 0) {
      throw new IllegalArgumentException(
        "kvCacheMemoryBytes must be positive, got " + bytes
      );
    }
    this.kvCacheMemoryBytes = bytes;
    return this;
  }

  /**
   * Sets the global random seed for reproducibility.
   */
  public VllmEngineBuilder seed(int seed) {
    this.seed = seed;
    return this;
  }

  /**
   * Enables prefix caching (prompt caching) to reuse KV cache
   * for common prefixes across requests.
   */
  public VllmEngineBuilder enablePrefixCaching(boolean enable) {
    this.enablePrefixCaching = enable;
    return this;
  }

  /**
   * Enables LoRA adapter support.
   */
  public VllmEngineBuilder enableLora(boolean enable) {
    this.enableLora = enable;
    return this;
  }

  /**
   * Sets the maximum number of concurrent LoRA adapters.
   */
  public VllmEngineBuilder maxLoras(int maxLoras) {
    this.maxLoras = maxLoras;
    return this;
  }

  /**
   * Sets the maximum LoRA rank.
   */
  public VllmEngineBuilder maxLoraRank(int maxLoraRank) {
    this.maxLoraRank = maxLoraRank;
    return this;
  }

  /**
   * Enables chunked prefill for long prompts.
   */
  public VllmEngineBuilder enableChunkedPrefill(boolean enable) {
    this.enableChunkedPrefill = enable;
    return this;
  }

  /**
   * Sets the KV cache dtype, e.g. {@code "auto"}, {@code "fp8"}.
   */
  public VllmEngineBuilder kvCacheDtype(String kvCacheDtype) {
    this.kvCacheDtype = kvCacheDtype;
    return this;
  }

  /**
   * Controls whether vLLM's sleep mode is enabled on CUDA.
   *
   * <p>When {@code true} (the default on CUDA), the engine passes
   * {@code enable_sleep_mode=True} to vLLM, which causes GPU memory to be
   * allocated via {@code CuMemAllocator} (cuMemCreate/cuMemMap). This allows
   * {@link VllmEngine#close()} to release GPU memory back to the OS without
   * restarting the process.
   *
   * <p>Set to {@code false} if your vLLM version does not support sleep mode
   * or if you encounter errors related to {@code CuMemAllocator}.
   */
  public VllmEngineBuilder enableSleepMode(boolean enable) {
    this.enableSleepMode = enable;
    return this;
  }

  /**
   * Sets the tensor parallel size (number of GPUs for tensor parallelism).
   *
   * <p>When greater than 1, the engine automatically switches to the V1
   * architecture ({@code vllm.v1.engine.llm_engine.LLMEngine}) and enables
   * multiprocessing ({@code VLLM_ENABLE_V1_MULTIPROCESSING=1}).
   *
   * @param size number of GPUs for tensor parallelism (default: 1)
   */
  public VllmEngineBuilder tensorParallelSize(int size) {
    this.tensorParallelSize = size;
    return this;
  }

  /**
   * Sets the pipeline parallel size (number of pipeline stages).
   *
   * <p>Pipeline parallelism splits the model's layers across multiple GPUs
   * sequentially. Combined with tensor parallelism, the total GPU count is
   * {@code tensorParallelSize × pipelineParallelSize}.
   *
   * @param size number of pipeline stages (default: 1)
   */
  public VllmEngineBuilder pipelineParallelSize(int size) {
    this.pipelineParallelSize = size;
    return this;
  }

  /**
   * Sets the distributed executor backend.
   *
   * <p>Supported values:
   * <ul>
   *   <li>{@code "ray"} — uses Ray actors for GPU workers (requires a
   *       pre-running Ray cluster)</li>
   *   <li>{@code "mp"} — uses Python multiprocessing for GPU workers</li>
   * </ul>
   *
   * <p>When set, the engine automatically switches to the V1 architecture
   * and enables multiprocessing.
   *
   * @param backend the executor backend name
   */
  public VllmEngineBuilder distributedExecutorBackend(String backend) {
    this.distributedExecutorBackend = backend;
    return this;
  }

  /**
   * Sets the shared {@link Arena} for all native memory allocations.
   *
   * <p>The arena must outlive the engine. If not set, the builder creates
   * a {@link Arena#ofAuto()} arena that is garbage-collected when no longer
   * referenced.
   *
   * @param arena the arena to use for native allocations
   * @return this builder (for chaining)
   */
  public VllmEngineBuilder arena(Arena arena) {
    this.arena = arena;
    return this;
  }

  /**
   * Initializes the CPython runtime (and releases the GIL) without loading
   * the model.
   *
   * <p>Call this before any code that needs CPython — for example, a pre-flight
   * {@code GpuMemoryQuery} that calls {@code torch.cuda.mem_get_info()}.
   * A subsequent call to {@link #build()} will reuse the already-initialized
   * runtime instead of creating a new one.
   *
   * <p>Safe to call multiple times; the underlying {@code PythonRuntime} uses
   * an {@link java.util.concurrent.atomic.AtomicBoolean} guard to ensure
   * {@code Py_InitializeEx} is invoked at most once.
   *
   * @return this builder (for chaining)
   * @throws VllmException if no suitable venv can be found or initialization fails
   */
  public VllmEngineBuilder initRuntime() {
    if (runtime == null) {
      Path resolvedVenv = (venvPath != null)
        ? venvPath
        : PythonRuntime.resolveVenv();
      VllmBackend resolvedBackend = (backend != null)
        ? backend
        : PlatformResolver.backend();

      // Set VLLM_ENABLE_V1_MULTIPROCESSING before Py_InitializeEx.
      // CPython reads this at vLLM import time — it must be in the
      // process environment before the interpreter starts.
      PythonRuntime.setEnv(
        "VLLM_ENABLE_V1_MULTIPROCESSING",
        isDistributed() ? "1" : "0"
      );

      runtime = new PythonRuntime(resolvedVenv, resolvedBackend);
    }
    return this;
  }

  /**
   * Constructs a {@link VllmEngine}, initializing the CPython runtime (if not
   * already done via {@link #initRuntime()}) and loading the model.
   *
   * @throws VllmException if no suitable venv can be found or initialization fails
   */
  public VllmEngine build() {
    initRuntime();
    Arena resolvedArena = (arena != null) ? arena : Arena.ofAuto();
    return new VllmEngine(resolvedArena, this);
  }

  // ── Package-private accessors for VllmEngine ────────────────────────────

  String model() {
    return model;
  }

  String dtype() {
    return dtype;
  }

  String tokenizer() {
    return tokenizer;
  }

  String hfConfigPath() {
    return hfConfigPath;
  }

  Double gpuMemoryUtilization() {
    return gpuMemoryUtilization;
  }

  Integer maxModelLen() {
    return maxModelLen;
  }

  Integer maxNumSeqs() {
    return maxNumSeqs;
  }

  Integer maxNumBatchedTokens() {
    return maxNumBatchedTokens;
  }

  Boolean enforceEager() {
    return enforceEager;
  }

  Boolean trustRemoteCode() {
    return trustRemoteCode;
  }

  String quantization() {
    return quantization;
  }

  Integer blockSize() {
    return blockSize;
  }

  Boolean enableExtensibleKvCache() {
    return enableExtensibleKvCache;
  }

  Long kvCacheMemoryBytes() {
    return kvCacheMemoryBytes;
  }

  Integer seed() {
    return seed;
  }

  Boolean enablePrefixCaching() {
    return enablePrefixCaching;
  }

  Boolean enableLora() {
    return enableLora;
  }

  Integer maxLoras() {
    return maxLoras;
  }

  Integer maxLoraRank() {
    return maxLoraRank;
  }

  Boolean enableChunkedPrefill() {
    return enableChunkedPrefill;
  }

  String kvCacheDtype() {
    return kvCacheDtype;
  }

  boolean isSleepModeEnabled() {
    // Default: enabled on CUDA, disabled elsewhere
    if (enableSleepMode != null) return enableSleepMode;
    return PlatformResolver.backend() == VllmBackend.CUDA;
  }

  Integer tensorParallelSize() {
    return tensorParallelSize;
  }

  Integer pipelineParallelSize() {
    return pipelineParallelSize;
  }

  String distributedExecutorBackend() {
    return distributedExecutorBackend;
  }

  /**
   * Returns {@code true} when the configuration requires distributed
   * execution (V1 engine + multiprocessing).
   *
   * <p>Distributed mode is triggered when:
   * <ul>
   *   <li>{@code tensorParallelSize > 1}, or</li>
   *   <li>{@code distributedExecutorBackend} is explicitly set</li>
   * </ul>
   */
  boolean isDistributed() {
    return (
      (tensorParallelSize != null && tensorParallelSize > 1) ||
      distributedExecutorBackend != null
    );
  }
}
