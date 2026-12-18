/*
 * Copyright 2026 Google LLC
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

package com.google.ai.edge.gallery.customtasks.medicalai

import android.content.ComponentCallbacks2
import android.content.Context
import android.content.res.Configuration
import android.util.Log
import com.google.ai.edge.gallery.data.Accelerator
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.EmbeddingEngine
import com.google.ai.edge.litertlm.EmbeddingEngineConfig
import com.google.ai.edge.litertlm.EmbeddingOptions
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.InputData
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.ModelInfo
import com.google.ai.edge.litertlm.SamplerConfig
import java.io.File
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.sqrt
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

private const val TAG = "AGMedicalEngines"

/** What the embedding model's metadata says about itself. */
data class EmbeddingModelFacts(
  val dimension: Int?,
  val supportsVision: Boolean,
  val maxVisionTokenBudget: Int,
  val maxContextTokens: Int,
)

/** What the generative model's metadata says about itself. */
data class GeneratorModelFacts(val supportsVision: Boolean, val maxContextTokens: Int)

/** Everything needed to (re)create the embedding engine. Equal specs reuse the loaded engine. */
data class EmbedderSpec(
  val modelName: String,
  val modelPath: String,
  val accelerator: Accelerator,
  val maxInputTokens: Int,
  val visionTokensPerImage: Int?,
  val ignoreMemoryCheck: Boolean = false,
) {
  val key: String
    get() = "$modelPath|${accelerator.label}|$maxInputTokens|$visionTokensPerImage"
}

/** Everything needed to (re)create the generative engine. Equal specs reuse the loaded engine. */
data class GeneratorSpec(
  val modelName: String,
  val modelPath: String,
  val accelerator: Accelerator,
  val visionAccelerator: Accelerator,
  val maxTokens: Int,
  val enableVision: Boolean,
  val topK: Int,
  val topP: Float,
  val temperature: Float,
  val ignoreMemoryCheck: Boolean = false,
) {
  val key: String
    get() =
      "$modelPath|${accelerator.label}|${visionAccelerator.label}|$maxTokens|$enableVision"
}

/** Which engine is resident right now; shown in the UI. */
sealed interface EngineState {
  data object Idle : EngineState

  data class Loading(val label: String) : EngineState

  data class EmbedderReady(val modelName: String, val backend: String, val note: String?) :
    EngineState

  data class GeneratorReady(val modelName: String, val backend: String, val note: String?) :
    EngineState
}

/** Text embedding requests distinguish queries from documents (EmbeddingGemma task prompts). */
enum class TextRole {
  QUERY,
  DOCUMENT,
}

/** Operations available while the embedding engine is held. */
interface EmbedderHandle {
  val facts: EmbeddingModelFacts

  fun embedText(text: String, role: TextRole, title: String? = null): FloatArray

  fun embedImage(encodedImage: ByteArray): FloatArray
}

/**
 * Owns the LiteRT-LM engines used by the Medical AI task and enforces a single-resident-engine
 * policy for 6 GB devices: the embedding engine is always closed before the generative engine is
 * initialised, and vice versa. All engine access is serialised through one mutex.
 */
object MedicalEngineCoordinator {
  private val mutex = Mutex()

  private var appContext: Context? = null
  @Volatile private var releaseInBackground: Boolean = true

  private var embedder: LoadedEmbedder? = null
  private var generator: LoadedGenerator? = null

  private val _state = MutableStateFlow<EngineState>(EngineState.Idle)
  val state: StateFlow<EngineState> = _state.asStateFlow()

  /** Whether the EmbeddingGemma "task: … | query:" / "title: … | text:" prompts are applied. */
  @Volatile var useTaskPrompts: Boolean = true

  private class LoadedEmbedder(
    val spec: EmbedderSpec,
    val engine: EmbeddingEngine,
    val facts: EmbeddingModelFacts,
    val backendLabel: String,
    val note: String?,
  )

  private class LoadedGenerator(
    val spec: GeneratorSpec,
    val engine: Engine,
    val facts: GeneratorModelFacts,
    val backendLabel: String,
    val note: String?,
  )

  private val trimCallbacks =
    object : ComponentCallbacks2 {
      override fun onTrimMemory(level: Int) {
        // On API 34+ only UI_HIDDEN and BACKGROUND are delivered; both mean the user left the app.
        @Suppress("DEPRECATION")
        if (releaseInBackground && level >= ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) {
          // Never block the main thread or interrupt a running job.
          if (mutex.tryLock()) {
            try {
              Log.i(TAG, "onTrimMemory($level): releasing idle engines")
              closeAllLocked()
            } finally {
              mutex.unlock()
            }
          }
        }
      }

      override fun onConfigurationChanged(newConfig: Configuration) {}

      @Deprecated("Deprecated in Java")
      override fun onLowMemory() {
        onTrimMemory(ComponentCallbacks2.TRIM_MEMORY_COMPLETE)
      }
    }

  fun attach(context: Context, releaseWhenBackgrounded: Boolean) {
    releaseInBackground = releaseWhenBackgrounded
    if (appContext == null) {
      val app = context.applicationContext
      appContext = app
      app.registerComponentCallbacks(trimCallbacks)
    }
  }

  fun setReleaseWhenBackgrounded(value: Boolean) {
    releaseInBackground = value
  }

  /** Closes whatever engine is resident. Waits for an in-flight job to finish or be cancelled. */
  suspend fun releaseAll() {
    withContext(Dispatchers.IO) { mutex.withLock { closeAllLocked() } }
  }

  /**
   * Closes the embedding engine if it is the resident one (background imports call this when they
   * finish, so a generator the user kept loaded is left alone).
   */
  suspend fun releaseEmbedder() {
    withContext(Dispatchers.IO) { mutex.withLock { if (embedder != null) closeAllLocked() } }
  }

  /** Reads model metadata without creating an engine (cheap; no weights are loaded). */
  fun inspectEmbeddingModel(modelPath: String): EmbeddingModelFacts {
    if (!File(modelPath).isFile) throw MissingModelException("Model file not found: $modelPath")
    try {
      ModelInfo.from(modelPath).use { info ->
        if (info !is ModelInfo.Embedding) {
          val kind = if (info is ModelInfo.Llm) "a generative LLM" else "not an embedding model"
          throw IncompatibleModelException(
            "${File(modelPath).name} is $kind. Select an embedding model such as " +
              "EmbeddingGemma BioMed Text-Vision for retrieval."
          )
        }
        return EmbeddingModelFacts(
          dimension = info.dimension(),
          supportsVision = info.inputModalities().vision,
          maxVisionTokenBudget = info.maxVisionTokenBudget(),
          maxContextTokens = info.maxContextTokens(),
        )
      }
    } catch (e: MedicalAiException) {
      throw e
    } catch (e: Exception) {
      throw IncompatibleModelException(
        "Could not read ${File(modelPath).name} as a LiteRT-LM model: ${e.message}",
        e,
      )
    }
  }

  fun inspectGeneratorModel(modelPath: String): GeneratorModelFacts {
    if (!File(modelPath).isFile) throw MissingModelException("Model file not found: $modelPath")
    try {
      ModelInfo.from(modelPath).use { info ->
        if (info is ModelInfo.Embedding) {
          throw IncompatibleModelException(
            "${File(modelPath).name} is an embedding model and cannot generate text. Select a " +
              "generative vision model such as Gemma 4 E2B IT."
          )
        }
        return GeneratorModelFacts(
          supportsVision = info.inputModalities().vision,
          maxContextTokens = info.maxContextTokens(),
        )
      }
    } catch (e: MedicalAiException) {
      throw e
    } catch (e: Exception) {
      // `.task` bundles and older files may not expose metadata; let the engine decide later.
      Log.w(TAG, "ModelInfo unavailable for $modelPath: ${e.message}")
      return GeneratorModelFacts(supportsVision = true, maxContextTokens = 0)
    }
  }

  /** Runs [block] with the embedding engine loaded (unloading the generator first if needed). */
  suspend fun <T> withEmbedder(context: Context, spec: EmbedderSpec, block: suspend (EmbedderHandle) -> T): T =
    withContext(Dispatchers.IO) {
      mutex.withLock {
        val loaded = ensureEmbedderLocked(context, spec)
        val handle =
          object : EmbedderHandle {
            override val facts: EmbeddingModelFacts = loaded.facts

            override fun embedText(text: String, role: TextRole, title: String?): FloatArray {
              val prompt =
                if (!useTaskPrompts) text
                else
                  when (role) {
                    TextRole.QUERY -> "task: search result | query: $text"
                    TextRole.DOCUMENT -> "title: ${title?.ifBlank { null } ?: "none"} | text: $text"
                  }
              return runEmbedding(loaded, listOf(InputData.Text(prompt)), "text")
            }

            override fun embedImage(encodedImage: ByteArray): FloatArray {
              if (!loaded.facts.supportsVision) {
                throw IncompatibleModelException(
                  "${loaded.spec.modelName} has no vision encoder, so it cannot embed images. Use " +
                    "a text-vision embedding model for image similarity search."
                )
              }
              return runEmbedding(loaded, listOf(InputData.Image(encodedImage)), "image")
            }
          }
        block(handle)
      }
    }

  /**
   * Generates a response with the generative engine (unloading the embedder first if needed).
   * [onPartial] receives the accumulated text as it streams. Cancelling the coroutine stops decoding.
   */
  suspend fun generate(
    context: Context,
    spec: GeneratorSpec,
    systemPrompt: String,
    contents: List<Content>,
    maxOutputTokens: Int,
    keepLoaded: Boolean,
    onPartial: (String) -> Unit,
  ): String =
    withContext(Dispatchers.IO) {
      mutex.withLock {
        val loaded = ensureGeneratorLocked(context, spec)
        val conversation =
          try {
            loaded.engine.createConversation(
              ConversationConfig(
                samplerConfig =
                  SamplerConfig(
                    topK = spec.topK,
                    topP = spec.topP.toDouble(),
                    temperature = spec.temperature.toDouble(),
                  ),
                systemInstruction = Contents.of(systemPrompt),
              )
            )
          } catch (e: Exception) {
            throw InferenceException("Could not start a conversation: ${e.message}", e)
          }
        try {
          val builder = StringBuilder()
          suspendCancellableCoroutine<String> { cont ->
            cont.invokeOnCancellation {
              try {
                conversation.cancelProcess()
              } catch (e: Exception) {
                Log.w(TAG, "cancelProcess failed: ${e.message}")
              }
            }
            val extraContext: Map<String, Any> = mapOf("enable_thinking" to false)
            conversation.sendMessageAsync(
              Contents.of(contents),
              object : MessageCallback {
                override fun onMessage(message: Message) {
                  builder.append(message.toString())
                  onPartial(builder.toString())
                }

                override fun onDone() {
                  if (cont.isActive) cont.resume(builder.toString())
                }

                override fun onError(throwable: Throwable) {
                  if (!cont.isActive) return
                  if (throwable is java.util.concurrent.CancellationException) {
                    cont.resume(builder.toString())
                  } else {
                    cont.resumeWithException(
                      InferenceException(describeRuntimeError(throwable), throwable)
                    )
                  }
                }
              },
              extraContext,
              maxOutputToken = maxOutputTokens,
            )
          }
        } finally {
          try {
            conversation.close()
          } catch (e: Exception) {
            Log.w(TAG, "conversation.close failed: ${e.message}")
          }
          if (!keepLoaded) closeAllLocked()
        }
      }
    }

  // ---------------------------------------------------------------------------------------------
  // Internals. All functions below must be called with [mutex] held.

  private fun ensureEmbedderLocked(context: Context, spec: EmbedderSpec): LoadedEmbedder {
    embedder?.let { if (it.spec.key == spec.key) return it }
    // Requirement: never keep both engines resident on a 6 GB device.
    closeAllLocked()

    val facts = inspectEmbeddingModel(spec.modelPath)
    val fileBytes = File(spec.modelPath).length()
    if (!spec.ignoreMemoryCheck) {
      val estimate =
        MemoryGuard.estimateEmbedder(context, spec.modelName, fileBytes, spec.accelerator)
      if (estimate.verdict == MemoryEstimate.Verdict.INSUFFICIENT) {
        throw InsufficientMemoryException(estimate)
      }
    }
    val maxInput =
      if (facts.maxContextTokens > 0) minOf(spec.maxInputTokens, facts.maxContextTokens)
      else spec.maxInputTokens
    val visionTokens =
      if (!facts.supportsVision) null
      else
        spec.visionTokensPerImage?.let { requested ->
          if (facts.maxVisionTokenBudget > 0) minOf(requested, facts.maxVisionTokenBudget)
          else requested
        }

    _state.value = EngineState.Loading("Loading embedding model ${spec.modelName}…")
    val attempts =
      if (spec.accelerator == Accelerator.GPU) listOf(Accelerator.GPU, Accelerator.CPU)
      else listOf(Accelerator.CPU)
    var lastError: Throwable? = null
    var note: String? = null
    for (accel in attempts) {
      var engine: EmbeddingEngine? = null
      try {
        val backend = backendFor(context, accel)
        engine =
          EmbeddingEngine(
            EmbeddingEngineConfig(
              modelPath = spec.modelPath,
              backend = backend,
              visionBackend = if (facts.supportsVision) backendFor(context, accel) else null,
              audioBackend = null,
              cacheDir = embedderCacheDir(context, maxInput, visionTokens),
              maxInputLength = maxInput,
              visionTokensPerImage = visionTokens,
            )
          )
        engine.initialize()
        val loaded = LoadedEmbedder(spec, engine, facts, accel.label, note)
        embedder = loaded
        _state.value = EngineState.EmbedderReady(spec.modelName, accel.label, note)
        Log.i(TAG, "Embedding engine ready on ${accel.label} (maxInput=$maxInput, vt=$visionTokens)")
        return loaded
      } catch (t: Throwable) {
        lastError = t
        try {
          engine?.close()
        } catch (ignored: Throwable) {}
        Log.w(TAG, "Embedding engine init on ${accel.label} failed", t)
        if (accel == Accelerator.GPU) {
          note =
            "GPU (Mali) initialisation failed (${shortMessage(t)}); running the embedder on CPU."
        }
      }
    }
    _state.value = EngineState.Idle
    throw EngineInitException(
      "Could not start ${spec.modelName}: ${shortMessage(lastError)}. If this file was not " +
        "exported for LiteRT-LM embedding, it is not compatible.",
      lastError,
    )
  }

  private fun ensureGeneratorLocked(context: Context, spec: GeneratorSpec): LoadedGenerator {
    generator?.let { if (it.spec.key == spec.key) return it }
    // Requirement: unload the embedding engine before initialising the generative engine.
    closeAllLocked()

    val facts = inspectGeneratorModel(spec.modelPath)
    if (spec.enableVision && !facts.supportsVision) {
      throw IncompatibleModelException(
        "${spec.modelName} does not include a vision encoder, so it cannot read images. Select a " +
          "vision-capable model (for example Gemma 4 E2B IT) or remove the image."
      )
    }
    val maxTokens =
      if (facts.maxContextTokens > 0) minOf(spec.maxTokens, facts.maxContextTokens)
      else spec.maxTokens
    if (!spec.ignoreMemoryCheck) {
      val estimate =
        MemoryGuard.estimateGenerator(
          context = context,
          modelName = spec.modelName,
          modelFileBytes = File(spec.modelPath).length(),
          maxTokens = maxTokens,
          accelerator = spec.accelerator,
          withVision = spec.enableVision,
        )
      if (estimate.verdict == MemoryEstimate.Verdict.INSUFFICIENT) {
        throw InsufficientMemoryException(estimate)
      }
    }

    _state.value = EngineState.Loading("Loading ${spec.modelName}…")
    // Try the configured backends first, then degrade towards CPU. Mali GPUs lack some ops that
    // vision encoders use, so the vision backend gets its own CPU fallback.
    val attempts = buildList {
      add(spec.accelerator to spec.visionAccelerator)
      if (spec.enableVision && spec.visionAccelerator != Accelerator.CPU) {
        add(spec.accelerator to Accelerator.CPU)
      }
      if (spec.accelerator != Accelerator.CPU) add(Accelerator.CPU to Accelerator.CPU)
    }.distinct()
    var lastError: Throwable? = null
    val failures = mutableListOf<String>()
    for ((main, vision) in attempts) {
      var engine: Engine? = null
      try {
        engine =
          Engine(
            EngineConfig(
              modelPath = spec.modelPath,
              backend = backendFor(context, main),
              visionBackend = if (spec.enableVision) backendFor(context, vision) else null,
              audioBackend = null,
              maxNumTokens = maxTokens,
              maxNumImages = if (spec.enableVision) 1 else null,
            )
          )
        engine.initialize()
        val label = if (spec.enableVision) "${main.label} + vision ${vision.label}" else main.label
        val note =
          if (failures.isEmpty()) null
          else "Fell back to $label because: ${failures.joinToString("; ")}"
        val loaded = LoadedGenerator(spec, engine, facts, label, note)
        generator = loaded
        _state.value = EngineState.GeneratorReady(spec.modelName, label, note)
        Log.i(TAG, "Generator ready on $label (maxTokens=$maxTokens)")
        return loaded
      } catch (t: Throwable) {
        lastError = t
        try {
          engine?.close()
        } catch (ignored: Throwable) {}
        val label = if (spec.enableVision) "${main.label}/vision ${vision.label}" else main.label
        failures += "$label: ${shortMessage(t)}"
        Log.w(TAG, "Generator init on $label failed", t)
      }
    }
    _state.value = EngineState.Idle
    throw EngineInitException(
      "Could not start ${spec.modelName}. Tried ${failures.joinToString("; ")}. The file may be " +
        "corrupted, built for a different LiteRT-LM version, or need more RAM than is free.",
      lastError,
    )
  }

  private fun runEmbedding(loaded: LoadedEmbedder, inputs: List<InputData>, kind: String): FloatArray {
    val raw =
      try {
        loaded.engine.computeEmbedding(inputs, EmbeddingOptions(normalize = true)).embedding
      } catch (e: Exception) {
        throw InferenceException("The $kind embedding failed: ${describeRuntimeError(e)}", e)
      }
    if (raw.isEmpty()) throw InferenceException("The embedding model returned an empty vector.")
    var norm = 0.0
    for (v in raw) {
      if (!v.isFinite()) throw InferenceException("The embedding model returned non-finite values.")
      norm += v * v
    }
    if (norm == 0.0) throw InferenceException("The embedding model returned a zero vector.")
    val inv = (1.0 / sqrt(norm)).toFloat()
    return FloatArray(raw.size) { raw[it] * inv }
  }

  private fun closeAllLocked() {
    embedder?.let {
      try {
        it.engine.close()
      } catch (e: Throwable) {
        Log.w(TAG, "Closing embedding engine failed: ${e.message}")
      }
    }
    embedder = null
    generator?.let {
      try {
        it.engine.close()
      } catch (e: Throwable) {
        Log.w(TAG, "Closing generative engine failed: ${e.message}")
      }
    }
    generator = null
    _state.value = EngineState.Idle
  }

  private fun backendFor(context: Context, accelerator: Accelerator): Backend =
    when (accelerator) {
      Accelerator.CPU -> Backend.CPU()
      Accelerator.GPU -> Backend.GPU()
      Accelerator.NPU,
      Accelerator.TPU -> Backend.NPU(nativeLibraryDir = context.applicationInfo.nativeLibraryDir)
    }

  /** Separate compiled-program caches per signature, as upstream Smart Album does. */
  private fun embedderCacheDir(context: Context, maxInput: Int, visionTokens: Int?): String {
    val dir = File(context.cacheDir, "medical_ai_embedder/t${maxInput}_v${visionTokens ?: 0}")
    dir.mkdirs()
    return dir.absolutePath
  }

  private fun shortMessage(t: Throwable?): String =
    (t?.message ?: t?.javaClass?.simpleName ?: "unknown error").lineSequence().first().take(200)

  private fun describeRuntimeError(t: Throwable): String {
    val msg = shortMessage(t)
    return when {
      msg.contains("OpenCL", true) || msg.contains("delegate", true) || msg.contains("GPU", true) ->
        "$msg (the GPU path rejected an operation; switch the accelerator to CPU in the model settings)"
      msg.contains("token", true) && msg.contains("max", true) ->
        "$msg (the prompt exceeded the context length; raise Max tokens or reduce retrieved passages)"
      else -> msg
    }
  }

  /** Makes sure a coroutine-cancelled indexing loop stops between items. */
  suspend fun checkActive() {
    kotlin.coroutines.coroutineContext.ensureActive()
  }
}
