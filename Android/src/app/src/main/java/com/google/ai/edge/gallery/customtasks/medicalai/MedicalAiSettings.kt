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

import android.content.Context
import com.google.ai.edge.gallery.common.HardwareUtils
import com.google.ai.edge.gallery.data.Accelerator

/**
 * Task-level settings. Generator settings that already exist per model (Max tokens = context
 * length, accelerator, temperature, top-k/p) stay in the model's standard settings dialog.
 */
data class MedicalAiSettings(
  /** Name of the selected embedding model in the model manager. */
  val embeddingModelName: String = "",
  /** Longest image side (px) sent to the vision encoders. Lower uses less RAM and time. */
  val imageMaxSide: Int = 768,
  /** Vision tokens per image for the embedder; 0 = model maximum. Changing it requires re-index. */
  val embeddingVisionTokens: Int = 0,
  /** Max input tokens for the embedder; also bounds the passage size used for chunking. */
  val embeddingMaxInputTokens: Int = 512,
  /** CPU is the default on Exynos/Mali, where upstream found vision kernels unreliable. */
  val embeddingAccelerator: Accelerator = defaultEmbeddingAccelerator(),
  /** Number of passages / reference images retrieved. */
  val topK: Int = 4,
  /** Passages below this cosine similarity are not given to the generator. */
  val minSimilarity: Float = 0.30f,
  /** Apply EmbeddingGemma task prompts to queries and documents. Changing requires re-index. */
  val useTaskPrompts: Boolean = true,
  /** Use the knowledge base for descriptions and questions. */
  val useKnowledgeBase: Boolean = true,
  /**
   * Give the generator the user-written labels of look-alike reference images. Off by default:
   * labels can anchor the model on a finding that visual similarity does not establish.
   */
  val includeReferenceLabels: Boolean = false,
  /** Sampling temperature for medical answers; low values keep descriptions conservative. */
  val temperature: Float = 0.3f,
  /** Max tokens generated per answer. */
  val maxOutputTokens: Int = 768,
  /** Keep the generator loaded between questions (faster, ~2-3 GB resident). */
  val keepGeneratorLoaded: Boolean = true,
  /** Release engines when the app goes to the background. */
  val releaseInBackground: Boolean = true,
) {
  companion object {
    val IMAGE_SIDE_OPTIONS = listOf(384, 512, 768, 1024)
    val VISION_TOKEN_OPTIONS = listOf(0, 70, 140, 280)
    val MAX_INPUT_OPTIONS = listOf(256, 512, 1024, 2048)
    val TOP_K_OPTIONS = listOf(2, 3, 4, 6, 8)
    val OUTPUT_TOKEN_OPTIONS = listOf(256, 512, 768, 1024, 1536)
    val TEMPERATURE_OPTIONS = listOf(0.1f, 0.3f, 0.5f, 0.7f, 1.0f)

    fun defaultEmbeddingAccelerator(): Accelerator =
      if (HardwareUtils.isOldMaliGpu()) Accelerator.CPU else Accelerator.GPU
  }
}

class MedicalAiSettingsStore(context: Context) {
  private val prefs = context.getSharedPreferences("medical_ai_settings", Context.MODE_PRIVATE)

  fun load(): MedicalAiSettings {
    val d = MedicalAiSettings()
    return MedicalAiSettings(
      embeddingModelName = prefs.getString("embedding_model", d.embeddingModelName) ?: "",
      imageMaxSide = prefs.getInt("image_max_side", d.imageMaxSide),
      embeddingVisionTokens = prefs.getInt("embedding_vision_tokens", d.embeddingVisionTokens),
      embeddingMaxInputTokens = prefs.getInt("embedding_max_input", d.embeddingMaxInputTokens),
      embeddingAccelerator =
        Accelerator.fromLabel(prefs.getString("embedding_accelerator", null))
          ?: d.embeddingAccelerator,
      topK = prefs.getInt("top_k", d.topK),
      minSimilarity = prefs.getFloat("min_similarity", d.minSimilarity),
      useTaskPrompts = prefs.getBoolean("task_prompts", d.useTaskPrompts),
      useKnowledgeBase = prefs.getBoolean("use_kb", d.useKnowledgeBase),
      includeReferenceLabels = prefs.getBoolean("reference_labels", d.includeReferenceLabels),
      temperature = prefs.getFloat("temperature", d.temperature),
      maxOutputTokens = prefs.getInt("max_output", d.maxOutputTokens),
      keepGeneratorLoaded = prefs.getBoolean("keep_generator", d.keepGeneratorLoaded),
      releaseInBackground = prefs.getBoolean("release_background", d.releaseInBackground),
    )
  }

  fun save(s: MedicalAiSettings) {
    prefs
      .edit()
      .putString("embedding_model", s.embeddingModelName)
      .putInt("image_max_side", s.imageMaxSide)
      .putInt("embedding_vision_tokens", s.embeddingVisionTokens)
      .putInt("embedding_max_input", s.embeddingMaxInputTokens)
      .putString("embedding_accelerator", s.embeddingAccelerator.label)
      .putInt("top_k", s.topK)
      .putFloat("min_similarity", s.minSimilarity)
      .putBoolean("task_prompts", s.useTaskPrompts)
      .putBoolean("use_kb", s.useKnowledgeBase)
      .putBoolean("reference_labels", s.includeReferenceLabels)
      .putFloat("temperature", s.temperature)
      .putInt("max_output", s.maxOutputTokens)
      .putBoolean("keep_generator", s.keepGeneratorLoaded)
      .putBoolean("release_background", s.releaseInBackground)
      .apply()
  }
}
