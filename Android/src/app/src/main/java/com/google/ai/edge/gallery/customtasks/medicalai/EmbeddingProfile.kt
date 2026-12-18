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

import java.io.File

/**
 * The embedding model plus the settings that affect its vectors. Its [textKey] and [imageKey] tag
 * every stored vector, so vectors from different models or settings are never compared. Shared by
 * the screen and the background import worker so both produce identical keys.
 */
class EmbeddingProfile(
  val choice: EmbeddingChoice,
  val facts: EmbeddingModelFacts,
  val settings: MedicalAiSettings,
) {
  private val fileTag = "${File(choice.path).name}:${File(choice.path).length()}"

  /** Vision tokens per image actually used (explicit, so vectors are reproducible). */
  val visionTokens: Int? =
    if (!facts.supportsVision) null
    else {
      val max = facts.maxVisionTokenBudget
      when {
        settings.embeddingVisionTokens > 0 && max > 0 -> minOf(settings.embeddingVisionTokens, max)
        settings.embeddingVisionTokens > 0 -> settings.embeddingVisionTokens
        max > 0 -> max
        else -> null
      }
    }

  val textKey: String = "$fileTag|tp=${settings.useTaskPrompts}"
  val imageKey: String? = if (facts.supportsVision) "$fileTag|vt=${visionTokens ?: "default"}" else null

  /** Passage size that fits the embedding model's input window (≈3 characters per token). */
  val maxPassageChars: Int
    get() = (settings.embeddingMaxInputTokens * 3 - 80).coerceIn(300, 1600)

  fun spec(ignoreMemory: Boolean) =
    EmbedderSpec(
      modelName = choice.label,
      modelPath = choice.path,
      accelerator = settings.embeddingAccelerator,
      maxInputTokens = settings.embeddingMaxInputTokens,
      visionTokensPerImage = visionTokens,
      ignoreMemoryCheck = ignoreMemory,
    )
}
