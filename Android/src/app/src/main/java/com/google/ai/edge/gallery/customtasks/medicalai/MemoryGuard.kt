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

import android.app.ActivityManager
import android.content.Context
import com.google.ai.edge.gallery.data.Accelerator

private const val MB = 1024L * 1024L

/** Point-in-time view of system memory, from [ActivityManager.MemoryInfo]. */
data class MemorySnapshot(
  val totalMb: Long,
  val availableMb: Long,
  val thresholdMb: Long,
  val lowMemory: Boolean,
)

/**
 * Rough RAM requirement for loading a model, compared against what the system reports as available.
 *
 * These are heuristics, not measurements: CPU weights are memory-mapped (pages can be reclaimed and
 * re-read from flash), whereas GPU weights on Mali live in shared system RAM and cannot be paged.
 */
data class MemoryEstimate(
  val what: String,
  val requiredMb: Long,
  val availableMb: Long,
  val verdict: Verdict,
) {
  enum class Verdict {
    OK,
    TIGHT,
    INSUFFICIENT,
  }

  fun describe(): String =
    "$what needs roughly $requiredMb MB of free RAM (estimate), and Android reports " +
      "$availableMb MB available. Close other apps, lower the context length (Max tokens) in the " +
      "model settings, use a smaller image resolution, or switch the accelerator to CPU. You can " +
      "also try anyway: if memory runs out Android may close the app, but no data is lost."
}

object MemoryGuard {
  /**
   * Memory that Android can typically reclaim (page cache, zram) on top of `availMem` before the
   * low-memory killer targets the foreground app. Deliberately conservative.
   */
  private const val RECLAIM_ALLOWANCE_MB = 600L

  /** Runtime, activations, tokenizer and JNI overhead not covered by the weights. */
  private const val RUNTIME_OVERHEAD_MB = 350L

  /** Conservative KV-cache cost per context token for ~2B-4B effective-parameter Gemma models. */
  private const val KV_MB_PER_TOKEN = 0.1

  fun snapshot(context: Context): MemorySnapshot {
    val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
    val info = ActivityManager.MemoryInfo()
    am.getMemoryInfo(info)
    return MemorySnapshot(
      totalMb = info.totalMem / MB,
      availableMb = info.availMem / MB,
      thresholdMb = info.threshold / MB,
      lowMemory = info.lowMemory,
    )
  }

  fun estimateGenerator(
    context: Context,
    modelName: String,
    modelFileBytes: Long,
    maxTokens: Int,
    accelerator: Accelerator,
    withVision: Boolean,
  ): MemoryEstimate {
    val fileMb = modelFileBytes / MB
    // GPU: weights are uploaded into (shared) RAM. CPU: weights are mmapped; the resident set during
    // decoding is typically well below the file size.
    val weightsMb = if (accelerator == Accelerator.GPU) (fileMb * 1.05).toLong() else fileMb * 6 / 10
    val kvMb = (maxTokens * KV_MB_PER_TOKEN).toLong()
    val visionMb = if (withVision) 250L else 0L
    return verdict(context, "Loading $modelName", weightsMb + kvMb + visionMb + RUNTIME_OVERHEAD_MB)
  }

  fun estimateEmbedder(
    context: Context,
    modelName: String,
    modelFileBytes: Long,
    accelerator: Accelerator,
  ): MemoryEstimate {
    val fileMb = modelFileBytes / MB
    val weightsMb = if (accelerator == Accelerator.GPU) (fileMb * 1.1).toLong() else fileMb * 8 / 10
    return verdict(context, "Loading $modelName", weightsMb + 200L)
  }

  private fun verdict(context: Context, what: String, requiredMb: Long): MemoryEstimate {
    val snap = snapshot(context)
    val available = snap.availableMb
    val verdict =
      when {
        requiredMb > available + RECLAIM_ALLOWANCE_MB -> MemoryEstimate.Verdict.INSUFFICIENT
        requiredMb > available -> MemoryEstimate.Verdict.TIGHT
        else -> MemoryEstimate.Verdict.OK
      }
    return MemoryEstimate(what, requiredMb, available, verdict)
  }
}
