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
import android.util.Log
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.MedicalServices
import androidx.compose.runtime.Composable
import com.google.ai.edge.gallery.R
import com.google.ai.edge.gallery.customtasks.common.CustomTask
import com.google.ai.edge.gallery.customtasks.common.CustomTaskData
import com.google.ai.edge.gallery.data.BuiltInTaskId
import com.google.ai.edge.gallery.data.Category
import com.google.ai.edge.gallery.data.Model
import com.google.ai.edge.gallery.data.Task
import com.google.ai.edge.litertlm.Contents
import dagger.hilt.android.qualifiers.ApplicationContext
import javax.inject.Inject
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch

private const val TAG = "AGMedicalAiTask"

/** Marker stored in [Model.instance]; the engines themselves live in [MedicalEngineCoordinator]. */
data class MedicalAiSession(val modelPath: String)

/**
 * Medical AI: multimodal RAG over local medical documents and reference images, combining a
 * LiteRT-LM embedding model (retrieval) with a LiteRT-LM generative vision model (descriptions and
 * answers). The task's selectable models are the generative models; the embedding model is chosen
 * inside the task from the models already downloaded or imported in the model manager.
 *
 * Engines are loaded lazily and never at the same time, so initialisation here only validates the
 * file. This keeps peak RAM to one model on 6 GB devices.
 */
class MedicalAiTask @Inject constructor(@ApplicationContext private val context: Context) :
  CustomTask {
  override val task: Task =
    Task(
      id = BuiltInTaskId.MEDICAL_AI,
      label = context.getString(R.string.medical_ai_task_label),
      category = Category.LLM,
      icon = Icons.Outlined.MedicalServices,
      description = context.getString(R.string.medical_ai_task_description),
      shortDescription = context.getString(R.string.medical_ai_task_short_description),
      models = mutableListOf(),
      newFeature = true,
      useThemeColor = true,
    )

  override val keepModelAlive: Boolean = false

  override fun initializeModelFn(
    context: Context,
    coroutineScope: CoroutineScope,
    model: Model,
    systemInstruction: Contents?,
    onDone: (String) -> Unit,
  ) {
    coroutineScope.launch(Dispatchers.IO) {
      try {
        val path = model.getPath(context)
        // Validates that the file exists and is a generative (not embedding) LiteRT-LM model.
        MedicalEngineCoordinator.inspectGeneratorModel(path)
        // Settings such as Max tokens or the accelerator may have changed; drop stale engines.
        MedicalEngineCoordinator.releaseAll()
        model.instance = MedicalAiSession(path)
        onDone("")
      } catch (e: MedicalAiException) {
        onDone(e.message ?: e.title)
      } catch (e: Throwable) {
        Log.e(TAG, "Model validation failed", e)
        onDone(e.message ?: "Could not open the model file.")
      }
    }
  }

  override fun cleanUpModelFn(
    context: Context,
    coroutineScope: CoroutineScope,
    model: Model,
    onDone: () -> Unit,
  ) {
    coroutineScope.launch(Dispatchers.IO) {
      try {
        MedicalEngineCoordinator.releaseAll()
      } catch (e: Throwable) {
        Log.w(TAG, "Releasing engines failed: ${e.message}")
      }
      model.instance = null
      onDone()
    }
  }

  @Composable
  override fun MainScreen(data: Any) {
    val taskData = data as CustomTaskData
    MedicalAiScreen(
      modelManagerViewModel = taskData.modelManagerViewModel,
      bottomPadding = taskData.bottomPadding,
    )
  }
}
