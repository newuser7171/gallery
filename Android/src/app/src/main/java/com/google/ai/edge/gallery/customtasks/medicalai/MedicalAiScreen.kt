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

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.AddPhotoAlternate
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.Delete
import androidx.compose.material.icons.outlined.Description
import androidx.compose.material.icons.outlined.ImageSearch
import androidx.compose.material.icons.outlined.NoteAdd
import androidx.compose.material.icons.outlined.QuestionAnswer
import androidx.compose.material.icons.outlined.Search
import androidx.compose.material.icons.outlined.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.hilt.navigation.compose.hiltViewModel
import coil.compose.AsyncImage
import com.google.ai.edge.gallery.data.Accelerator
import com.google.ai.edge.gallery.data.BuiltInTaskId
import com.google.ai.edge.gallery.data.ModelDownloadStatusType
import com.google.ai.edge.gallery.ui.common.MarkdownText
import com.google.ai.edge.gallery.ui.modelmanager.ModelManagerViewModel
import java.io.File

private enum class MedicalTab(val label: String) {
  ANALYZE("Analyze"),
  KNOWLEDGE("Knowledge"),
  SETTINGS("Settings"),
}

private const val SIMILARITY_EXPLANATION =
  "Similarity is the cosine similarity between embeddings (how alike two items look to the " +
    "embedding model). It is not a probability, not diagnostic confidence, and not evidence that " +
    "the same finding is present."

@Composable
fun MedicalAiScreen(
  modelManagerViewModel: ModelManagerViewModel,
  bottomPadding: Dp,
  viewModel: MedicalAiViewModel = hiltViewModel(),
) {
  val context = LocalContext.current
  val mmState by modelManagerViewModel.uiState.collectAsState()
  val state by viewModel.uiState.collectAsState()
  val engineState by viewModel.engineState.collectAsState()
  var tab by rememberSaveable { mutableStateOf(MedicalTab.ANALYZE) }

  // The task's selected model is the generative model; config changes (Max tokens, accelerator)
  // bump configValuesUpdateTrigger.
  val selectedModel = mmState.selectedModel
  LaunchedEffect(selectedModel.name, mmState.configValuesUpdateTrigger) {
    viewModel.setGeneratorModel(selectedModel)
  }

  // Embedding models come from the existing model manager (downloaded or imported).
  LaunchedEffect(mmState.modelDownloadStatus, mmState.tasks) {
    val smartAlbumModels =
      modelManagerViewModel.getTaskById(BuiltInTaskId.SMART_ALBUM)?.models.orEmpty().map { it.name }.toSet()
    val choices =
      modelManagerViewModel
        .getAllModels()
        .filter { m ->
          (m.name in smartAlbumModels || m.name.contains("embedding", ignoreCase = true)) &&
            mmState.modelDownloadStatus[m.name]?.status == ModelDownloadStatusType.SUCCEEDED
        }
        .map { m -> EmbeddingChoice(m.name, m.displayName.ifEmpty { m.name }, m.getPath(context)) }
    viewModel.setEmbeddingChoices(choices)
  }

  Column(modifier = Modifier.fillMaxSize().padding(bottom = bottomPadding)) {
    DisclaimerBanner()
    Row(
      modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 4.dp),
      horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
      for (t in MedicalTab.entries) {
        FilterChip(selected = tab == t, onClick = { tab = t }, label = { Text(t.label) })
      }
    }
    if (state.busy) BusyBar(state, onStop = viewModel::stop)
    state.notice?.let { NoticeCard(it, onDismiss = viewModel::dismissNotice) }
    when (tab) {
      MedicalTab.ANALYZE -> AnalyzeTab(state, viewModel)
      MedicalTab.KNOWLEDGE -> KnowledgeTab(state, viewModel)
      MedicalTab.SETTINGS -> SettingsTab(state, engineState, viewModel)
    }
  }

  state.error?.let { err ->
    AlertDialog(
      onDismissRequest = viewModel::dismissError,
      icon = { Icon(Icons.Outlined.Warning, contentDescription = null) },
      title = { Text(err.title) },
      text = { Text(err.message) },
      confirmButton = { TextButton(onClick = viewModel::dismissError) { Text("OK") } },
      dismissButton = {
        if (err.canOverride) {
          TextButton(onClick = viewModel::tryAnyway) { Text("Try anyway") }
        }
      },
    )
  }
}

@Composable
private fun DisclaimerBanner() {
  Card(
    modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 6.dp),
    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.tertiaryContainer),
  ) {
    Text(
      "Research and education only. Not a medical device. Generated text is an unverified AI " +
        "interpretation, not a diagnosis. Similarity scores are not diagnostic confidence.",
      style = MaterialTheme.typography.bodySmall,
      color = MaterialTheme.colorScheme.onTertiaryContainer,
      modifier = Modifier.padding(10.dp),
    )
  }
}

@Composable
private fun BusyBar(state: MedicalAiUiState, onStop: () -> Unit) {
  Column(modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 4.dp)) {
    Row(verticalAlignment = Alignment.CenterVertically) {
      Text(
        state.busyLabel,
        style = MaterialTheme.typography.bodySmall,
        modifier = Modifier.weight(1f),
        maxLines = 2,
        overflow = TextOverflow.Ellipsis,
      )
      TextButton(onClick = onStop) { Text("Stop") }
    }
    val p = state.progress
    if (p != null) {
      LinearProgressIndicator(progress = { p }, modifier = Modifier.fillMaxWidth())
    } else {
      LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
    }
  }
}

@Composable
private fun NoticeCard(text: String, onDismiss: () -> Unit) {
  Card(modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 4.dp)) {
    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(start = 12.dp)) {
      Text(text, style = MaterialTheme.typography.bodySmall, modifier = Modifier.weight(1f))
      IconButton(onClick = onDismiss) { Icon(Icons.Outlined.Close, contentDescription = "Dismiss") }
    }
  }
}

// -------------------------------------------------------------------------------------------------
// Analyze

@Composable
private fun AnalyzeTab(state: MedicalAiUiState, vm: MedicalAiViewModel) {
  val pickImage =
    rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri: Uri? ->
      if (uri != null) vm.attachImage(uri)
    }
  LazyColumn(
    modifier = Modifier.fillMaxSize(),
    contentPadding = androidx.compose.foundation.layout.PaddingValues(12.dp),
    verticalArrangement = Arrangement.spacedBy(10.dp),
  ) {
    item {
      ModelsSummary(state)
    }
    item {
      Card(modifier = Modifier.fillMaxWidth()) {
        Column(modifier = Modifier.padding(12.dp)) {
          val image = state.image
          if (image != null) {
            val bitmap = remember(image) { image.asImageBitmap() }
            Box {
              Image(
                bitmap = bitmap,
                contentDescription = "Attached medical image",
                contentScale = ContentScale.Fit,
                modifier = Modifier.fillMaxWidth().height(240.dp).clip(RoundedCornerShape(8.dp)),
              )
              IconButton(onClick = vm::clearImage, modifier = Modifier.align(Alignment.TopEnd)) {
                Icon(Icons.Outlined.Close, contentDescription = "Remove image")
              }
            }
            Text(
              "${state.imageName} · ${image.width}×${image.height}px (sent at ≤${state.settings.imageMaxSide}px)",
              style = MaterialTheme.typography.labelSmall,
            )
          } else {
            OutlinedButton(
              onClick = {
                pickImage.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
              },
              modifier = Modifier.fillMaxWidth(),
              enabled = !state.busy,
            ) {
              Icon(Icons.Outlined.AddPhotoAlternate, contentDescription = null)
              Spacer(Modifier.width(8.dp))
              Text("Attach medical image")
            }
            Text(
              "JPEG, PNG, WebP or HEIC. Export DICOM studies to PNG first.",
              style = MaterialTheme.typography.labelSmall,
              modifier = Modifier.padding(top = 4.dp),
            )
          }
          Spacer(Modifier.height(8.dp))
          OutlinedTextField(
            value = state.question,
            onValueChange = vm::setQuestion,
            label = { Text("Question or search query") },
            modifier = Modifier.fillMaxWidth(),
            minLines = 2,
            maxLines = 6,
          )
          Spacer(Modifier.height(8.dp))
          Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(
              onClick = vm::describeImage,
              enabled = !state.busy && state.image != null,
              modifier = Modifier.weight(1f),
            ) {
              Icon(Icons.Outlined.Description, contentDescription = null)
              Spacer(Modifier.width(4.dp))
              Text("Describe")
            }
            Button(
              onClick = vm::askQuestion,
              enabled = !state.busy && state.question.isNotBlank(),
              modifier = Modifier.weight(1f),
            ) {
              Icon(Icons.Outlined.QuestionAnswer, contentDescription = null)
              Spacer(Modifier.width(4.dp))
              Text("Ask")
            }
          }
          Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(
              onClick = vm::findSimilar,
              enabled = !state.busy && state.image != null,
              modifier = Modifier.weight(1f),
            ) {
              Icon(Icons.Outlined.ImageSearch, contentDescription = null)
              Spacer(Modifier.width(4.dp))
              Text("Similar")
            }
            OutlinedButton(
              onClick = vm::searchDocuments,
              enabled = !state.busy && state.question.isNotBlank(),
              modifier = Modifier.weight(1f),
            ) {
              Icon(Icons.Outlined.Search, contentDescription = null)
              Spacer(Modifier.width(4.dp))
              Text("Search docs")
            }
          }
        }
      }
    }

    state.answer?.let { answer ->
      item {
        Card(modifier = Modifier.fillMaxWidth()) {
          Column(modifier = Modifier.padding(12.dp)) {
            Card(
              colors =
                CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer)
            ) {
              Text(
                "AI-generated interpretation — unverified and not a diagnosis. It may be wrong " +
                  "or incomplete. Have a qualified clinician review any medical decision.",
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onErrorContainer,
                modifier = Modifier.padding(8.dp),
              )
            }
            Spacer(Modifier.height(8.dp))
            Text(answer.kind, style = MaterialTheme.typography.titleSmall)
            MarkdownText(text = answer.text.ifEmpty { "…" })
            Spacer(Modifier.height(6.dp))
            val meta = buildString {
              append(answer.modelName)
              append(" · ${answer.passagesUsed} retrieved passage(s) in prompt")
              answer.seconds?.let { append(" · %.1f s".format(it)) }
              if (!answer.complete) append(" · generating…")
            }
            Text(meta, style = MaterialTheme.typography.labelSmall)
          }
        }
      }
    }

    if (state.imageMatches.isNotEmpty()) {
      item {
        Column {
          Text("Similar reference images", style = MaterialTheme.typography.titleSmall)
          Text(SIMILARITY_EXPLANATION, style = MaterialTheme.typography.labelSmall)
        }
      }
      item {
        LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          items(state.imageMatches, key = { it.hit.itemId }) { m -> ImageMatchCard(m) }
        }
      }
    }

    if (state.passageMatches.isNotEmpty()) {
      item {
        Column {
          Text("Retrieved passages", style = MaterialTheme.typography.titleSmall)
          Text(
            "Ranked by cosine similarity. Passages below the threshold (" +
              "%.2f".format(state.settings.minSimilarity) +
              ") or beyond the context budget are shown but not given to the model. " +
              SIMILARITY_EXPLANATION,
            style = MaterialTheme.typography.labelSmall,
          )
        }
      }
      items(state.passageMatches, key = { it.hit.itemId }) { m -> PassageCard(m) }
    } else if (state.retrievalRan && state.answer != null) {
      item {
        Text(
          "No passages were retrieved; the answer relies only on the image and the model.",
          style = MaterialTheme.typography.labelSmall,
        )
      }
    }
  }
}

@Composable
private fun ModelsSummary(state: MedicalAiUiState) {
  val embeddingLabel =
    state.embeddingChoices.firstOrNull { it.name == state.settings.embeddingModelName }?.label
  Column {
    Text(
      "Generative: ${state.generatorName.ifEmpty { "—" }} · context ${state.generatorContextTokens} tokens",
      style = MaterialTheme.typography.labelMedium,
    )
    Text(
      "Embedding: ${embeddingLabel ?: "none selected"} · " +
        "${state.textItemCount} passages, ${state.imageItemCount} reference images",
      style = MaterialTheme.typography.labelMedium,
    )
    state.embeddingProblem?.let {
      Text(it, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.error)
    }
    if (state.generatorContextTokens in 1 until 2048) {
      Text(
        "Context length is below 2048 tokens: raise Max tokens in the model settings (gear icon) " +
          "so retrieved passages fit.",
        style = MaterialTheme.typography.labelSmall,
        color = MaterialTheme.colorScheme.error,
      )
    }
  }
}

@Composable
private fun ImageMatchCard(m: ImageMatch) {
  Card(modifier = Modifier.width(150.dp)) {
    Column(modifier = Modifier.padding(6.dp)) {
      AsyncImage(
        model = m.hit.imagePath?.let { File(it) },
        contentDescription = m.hit.text,
        contentScale = ContentScale.Crop,
        modifier = Modifier.fillMaxWidth().height(110.dp).clip(RoundedCornerShape(6.dp)),
      )
      Text(
        m.hit.text.orEmpty(),
        style = MaterialTheme.typography.labelMedium,
        maxLines = 2,
        overflow = TextOverflow.Ellipsis,
      )
      LabelOriginBadge(m.hit.effectiveLabelOrigin)
      val credit = listOfNotNull(m.hit.creator, m.hit.license).joinToString(" · ")
      if (credit.isNotEmpty()) {
        Text(credit, style = MaterialTheme.typography.labelSmall, maxLines = 1, overflow = TextOverflow.Ellipsis)
      }
      Text(
        "Similarity %.3f".format(m.hit.cosineSimilarity),
        style = MaterialTheme.typography.labelSmall,
      )
      Text("embedding match only", style = MaterialTheme.typography.labelSmall)
    }
  }
}

@Composable
private fun PassageCard(m: PassageMatch) {
  var expanded by remember { mutableStateOf(false) }
  Card(modifier = Modifier.fillMaxWidth(), onClick = { expanded = !expanded }) {
    Column(modifier = Modifier.padding(10.dp)) {
      val where = m.hit.page?.let { " · page $it" } ?: ""
      Text(
        m.hit.sourceTitle + where,
        style = MaterialTheme.typography.labelMedium,
        fontWeight = FontWeight.SemiBold,
      )
      Text(
        "Similarity %.3f · ".format(m.hit.cosineSimilarity) +
          if (m.usedInPrompt) "given to the model" else "not given to the model",
        style = MaterialTheme.typography.labelSmall,
      )
      Text(
        m.hit.text.orEmpty(),
        style = MaterialTheme.typography.bodySmall,
        maxLines = if (expanded) Int.MAX_VALUE else 5,
        overflow = TextOverflow.Ellipsis,
      )
    }
  }
}

// -------------------------------------------------------------------------------------------------
// Knowledge base

@Composable
private fun KnowledgeTab(state: MedicalAiUiState, vm: MedicalAiViewModel) {
  var label by rememberSaveable { mutableStateOf("") }
  var pendingDelete by remember { mutableStateOf<KbSource?>(null) }
  val pickDocs =
    rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
      vm.addDocuments(uris)
    }
  val pickImages =
    rememberLauncherForActivityResult(ActivityResultContracts.PickMultipleVisualMedia(20)) { uris ->
      vm.addReferenceImages(uris, label)
    }
  val pickPack =
    rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
      if (uri != null) vm.scanKnowledgePack(uri)
    }
  LazyColumn(
    modifier = Modifier.fillMaxSize(),
    contentPadding = androidx.compose.foundation.layout.PaddingValues(12.dp),
    verticalArrangement = Arrangement.spacedBy(10.dp),
  ) {
    item {
      Column {
      Text(
        "${state.textItemCount} document passages · ${state.imageItemCount} reference images. " +
          "Stored only in this app's private storage; nothing is uploaded.",
        style = MaterialTheme.typography.bodySmall,
      )
      if (state.staleCount > 0) {
        Card(
          colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer),
          modifier = Modifier.fillMaxWidth().padding(top = 6.dp),
        ) {
          Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(8.dp)) {
            Text(
              "${state.staleCount} item(s) were embedded with another model or settings and are " +
                "ignored by search until re-indexed.",
              style = MaterialTheme.typography.bodySmall,
              modifier = Modifier.weight(1f),
            )
            TextButton(onClick = vm::reindex, enabled = !state.busy) { Text("Re-index") }
          }
        }
      }
      }
    }
    item {
      KnowledgePackCard(state.pack, onImport = { pickPack.launch(KNOWLEDGE_PACK_MIME_TYPES) }, vm = vm)
    }
    item {
      Card(modifier = Modifier.fillMaxWidth()) {
        Column(modifier = Modifier.padding(12.dp)) {
          Text("Medical documents", style = MaterialTheme.typography.titleSmall)
          Text(
            "Text, Markdown, CSV, JSON or text-based PDF. Scanned PDFs need OCR first.",
            style = MaterialTheme.typography.labelSmall,
          )
          Spacer(Modifier.height(6.dp))
          OutlinedButton(
            onClick = {
              pickDocs.launch(arrayOf("application/pdf", "text/*", "application/json"))
            },
            enabled = !state.busy,
          ) {
            Icon(Icons.Outlined.NoteAdd, contentDescription = null)
            Spacer(Modifier.width(6.dp))
            Text("Add documents")
          }
        }
      }
    }
    item {
      Card(modifier = Modifier.fillMaxWidth()) {
        Column(modifier = Modifier.padding(12.dp)) {
          Text("Reference images", style = MaterialTheme.typography.titleSmall)
          Text(
            "Label each batch with what the images show and where they come from (e.g. \"Normal " +
              "PA chest radiograph — Wikimedia\"). Labels are your annotations, not model output.",
            style = MaterialTheme.typography.labelSmall,
          )
          OutlinedTextField(
            value = label,
            onValueChange = { label = it },
            label = { Text("Label for the next images") },
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
          )
          Spacer(Modifier.height(6.dp))
          OutlinedButton(
            onClick = {
              pickImages.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
            },
            enabled = !state.busy && label.isNotBlank(),
          ) {
            Icon(Icons.Outlined.AddPhotoAlternate, contentDescription = null)
            Spacer(Modifier.width(6.dp))
            Text("Add reference images")
          }
        }
      }
    }
    if (state.sources.isNotEmpty()) {
      item { Text("Sources", style = MaterialTheme.typography.titleSmall) }
    }
    items(state.sources, key = { it.id }) { s ->
      Card(modifier = Modifier.fillMaxWidth()) {
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(start = 12.dp)) {
          Column(modifier = Modifier.weight(1f).padding(vertical = 8.dp)) {
            Text(s.title, style = MaterialTheme.typography.bodyMedium, maxLines = 2, overflow = TextOverflow.Ellipsis)
            val kind = if (s.kind == ItemKind.TEXT) "passages" else "images"
            val stale = if (s.staleCount > 0) " · ${s.staleCount} need re-index" else ""
            val pack = if (s.fromKnowledgePack) " · knowledge pack" else ""
            Text("${s.itemCount} $kind$stale$pack", style = MaterialTheme.typography.labelSmall)
          }
          IconButton(onClick = { pendingDelete = s }, enabled = !state.busy) {
            Icon(Icons.Outlined.Delete, contentDescription = "Delete ${s.title}")
          }
        }
      }
    }
  }
  state.pack.review?.let { review ->
    val embeddingLabel =
      state.embeddingChoices.firstOrNull { it.name == state.settings.embeddingModelName }?.label
    KnowledgePackReviewDialog(review, embeddingLabel, vm)
  }
  pendingDelete?.let { s ->
    AlertDialog(
      onDismissRequest = { pendingDelete = null },
      title = { Text("Remove from knowledge base?") },
      text = {
        Text(
          "\"${s.title}\" and its embeddings will be deleted from Medical AI. Your original files " +
            "and downloaded models are not touched."
        )
      },
      confirmButton = {
        TextButton(
          onClick = {
            vm.deleteSource(s.id)
            pendingDelete = null
          }
        ) {
          Text("Remove")
        }
      },
      dismissButton = { TextButton(onClick = { pendingDelete = null }) { Text("Cancel") } },
    )
  }
}

// -------------------------------------------------------------------------------------------------
// Settings

@Composable
private fun SettingsTab(state: MedicalAiUiState, engineState: EngineState, vm: MedicalAiViewModel) {
  val s = state.settings
  Column(
    modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(12.dp),
    verticalArrangement = Arrangement.spacedBy(10.dp),
  ) {
    Text("Models", style = MaterialTheme.typography.titleSmall)
    EmbeddingModelPicker(state, vm)
    state.embeddingFacts?.let { f ->
      Text(
        "Embedding dimension ${f.dimension ?: "?"} · vision ${if (f.supportsVision) "yes" else "no"}" +
          (if (f.maxVisionTokenBudget > 0) " · max ${f.maxVisionTokenBudget} vision tokens" else "") +
          (if (f.maxContextTokens > 0) " · max ${f.maxContextTokens} input tokens" else ""),
        style = MaterialTheme.typography.labelSmall,
      )
    }
    Text(
      "Generative model: ${state.generatorName}. Switch it with the model picker at the top. Its " +
        "context length (Max tokens), CPU/GPU accelerator and vision accelerator are in the model " +
        "settings (gear icon). On 6 GB RAM, 2048–4096 tokens on CPU is the safest choice.",
      style = MaterialTheme.typography.labelSmall,
    )
    HorizontalDivider()

    Text("Images", style = MaterialTheme.typography.titleSmall)
    ChipRow("Image resolution (longest side)", MedicalAiSettings.IMAGE_SIDE_OPTIONS, s.imageMaxSide, { "${it}px" }) {
      v -> vm.updateSettings { it.copy(imageMaxSide = v) }
    }
    ChipRow(
      "Embedding vision tokens (changes require re-index)",
      MedicalAiSettings.VISION_TOKEN_OPTIONS,
      s.embeddingVisionTokens,
      { if (it == 0) "Model max" else "$it" },
    ) { v ->
      vm.updateSettings { it.copy(embeddingVisionTokens = v) }
    }
    HorizontalDivider()

    Text("Embedding engine", style = MaterialTheme.typography.titleSmall)
    ChipRow("Accelerator", listOf(Accelerator.CPU, Accelerator.GPU), s.embeddingAccelerator, { it.label }) { v ->
      vm.updateSettings { it.copy(embeddingAccelerator = v) }
    }
    Text(
      "CPU is the default on Exynos/Mali, where GPU vision kernels are unreliable. If GPU fails, " +
        "the app falls back to CPU automatically.",
      style = MaterialTheme.typography.labelSmall,
    )
    ChipRow("Max input tokens (passage size)", MedicalAiSettings.MAX_INPUT_OPTIONS, s.embeddingMaxInputTokens, { "$it" }) { v ->
      vm.updateSettings { it.copy(embeddingMaxInputTokens = v) }
    }
    SwitchRow("EmbeddingGemma task prompts (changes require re-index)", s.useTaskPrompts) { v ->
      vm.updateSettings { it.copy(useTaskPrompts = v) }
    }
    HorizontalDivider()

    Text("Retrieval", style = MaterialTheme.typography.titleSmall)
    SwitchRow("Use knowledge base for Describe / Ask", s.useKnowledgeBase) { v ->
      vm.updateSettings { it.copy(useKnowledgeBase = v) }
    }
    ChipRow("Results (top-K)", MedicalAiSettings.TOP_K_OPTIONS, s.topK, { "$it" }) { v ->
      vm.updateSettings { it.copy(topK = v) }
    }
    Text("Minimum similarity for the prompt: %.2f".format(s.minSimilarity), style = MaterialTheme.typography.labelMedium)
    Slider(
      value = s.minSimilarity,
      onValueChange = { v -> vm.updateSettings { it.copy(minSimilarity = (v * 20).toInt() / 20f) } },
      valueRange = 0f..0.9f,
    )
    SwitchRow("Give the model labels of look-alike reference images", s.includeReferenceLabels) { v ->
      vm.updateSettings { it.copy(includeReferenceLabels = v) }
    }
    Text(
      "Off by default: a label such as \"pneumothorax\" on a visually similar image can push the " +
        "model to repeat that label even though similarity does not establish the finding.",
      style = MaterialTheme.typography.labelSmall,
    )
    HorizontalDivider()

    Text("Generation", style = MaterialTheme.typography.titleSmall)
    ChipRow("Temperature", MedicalAiSettings.TEMPERATURE_OPTIONS, s.temperature, { "$it" }) { v ->
      vm.updateSettings { it.copy(temperature = v) }
    }
    ChipRow("Max answer tokens", MedicalAiSettings.OUTPUT_TOKEN_OPTIONS, s.maxOutputTokens, { "$it" }) { v ->
      vm.updateSettings { it.copy(maxOutputTokens = v) }
    }
    HorizontalDivider()

    Text("Memory", style = MaterialTheme.typography.titleSmall)
    val mem = state.memory
    if (mem != null) {
      Text(
        "RAM: ${mem.availableMb} MB available of ${mem.totalMb} MB" +
          if (mem.lowMemory) " (system reports low memory)" else "",
        style = MaterialTheme.typography.labelMedium,
      )
    }
    Text(
      when (engineState) {
        EngineState.Idle -> "Engines: none loaded"
        is EngineState.Loading -> engineState.label
        is EngineState.EmbedderReady ->
          "Loaded: embedder ${engineState.modelName} on ${engineState.backend}" +
            (engineState.note?.let { "\n$it" } ?: "")
        is EngineState.GeneratorReady ->
          "Loaded: ${engineState.modelName} on ${engineState.backend}" +
            (engineState.note?.let { "\n$it" } ?: "")
      },
      style = MaterialTheme.typography.labelMedium,
    )
    Text(
      "Only one engine is ever resident: the embedder is unloaded before the generative model " +
        "starts, and the generative model is unloaded before retrieval runs.",
      style = MaterialTheme.typography.labelSmall,
    )
    SwitchRow("Keep the generative model loaded between answers", s.keepGeneratorLoaded) { v ->
      vm.updateSettings { it.copy(keepGeneratorLoaded = v) }
    }
    SwitchRow("Unload engines when the app goes to the background", s.releaseInBackground) { v ->
      vm.updateSettings { it.copy(releaseInBackground = v) }
    }
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
      OutlinedButton(onClick = vm::unloadEngines, enabled = !state.busy) { Text("Unload engines") }
      OutlinedButton(onClick = vm::refreshMemory) { Text("Refresh RAM") }
    }
    Spacer(Modifier.height(24.dp))
  }
}

@Composable
private fun EmbeddingModelPicker(state: MedicalAiUiState, vm: MedicalAiViewModel) {
  var open by remember { mutableStateOf(false) }
  val current = state.embeddingChoices.firstOrNull { it.name == state.settings.embeddingModelName }
  Box {
    OutlinedButton(onClick = { open = true }, enabled = state.embeddingChoices.isNotEmpty() && !state.busy) {
      Text("Embedding model: ${current?.label ?: "none"}", maxLines = 1, overflow = TextOverflow.Ellipsis)
    }
    DropdownMenu(expanded = open, onDismissRequest = { open = false }) {
      for (choice in state.embeddingChoices) {
        DropdownMenuItem(
          text = { Text(choice.label) },
          onClick = {
            open = false
            vm.selectEmbeddingModel(choice.name)
          },
        )
      }
    }
  }
  if (state.embeddingChoices.isEmpty()) {
    Text(
      "No embedding model installed. Use Model manager → Import model to add " +
        "embeddinggemma-biomed-text-vision-440m.litertlm (or download EmbeddingGemma in Smart Album).",
      style = MaterialTheme.typography.labelSmall,
      color = MaterialTheme.colorScheme.error,
    )
  }
}

@Composable
private fun <T> ChipRow(
  label: String,
  options: List<T>,
  selected: T,
  format: (T) -> String,
  onSelect: (T) -> Unit,
) {
  Column {
    Text(label, style = MaterialTheme.typography.labelMedium)
    Row(
      modifier = Modifier.horizontalScroll(rememberScrollState()),
      horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
      for (o in options) {
        FilterChip(selected = o == selected, onClick = { onSelect(o) }, label = { Text(format(o)) })
      }
    }
  }
}

@Composable
private fun SwitchRow(label: String, checked: Boolean, onChange: (Boolean) -> Unit) {
  Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
    Text(label, style = MaterialTheme.typography.bodySmall, modifier = Modifier.weight(1f))
    Switch(checked = checked, onCheckedChange = onChange, modifier = Modifier.size(width = 52.dp, height = 32.dp))
  }
}
