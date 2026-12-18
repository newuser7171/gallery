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
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.util.Log
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.google.ai.edge.gallery.common.ImageUtils
import com.google.ai.edge.gallery.data.Accelerator
import com.google.ai.edge.gallery.data.ConfigKeys
import com.google.ai.edge.gallery.data.DEFAULT_MAX_TOKEN
import com.google.ai.edge.gallery.data.DEFAULT_TOPK
import com.google.ai.edge.gallery.data.DEFAULT_TOPP
import com.google.ai.edge.gallery.data.Model
import com.google.ai.edge.litertlm.Content
import dagger.hilt.android.lifecycle.HiltViewModel
import dagger.hilt.android.qualifiers.ApplicationContext
import java.io.File
import javax.inject.Inject
import kotlin.coroutines.cancellation.CancellationException
import kotlin.time.TimeSource
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private const val TAG = "AGMedicalAiVM"

/** An embedding model the model manager has on disk. */
data class EmbeddingChoice(val name: String, val label: String, val path: String)

/** A user-visible error, optionally with a "try anyway" override (RAM pre-flight only). */
data class MedicalUiError(val title: String, val message: String, val canOverride: Boolean)

data class ImageMatch(val hit: KbHit)

data class PassageMatch(val hit: KbHit, val usedInPrompt: Boolean)

data class GeneratedAnswer(
  val text: String,
  val complete: Boolean,
  val modelName: String,
  val kind: String,
  val passagesUsed: Int,
  val seconds: Double?,
)

data class MedicalAiUiState(
  val settings: MedicalAiSettings = MedicalAiSettings(),
  val embeddingChoices: List<EmbeddingChoice> = emptyList(),
  val embeddingFacts: EmbeddingModelFacts? = null,
  val embeddingProblem: String? = null,
  val generatorName: String = "",
  val generatorContextTokens: Int = 0,
  val image: Bitmap? = null,
  val imageName: String = "",
  val question: String = "",
  val busy: Boolean = false,
  val busyLabel: String = "",
  val progress: Float? = null,
  val imageMatches: List<ImageMatch> = emptyList(),
  val passageMatches: List<PassageMatch> = emptyList(),
  val retrievalRan: Boolean = false,
  val answer: GeneratedAnswer? = null,
  val error: MedicalUiError? = null,
  val notice: String? = null,
  val sources: List<KbSource> = emptyList(),
  val textItemCount: Int = 0,
  val imageItemCount: Int = 0,
  val staleCount: Int = 0,
  val memory: MemorySnapshot? = null,
)

@HiltViewModel
class MedicalAiViewModel @Inject constructor(@ApplicationContext private val context: Context) :
  ViewModel() {

  private val settingsStore = MedicalAiSettingsStore(context)
  private val kb = MedicalKnowledgeBase(context)

  private val _uiState = MutableStateFlow(MedicalAiUiState(settings = settingsStore.load()))
  val uiState: StateFlow<MedicalAiUiState> = _uiState.asStateFlow()

  val engineState: StateFlow<EngineState> = MedicalEngineCoordinator.state

  private var generatorModel: Model? = null
  private var job: Job? = null
  private var lastAction: (() -> Unit)? = null
  private var ignoreMemoryCheckOnce = false

  init {
    val s = _uiState.value.settings
    MedicalEngineCoordinator.attach(context, s.releaseInBackground)
    MedicalEngineCoordinator.useTaskPrompts = s.useTaskPrompts
    refreshMemory()
  }

  // ---------------------------------------------------------------------------------------------
  // Model selection

  /** Called by the screen with the task's currently selected generative model. */
  fun setGeneratorModel(model: Model) {
    generatorModel = model
    val maxTokens = model.getIntConfigValue(ConfigKeys.MAX_TOKENS, DEFAULT_MAX_TOKEN)
    _uiState.update {
      it.copy(generatorName = model.displayName.ifEmpty { model.name }, generatorContextTokens = maxTokens)
    }
  }

  /** Called by the screen with the embedding models that are downloaded or imported. */
  fun setEmbeddingChoices(choices: List<EmbeddingChoice>) {
    val current = _uiState.value
    if (current.embeddingChoices == choices && current.embeddingFacts != null) return
    _uiState.update { it.copy(embeddingChoices = choices) }
    val selected = current.settings.embeddingModelName
    val effective =
      choices.firstOrNull { it.name == selected }
        ?: choices.firstOrNull { it.name.contains("biomed", ignoreCase = true) }
        ?: choices.firstOrNull()
    if (effective == null) {
      _uiState.update {
        it.copy(
          embeddingFacts = null,
          embeddingProblem =
            "No embedding model is installed. Import embeddinggemma-biomed-text-vision-440m.litertlm " +
              "with Model manager → Import model, or download EmbeddingGemma from Smart Album.",
        )
      }
      refreshSources()
      return
    }
    selectEmbeddingModel(effective.name)
  }

  fun selectEmbeddingModel(name: String) {
    updateSettings { it.copy(embeddingModelName = name) }
    val choice = _uiState.value.embeddingChoices.firstOrNull { it.name == name } ?: return
    viewModelScope.launch {
      val result =
        withContext(Dispatchers.IO) {
          runCatching { MedicalEngineCoordinator.inspectEmbeddingModel(choice.path) }
        }
      result.fold(
        onSuccess = { facts ->
          _uiState.update { it.copy(embeddingFacts = facts, embeddingProblem = null) }
        },
        onFailure = { e ->
          _uiState.update { it.copy(embeddingFacts = null, embeddingProblem = e.message) }
        },
      )
      refreshSources()
    }
  }

  // ---------------------------------------------------------------------------------------------
  // Inputs

  fun setQuestion(text: String) = _uiState.update { it.copy(question = text) }

  fun attachImage(uri: Uri) {
    launchJob("Opening image…", retryable = false) {
      val bitmap = withContext(Dispatchers.IO) { MedicalInputs.decodeImage(context, uri) }
      val name = withContext(Dispatchers.IO) { MedicalInputs.displayName(context, uri) }
      _uiState.update {
        it.copy(
          image = bitmap,
          imageName = name,
          imageMatches = emptyList(),
          passageMatches = emptyList(),
          retrievalRan = false,
          answer = null,
        )
      }
    }
  }

  fun clearImage() =
    _uiState.update { it.copy(image = null, imageName = "", imageMatches = emptyList()) }

  fun dismissError() = _uiState.update { it.copy(error = null) }

  fun dismissNotice() = _uiState.update { it.copy(notice = null) }

  fun updateSettings(transform: (MedicalAiSettings) -> MedicalAiSettings) {
    val updated = transform(_uiState.value.settings)
    settingsStore.save(updated)
    MedicalEngineCoordinator.useTaskPrompts = updated.useTaskPrompts
    MedicalEngineCoordinator.setReleaseWhenBackgrounded(updated.releaseInBackground)
    _uiState.update { it.copy(settings = updated) }
    refreshSources()
  }

  fun refreshMemory() {
    _uiState.update { it.copy(memory = MemoryGuard.snapshot(context)) }
  }

  // ---------------------------------------------------------------------------------------------
  // Analysis actions

  /** Image similarity search: reference images and (cross-modally) document passages. */
  fun findSimilar() {
    val image = _uiState.value.image ?: return postNotice("Attach an image first.")
    launchJob("Embedding image and searching…") {
      clearResults()
      val retrieval = retrieve(question = null, image = image, wantImages = true)
      _uiState.update {
        it.copy(
          imageMatches = retrieval.images,
          passageMatches = retrieval.passages,
          retrievalRan = true,
        )
      }
      if (retrieval.images.isEmpty() && retrieval.passages.isEmpty()) {
        postNotice("The knowledge base is empty. Add reference images or documents first.")
      }
    }
  }

  /** Semantic search over documents only, no generation. */
  fun searchDocuments() {
    val q = _uiState.value.question.trim()
    if (q.isEmpty()) return postNotice("Type a search query first.")
    launchJob("Searching documents…") {
      clearResults()
      val retrieval = retrieve(question = q, image = null, wantImages = false)
      _uiState.update { it.copy(passageMatches = retrieval.passages, retrievalRan = true) }
      if (retrieval.passages.isEmpty()) postNotice("No indexed passages yet. Add documents first.")
    }
  }

  /** Generates an educational description of the attached image (RAG-grounded if enabled). */
  fun describeImage() {
    val image = _uiState.value.image ?: return postNotice("Attach an image first.")
    launchJob("Preparing description…") {
      clearResults()
      generateAnswer(
        kind = "Image description",
        task =
          "Describe the attached medical image for an educational report: the likely imaging " +
            "modality and view if recognisable, visible anatomy, notable visual features, any " +
            "text or markers, and the limitations of what can be judged from this image.",
        question = null,
        image = image,
      )
    }
  }

  /** Answers a question, optionally about the attached image, grounded in retrieved passages. */
  fun askQuestion() {
    val q = _uiState.value.question.trim()
    if (q.isEmpty()) return postNotice("Type a question first.")
    val image = _uiState.value.image
    launchJob("Preparing answer…") {
      clearResults()
      generateAnswer(
        kind = if (image != null) "Answer about the image" else "Answer",
        task = "Answer the user's question using the image (if attached) and the sources.",
        question = q,
        image = image,
      )
    }
  }

  fun stop() {
    job?.cancel()
  }

  /** Re-runs the last action without the RAM pre-flight block (user accepted the risk). */
  fun tryAnyway() {
    val action = lastAction ?: return
    _uiState.update { it.copy(error = null) }
    ignoreMemoryCheckOnce = true
    action()
  }

  fun unloadEngines() {
    viewModelScope.launch {
      MedicalEngineCoordinator.releaseAll()
      refreshMemory()
      postNotice("Engines unloaded.")
    }
  }

  // ---------------------------------------------------------------------------------------------
  // Knowledge base actions

  fun addDocuments(uris: List<Uri>) {
    if (uris.isEmpty()) return
    launchJob("Indexing documents…") {
      val emb = requireEmbedding()
      val maxChars = (_uiState.value.settings.embeddingMaxInputTokens * 3 - 80).coerceIn(300, 1600)
      var totalPassages = 0
      val skippedNotes = mutableListOf<String>()
      for ((docIndex, uri) in uris.withIndex()) {
        val doc = withContext(Dispatchers.IO) { MedicalInputs.extractDocument(context, uri, maxChars) }
        if (doc.skippedPages > 0) {
          skippedNotes += "${doc.title}: ${doc.skippedPages} page(s) without a text layer skipped"
        }
        val sourceId = withContext(Dispatchers.IO) { kb.addSource(ItemKind.TEXT, doc.title, uri.toString()) }
        try {
          MedicalEngineCoordinator.withEmbedder(context, emb.spec(ignoreMemory())) { handle ->
            for ((i, passage) in doc.passages.withIndex()) {
              MedicalEngineCoordinator.checkActive()
              val vector = handle.embedText(passage.text, TextRole.DOCUMENT, doc.title)
              kb.addItem(sourceId, ItemKind.TEXT, i, passage.page, passage.text, null, emb.textKey, vector)
              setProgress(
                "Indexing ${doc.title} (${i + 1}/${doc.passages.size})",
                (docIndex + (i + 1f) / doc.passages.size) / uris.size,
              )
            }
          }
          totalPassages += doc.passages.size
        } catch (t: Throwable) {
          // Never leave a half-indexed document behind.
          withContext(Dispatchers.IO) { kb.deleteSource(sourceId) }
          throw t
        }
      }
      refreshSources()
      postNotice(
        "Indexed $totalPassages passage(s) from ${uris.size} document(s)." +
          if (skippedNotes.isEmpty()) "" else " " + skippedNotes.joinToString("; ") + " (no OCR)."
      )
    }
  }

  fun addReferenceImages(uris: List<Uri>, label: String) {
    val cleanLabel = label.trim()
    if (uris.isEmpty()) return
    if (cleanLabel.isEmpty()) return postNotice("Enter a label (e.g. source and finding) first.")
    launchJob("Indexing reference images…") {
      val emb = requireEmbedding()
      val imageKey: String =
        emb.imageKey
          ?: throw IncompatibleModelException(
            "${emb.choice.label} has no vision encoder, so it cannot index images."
          )
      val maxSide = _uiState.value.settings.imageMaxSide
      val sourceId = withContext(Dispatchers.IO) { kb.addSource(ItemKind.IMAGE, cleanLabel, null) }
      try {
        MedicalEngineCoordinator.withEmbedder(context, emb.spec(ignoreMemory())) { handle ->
          for ((i, uri) in uris.withIndex()) {
            MedicalEngineCoordinator.checkActive()
            val bitmap = MedicalInputs.decodeImage(context, uri)
            val stored = MedicalInputs.limitResolution(bitmap, 1024)
            val file = MedicalInputs.saveReferenceImage(stored, kb.imageDir)
            val vector = handle.embedImage(ImageUtils.encodeTga(MedicalInputs.limitResolution(stored, maxSide)))
            kb.addItem(sourceId, ItemKind.IMAGE, i, null, cleanLabel, file.absolutePath, imageKey, vector)
            setProgress("Indexing image ${i + 1}/${uris.size}", (i + 1f) / uris.size)
          }
        }
      } catch (t: Throwable) {
        withContext(Dispatchers.IO) { kb.deleteSource(sourceId) }
        throw t
      }
      refreshSources()
      postNotice("Added ${uris.size} reference image(s) labelled \"$cleanLabel\".")
    }
  }

  fun deleteSource(sourceId: Long) {
    viewModelScope.launch {
      withContext(Dispatchers.IO) { kb.deleteSource(sourceId) }
      refreshSources()
    }
  }

  /** Recomputes vectors that were produced by another embedding model or settings. */
  fun reindex() {
    launchJob("Re-indexing…") {
      val emb = requireEmbedding()
      val items = withContext(Dispatchers.IO) { kb.itemsNeedingEmbedding(emb.textKey, emb.imageKey) }
      val todo = items.filter { it.kind == ItemKind.TEXT || emb.imageKey != null }
      if (todo.isEmpty()) {
        postNotice("Everything is already indexed with ${emb.choice.label}.")
        return@launchJob
      }
      val maxSide = _uiState.value.settings.imageMaxSide
      MedicalEngineCoordinator.withEmbedder(context, emb.spec(ignoreMemory())) { handle ->
        for ((i, item) in todo.withIndex()) {
          MedicalEngineCoordinator.checkActive()
          when (item.kind) {
            ItemKind.TEXT -> {
              val v = handle.embedText(item.text.orEmpty(), TextRole.DOCUMENT, item.sourceTitle)
              kb.updateVector(item.itemId, emb.textKey, v)
            }
            ItemKind.IMAGE -> {
              val path = item.imagePath ?: continue
              val bmp = BitmapFactory.decodeFile(path) ?: continue
              val v = handle.embedImage(ImageUtils.encodeTga(MedicalInputs.limitResolution(bmp, maxSide)))
              kb.updateVector(item.itemId, emb.imageKey!!, v)
            }
          }
          setProgress("Re-indexing ${i + 1}/${todo.size}", (i + 1f) / todo.size)
        }
      }
      refreshSources()
      postNotice("Re-indexed ${todo.size} item(s).")
    }
  }

  // ---------------------------------------------------------------------------------------------
  // Internals

  private class ActiveEmbedding(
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

  private fun currentEmbedding(): ActiveEmbedding? {
    val s = _uiState.value
    val choice = s.embeddingChoices.firstOrNull { it.name == s.settings.embeddingModelName } ?: return null
    val facts = s.embeddingFacts ?: return null
    return ActiveEmbedding(choice, facts, s.settings)
  }

  private fun requireEmbedding(): ActiveEmbedding =
    currentEmbedding()
      ?: throw MissingModelException(
        _uiState.value.embeddingProblem
          ?: "Select an embedding model in the Medical AI settings first."
      )

  private class Retrieval(val images: List<ImageMatch>, val passages: List<PassageMatch>)

  /** Embeds the query (text and/or image) and searches the knowledge base. */
  private suspend fun retrieve(question: String?, image: Bitmap?, wantImages: Boolean): Retrieval {
    val emb = requireEmbedding()
    val settings = _uiState.value.settings
    val textTotal = withContext(Dispatchers.IO) { kb.countItems(ItemKind.TEXT) }
    val imageTotal = withContext(Dispatchers.IO) { kb.countItems(ItemKind.IMAGE) }
    if (textTotal == 0 && (imageTotal == 0 || !wantImages)) return Retrieval(emptyList(), emptyList())

    val textReady = withContext(Dispatchers.IO) { kb.countItems(ItemKind.TEXT, emb.textKey) }
    val imageReady =
      emb.imageKey?.let { key -> withContext(Dispatchers.IO) { kb.countItems(ItemKind.IMAGE, key) } } ?: 0
    if ((textTotal > 0 && textReady == 0) || (wantImages && imageTotal > 0 && imageReady == 0 && emb.imageKey != null)) {
      throw IndexMismatchException(
        "The knowledge base was indexed with a different embedding model or settings. Open the " +
          "Knowledge tab and tap Re-index to use ${emb.choice.label}."
      )
    }

    setProgress("Embedding query with ${emb.choice.label}…", null)
    val maxSide = settings.imageMaxSide
    val vectors =
      MedicalEngineCoordinator.withEmbedder(context, emb.spec(ignoreMemory())) { handle ->
        val textVec = question?.let { handle.embedText(it, TextRole.QUERY) }
        val imageVec =
          if (image != null && emb.facts.supportsVision) {
            handle.embedImage(ImageUtils.encodeTga(MedicalInputs.limitResolution(image, maxSide)))
          } else null
        textVec to imageVec
      }
    val (textVec, imageVec) = vectors

    return withContext(Dispatchers.Default) {
      val passageHits = mutableMapOf<Long, KbHit>()
      for (vec in listOfNotNull(textVec, imageVec)) {
        for (hit in kb.search(vec, ItemKind.TEXT, emb.textKey, settings.topK)) {
          val prev = passageHits[hit.itemId]
          if (prev == null || hit.cosineSimilarity > prev.cosineSimilarity) passageHits[hit.itemId] = hit
        }
      }
      val passages =
        passageHits.values
          .sortedByDescending { it.cosineSimilarity }
          .take(settings.topK)
          .map { PassageMatch(it, usedInPrompt = it.cosineSimilarity >= settings.minSimilarity) }
      val images =
        if (wantImages && imageVec != null && emb.imageKey != null) {
          kb.search(imageVec, ItemKind.IMAGE, emb.imageKey!!, settings.topK).map { ImageMatch(it) }
        } else emptyList()
      Retrieval(images, passages)
    }
  }

  private suspend fun generateAnswer(kind: String, task: String, question: String?, image: Bitmap?) {
    val model =
      generatorModel ?: throw MissingModelException("Select a generative model (e.g. Gemma 4 E2B IT).")
    val settings = _uiState.value.settings
    val maxTokens = model.getIntConfigValue(ConfigKeys.MAX_TOKENS, DEFAULT_MAX_TOKEN)

    // 1) Retrieval with the embedding engine (the generator is unloaded first by the coordinator).
    var retrieval = Retrieval(emptyList(), emptyList())
    var retrievalNote: String? = null
    if (settings.useKnowledgeBase) {
      if (currentEmbedding() == null) {
        retrievalNote = "No embedding model selected, so the knowledge base was not used."
      } else {
        try {
          retrieval =
            retrieve(question = question, image = image, wantImages = settings.includeReferenceLabels)
        } catch (e: IndexMismatchException) {
          retrievalNote = "${e.message} Answering without the knowledge base."
        }
      }
    }

    // 2) Build a prompt that fits the configured context length.
    val imageTokenAllowance = if (image != null) 320 else 0
    val maxOutput = minOf(settings.maxOutputTokens, maxOf(128, maxTokens / 3))
    var budgetChars = (maxTokens - imageTokenAllowance - maxOutput - 450) * 3
    val usable = retrieval.passages.filter { it.usedInPrompt }
    val included = mutableListOf<KbHit>()
    for (p in usable) {
      val cost = (p.hit.text?.length ?: 0) + 80
      if (cost > budgetChars) break
      included += p.hit
      budgetChars -= cost
    }
    val includedIds = included.map { it.itemId }.toSet()
    _uiState.update {
      it.copy(
        passageMatches = retrieval.passages.map { m -> m.copy(usedInPrompt = m.hit.itemId in includedIds) },
        imageMatches = retrieval.images,
        retrievalRan = settings.useKnowledgeBase,
      )
    }
    val prompt = buildPrompt(task, question, included, retrieval.images, settings.includeReferenceLabels)

    // 3) Generation with the generative engine (the embedder is unloaded before it initialises).
    val contents = buildList {
      if (image != null) {
        add(Content.ImageBytes(ImageUtils.encodeTga(MedicalInputs.limitResolution(image, settings.imageMaxSide))))
      }
      add(Content.Text(prompt))
    }
    val spec =
      GeneratorSpec(
        modelName = model.displayName.ifEmpty { model.name },
        modelPath = model.getPath(context),
        accelerator = model.currentAccelerator ?: Accelerator.GPU,
        visionAccelerator = model.currentVisionAccelerator,
        maxTokens = maxTokens,
        enableVision = image != null,
        topK = model.getIntConfigValue(ConfigKeys.TOPK, DEFAULT_TOPK),
        topP = model.getFloatConfigValue(ConfigKeys.TOPP, DEFAULT_TOPP),
        temperature = settings.temperature,
        ignoreMemoryCheck = ignoreMemory(),
      )
    setProgress("Loading ${spec.modelName} (the embedding engine is unloaded first)…", null)
    val start = TimeSource.Monotonic.markNow()
    var first = true
    val text =
      MedicalEngineCoordinator.generate(
        context = context,
        spec = spec,
        systemPrompt = SYSTEM_PROMPT,
        contents = contents,
        maxOutputTokens = maxOutput,
        keepLoaded = settings.keepGeneratorLoaded,
      ) { partial ->
        if (first) {
          first = false
          setProgress("Generating…", null)
        }
        _uiState.update {
          it.copy(
            answer = GeneratedAnswer(partial, false, spec.modelName, kind, included.size, null)
          )
        }
      }
    val seconds = start.elapsedNow().inWholeMilliseconds / 1000.0
    _uiState.update {
      it.copy(answer = GeneratedAnswer(text.trim(), true, spec.modelName, kind, included.size, seconds))
    }
    if (text.isBlank()) {
      postNotice("The model returned no text. Try a lower image resolution or a shorter question.")
    } else if (retrievalNote != null) {
      postNotice(retrievalNote)
    }
  }

  private fun buildPrompt(
    task: String,
    question: String?,
    passages: List<KbHit>,
    images: List<ImageMatch>,
    includeLabels: Boolean,
  ): String = buildString {
    if (passages.isNotEmpty()) {
      appendLine(
        "Reference passages retrieved offline from the user's documents by embedding similarity " +
          "(they may be irrelevant; similarity is not evidence):"
      )
      for ((i, p) in passages.withIndex()) {
        val where = if (p.page != null) "\"${p.sourceTitle}\", page ${p.page}" else "\"${p.sourceTitle}\""
        appendLine("[${i + 1}] $where (cosine similarity ${"%.2f".format(p.cosineSimilarity)}):")
        appendLine(p.text.orEmpty().trim())
        appendLine()
      }
    } else {
      appendLine("No reference passages are available; rely only on the image and general knowledge, and say so.")
      appendLine()
    }
    if (includeLabels && images.isNotEmpty()) {
      appendLine(
        "User-labelled reference images that look similar by embedding (visual resemblance only; " +
          "this does NOT mean the attached image shows the same finding):"
      )
      for (m in images) {
        appendLine("- \"${m.hit.text.orEmpty()}\" (cosine similarity ${"%.2f".format(m.hit.cosineSimilarity)})")
      }
      appendLine()
    }
    appendLine("Task: $task")
    if (question != null) appendLine("Question: $question")
  }

  private fun clearResults() =
    _uiState.update {
      it.copy(imageMatches = emptyList(), passageMatches = emptyList(), answer = null, retrievalRan = false)
    }

  private fun ignoreMemory(): Boolean = ignoreMemoryCheckOnce

  private fun setProgress(label: String, progress: Float?) =
    _uiState.update { it.copy(busyLabel = label, progress = progress) }

  private fun postNotice(text: String) = _uiState.update { it.copy(notice = text) }

  private fun refreshSources() {
    viewModelScope.launch {
      val emb = currentEmbedding()
      val (sources, counts) =
        withContext(Dispatchers.IO) {
          kb.listSources(emb?.textKey, emb?.imageKey) to
            (kb.countItems(ItemKind.TEXT) to kb.countItems(ItemKind.IMAGE))
        }
      _uiState.update {
        it.copy(
          sources = sources,
          textItemCount = counts.first,
          imageItemCount = counts.second,
          staleCount = if (emb == null) 0 else sources.sumOf { s -> s.staleCount },
        )
      }
    }
  }

  private fun launchJob(label: String, retryable: Boolean = true, block: suspend () -> Unit) {
    if (job?.isActive == true) {
      postNotice("Wait for the current step to finish, or tap Stop.")
      return
    }
    if (retryable) {
      // Remember how to re-run this exact action for "Try anyway".
      lastAction = { launchJob(label, retryable, block) }
    }
    job =
      viewModelScope.launch {
        _uiState.update { it.copy(busy = true, busyLabel = label, progress = null, error = null, notice = null) }
        try {
          block()
        } catch (e: CancellationException) {
          postNotice("Stopped.")
        } catch (e: InsufficientMemoryException) {
          _uiState.update { it.copy(error = MedicalUiError(e.title, e.message.orEmpty(), canOverride = true)) }
        } catch (e: MedicalAiException) {
          Log.w(TAG, "Medical AI error", e)
          _uiState.update { it.copy(error = MedicalUiError(e.title, e.message.orEmpty(), canOverride = false)) }
        } catch (e: OutOfMemoryError) {
          _uiState.update {
            it.copy(error = MedicalUiError("Out of memory", "The app ran out of Java heap. Use a lower image resolution.", false))
          }
        } catch (e: Exception) {
          Log.e(TAG, "Unexpected error", e)
          _uiState.update {
            it.copy(error = MedicalUiError("Unexpected error", e.message ?: e.javaClass.simpleName, false))
          }
        } finally {
          ignoreMemoryCheckOnce = false
          _uiState.update { it.copy(busy = false, busyLabel = "", progress = null) }
          refreshMemory()
        }
      }
  }

  override fun onCleared() {
    kb.close()
    super.onCleared()
  }

  companion object {
    val SYSTEM_PROMPT =
      """
      You are an offline medical-image and biomedical-literature assistant inside a research and education app. You are not a medical device and you do not diagnose.
      Rules:
      - Describe only what is visible in the image or stated in the numbered sources. Do not invent findings, measurements, patient history or sources.
      - Use hedged, educational language such as "appears" or "may be consistent with". Never state a definitive diagnosis and never give a probability, percentage or confidence level for any condition.
      - Mention limitations when relevant: projection, resolution, cropping, image quality and missing clinical context.
      - When you use a numbered source, cite it like [1]. If the sources do not answer the question, say so.
      - Similarity scores only measure how closely embeddings match; they are not evidence that a condition is present.
      - End with one sentence recommending review by a qualified clinician for any medical decision.
      """
        .trimIndent()
  }
}
