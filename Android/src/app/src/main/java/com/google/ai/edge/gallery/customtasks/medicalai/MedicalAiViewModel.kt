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
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.provider.OpenableColumns
import android.util.Log
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import androidx.work.WorkInfo
import androidx.work.WorkManager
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
import java.io.IOException
import java.util.UUID
import javax.inject.Inject
import kotlin.coroutines.cancellation.CancellationException
import kotlin.time.TimeSource
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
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

/** One image in the knowledge-pack review list. Editing the label makes it a user label. */
data class ReviewImage(val entry: PackEntry, val include: Boolean = true)

data class ReviewDocument(val entry: PackEntry, val include: Boolean = true)

/** A scanned knowledge pack waiting for the user to review labels and start the import. */
data class PackReview(
  val archiveUri: String,
  val archiveName: String,
  val archiveSizeBytes: Long?,
  val scan: PackScanResult,
  val images: List<ReviewImage>,
  val documents: List<ReviewDocument>,
  val unverifiedOnly: Boolean = false,
) {
  val selectedImages: Int
    get() = images.count { it.include }

  val selectedDocuments: Int
    get() = documents.count { it.include }

  val unverifiedSelected: Int
    get() = images.count { it.include && it.entry.labelOrigin == LabelOrigin.DERIVED }

  val blankLabels: Int
    get() = images.count { it.include && it.entry.label.isNullOrBlank() }
}

/** Live counters published by the import worker. */
data class PackImportProgress(
  val phase: String = KnowledgePackImportWorker.PHASE_PREPARING,
  val done: Int = 0,
  val total: Int = 0,
  val documents: Int = 0,
  val passages: Int = 0,
  val images: Int = 0,
  val duplicates: Int = 0,
  val resumed: Int = 0,
  val failed: Int = 0,
  val current: String = "",
)

data class PackImportUi(
  val scanning: Boolean = false,
  val scanEntries: Int = 0,
  val review: PackReview? = null,
  val running: Boolean = false,
  val runningArchive: String = "",
  val progress: PackImportProgress = PackImportProgress(),
  val summary: ImportSummary? = null,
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
  val pack: PackImportUi = PackImportUi(),
)

@HiltViewModel
class MedicalAiViewModel @Inject constructor(@ApplicationContext private val context: Context) :
  ViewModel() {

  private val settingsStore = MedicalAiSettingsStore(context)
  private val kb = MedicalKnowledgeBase.get(context)
  private val packStore = PackImportStore(context)
  private val packPrefs = context.getSharedPreferences("medical_ai_pack_import", Context.MODE_PRIVATE)

  private val _uiState = MutableStateFlow(MedicalAiUiState(settings = settingsStore.load()))
  val uiState: StateFlow<MedicalAiUiState> = _uiState.asStateFlow()

  val engineState: StateFlow<EngineState> = MedicalEngineCoordinator.state

  private var generatorModel: Model? = null
  private var job: Job? = null
  private var lastAction: (() -> Unit)? = null
  private var ignoreMemoryCheckOnce = false
  private var scanJob: Job? = null
  private var lastWorkState: WorkInfo.State? = null

  init {
    val s = _uiState.value.settings
    MedicalEngineCoordinator.attach(context, s.releaseInBackground)
    MedicalEngineCoordinator.useTaskPrompts = s.useTaskPrompts
    refreshMemory()
    observePackImport()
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
      val maxChars = emb.maxPassageChars
      var totalPassages = 0
      val skippedNotes = mutableListOf<String>()
      var duplicates = 0
      for ((docIndex, uri) in uris.withIndex()) {
        val sha = withContext(Dispatchers.IO) { MedicalInputs.sha256(context, uri) }
        if (withContext(Dispatchers.IO) { kb.findImportedFile(sha) } != null) {
          duplicates++
          continue
        }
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
          withContext(Dispatchers.IO) { kb.registerImportedFile(sha, ItemKind.TEXT, sourceId, null) }
          totalPassages += doc.passages.size
        } catch (t: Throwable) {
          // Never leave a half-indexed document behind.
          withContext(Dispatchers.IO) { kb.deleteSource(sourceId) }
          throw t
        }
      }
      refreshSources()
      postNotice(
        "Indexed $totalPassages passage(s) from ${uris.size - duplicates} document(s)." +
          (if (duplicates > 0) " Skipped $duplicates already imported." else "") +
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
      val hashes = withContext(Dispatchers.IO) { uris.map { MedicalInputs.sha256(context, it) } }
      val fresh =
        withContext(Dispatchers.IO) {
          val seen = HashSet<String>()
          uris.indices.filter { i -> seen.add(hashes[i]) && kb.findImportedFile(hashes[i]) == null }
        }
      val duplicates = uris.size - fresh.size
      if (fresh.isEmpty()) {
        postNotice("All $duplicates image(s) were already imported; nothing to add.")
        return@launchJob
      }
      val sourceId = withContext(Dispatchers.IO) { kb.addSource(ItemKind.IMAGE, cleanLabel, null) }
      try {
        MedicalEngineCoordinator.withEmbedder(context, emb.spec(ignoreMemory())) { handle ->
          for ((n, i) in fresh.withIndex()) {
            MedicalEngineCoordinator.checkActive()
            val bitmap = MedicalInputs.decodeImage(context, uris[i])
            val stored = MedicalInputs.limitResolution(bitmap, 1024)
            val file = MedicalInputs.saveReferenceImage(stored, kb.imageDir)
            val vector = handle.embedImage(ImageUtils.encodeTga(MedicalInputs.limitResolution(stored, maxSide)))
            kb.inTransaction {
              kb.addItem(
                sourceId, ItemKind.IMAGE, n, null, cleanLabel, file.absolutePath, imageKey, vector,
                ItemMetadata(labelOrigin = LabelOrigin.USER),
              )
              kb.registerImportedFile(hashes[i], ItemKind.IMAGE, sourceId, null)
            }
            setProgress("Indexing image ${n + 1}/${fresh.size}", (n + 1f) / fresh.size)
          }
        }
      } catch (t: Throwable) {
        withContext(Dispatchers.IO) { kb.deleteSource(sourceId) }
        throw t
      }
      refreshSources()
      postNotice(
        "Added ${fresh.size} reference image(s) labelled \"$cleanLabel\"." +
          if (duplicates > 0) " Skipped $duplicates already imported." else ""
      )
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
  // Knowledge packs (bulk ZIP import)

  /** Pass 1: validates the archive and builds the review list. Nothing is imported yet. */
  fun scanKnowledgePack(uri: Uri) {
    val pack = _uiState.value.pack
    if (pack.running) return postNotice("A knowledge pack is already being imported.")
    if (pack.scanning) return
    // Keep read access for the background worker (and for Retry) until the summary is dismissed.
    try {
      context.contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
    } catch (e: SecurityException) {
      Log.w(TAG, "No persistable permission for the pack: ${e.message}")
    }
    scanJob =
      viewModelScope.launch {
        _uiState.update { it.copy(pack = it.pack.copy(scanning = true, scanEntries = 0, review = null)) }
        try {
          val (name, size) = withContext(Dispatchers.IO) { nameAndSize(uri) }
          if (size != null && size > MAX_ARCHIVE_BYTES) {
            throw PackRejectedException(
              "The archive is ${size / (1024 * 1024)} MB; the limit is ${MAX_ARCHIVE_BYTES / (1024 * 1024)} MB."
            )
          }
          val result =
            withContext(Dispatchers.IO) {
              val scope = this
              val input = context.contentResolver.openInputStream(uri) ?: throw IOException("Cannot open $name.")
              input.buffered(64 * 1024).use { stream ->
                KnowledgePackScanner().scan(
                  stream,
                  name,
                  isCancelled = { !scope.isActive },
                  onProgress = { n ->
                    if (n % 25 == 0) _uiState.update { it.copy(pack = it.pack.copy(scanEntries = n)) }
                  },
                )
              }
            }
          if (result.documents.isEmpty() && result.images.isEmpty()) {
            releasePackPermission(uri.toString())
            showError(
              "Nothing to import",
              "${result.archiveName} has no supported files (TXT, MD, CSV, JSON, PDF, JPG, PNG, WebP)." +
                if (result.skipped.isEmpty()) "" else " ${result.skipped.size} file(s) were skipped.",
            )
            return@launch
          }
          _uiState.update {
            it.copy(
              pack =
                it.pack.copy(
                  review =
                    PackReview(
                      archiveUri = uri.toString(),
                      archiveName = result.archiveName,
                      archiveSizeBytes = size,
                      scan = result,
                      images = result.images.map { e -> ReviewImage(e) },
                      documents = result.documents.map { e -> ReviewDocument(e) },
                    )
                )
            )
          }
        } catch (e: CancellationException) {
          releasePackPermission(uri.toString())
        } catch (e: PackRejectedException) {
          releasePackPermission(uri.toString())
          showError("Knowledge pack refused", e.message.orEmpty())
        } catch (e: IOException) {
          releasePackPermission(uri.toString())
          showError("Cannot read the knowledge pack", e.message ?: e.javaClass.simpleName)
        } catch (e: SecurityException) {
          showError("Cannot read the knowledge pack", "Access to the file was denied.")
        } finally {
          _uiState.update { it.copy(pack = it.pack.copy(scanning = false)) }
        }
      }
  }

  fun cancelScan() {
    scanJob?.cancel()
  }

  fun dismissPackReview() {
    val review = _uiState.value.pack.review ?: return
    releasePackPermission(review.archiveUri)
    _uiState.update { it.copy(pack = it.pack.copy(review = null)) }
  }

  fun setPackImageLabel(index: Int, label: String) = updateReview { r ->
    r.copy(
      images =
        r.images.mapIndexed { i, img ->
          if (i != index) img
          else img.copy(entry = img.entry.copy(label = label.take(200), labelOrigin = LabelOrigin.USER))
        }
    )
  }

  fun setPackImageIncluded(index: Int, include: Boolean) = updateReview { r ->
    r.copy(images = r.images.mapIndexed { i, img -> if (i == index) img.copy(include = include) else img })
  }

  fun setPackDocumentIncluded(index: Int, include: Boolean) = updateReview { r ->
    r.copy(documents = r.documents.mapIndexed { i, d -> if (i == index) d.copy(include = include) else d })
  }

  fun setAllPackImagesIncluded(include: Boolean) = updateReview { r ->
    r.copy(images = r.images.map { it.copy(include = include) })
  }

  fun setAllPackDocumentsIncluded(include: Boolean) = updateReview { r ->
    r.copy(documents = r.documents.map { it.copy(include = include) })
  }

  fun setPackUnverifiedOnly(value: Boolean) = updateReview { it.copy(unverifiedOnly = value) }

  /** Writes the reviewed plan and hands it to the background worker. */
  fun startPackImport() {
    val review = _uiState.value.pack.review ?: return
    if (_uiState.value.pack.running) return postNotice("A knowledge pack is already being imported.")
    if (review.selectedDocuments + review.selectedImages == 0) return postNotice("Select at least one file to import.")
    if (review.blankLabels > 0) {
      return postNotice("${review.blankLabels} selected image(s) have an empty label. Enter a label or deselect them.")
    }
    val emb =
      currentEmbedding()
        ?: return showError(
          "Model not available",
          _uiState.value.embeddingProblem ?: "Select an embedding model in the Medical AI settings first.",
        )
    if (review.selectedImages > 0 && emb.imageKey == null) {
      return showError(
        "Incompatible model",
        "${emb.choice.label} has no vision encoder, so it cannot index reference images. Deselect the " +
          "images or choose a text-vision embedding model in Settings.",
      )
    }
    viewModelScope.launch {
      try {
        val plan =
          ImportPlan(
            planId = UUID.randomUUID().toString(),
            archiveUri = review.archiveUri,
            archiveName = review.archiveName,
            embeddingName = emb.choice.name,
            embeddingLabel = emb.choice.label,
            embeddingPath = emb.choice.path,
            documents = review.documents.filter { it.include }.map { ImportPlanItem.from(it.entry) },
            images = review.images.filter { it.include }.map { ImportPlanItem.from(it.entry) },
            skippedInScan = review.scan.skipped.size,
            createdAt = System.currentTimeMillis(),
          )
        withContext(Dispatchers.IO) { packStore.savePlan(plan) }
        // A finished summary of an earlier pack is replaced by this import.
        _uiState.value.pack.summary?.let { dismissSummaryFiles(it.planId, keepPermissionFor = review.archiveUri) }
        KnowledgePackImportWorker.enqueue(context, plan.planId)
        _uiState.update {
          it.copy(
            pack =
              it.pack.copy(
                review = null,
                summary = null,
                running = true,
                runningArchive = plan.archiveName,
                progress = PackImportProgress(total = plan.documents.size + plan.images.size),
              )
          )
        }
      } catch (e: Exception) {
        showError("Could not start the import", e.message ?: e.javaClass.simpleName)
      }
    }
  }

  fun cancelPackImport() {
    KnowledgePackImportWorker.cancel(context)
  }

  /** Runs the same plan again; files that were already imported are recognised by hash and skipped. */
  fun retryPackImport() {
    val summary = _uiState.value.pack.summary ?: return
    if (_uiState.value.pack.running) return
    viewModelScope.launch {
      val plan = withContext(Dispatchers.IO) { packStore.loadPlan(summary.planId) }
      if (plan == null) {
        showError("Cannot retry", "The import plan is no longer available. Import the knowledge pack again.")
        return@launch
      }
      packPrefs.edit().remove(PREF_DISMISSED_PLAN).apply()
      KnowledgePackImportWorker.enqueue(context, plan.planId)
      _uiState.update {
        it.copy(
          pack =
            it.pack.copy(
              summary = null,
              running = true,
              runningArchive = plan.archiveName,
              progress = PackImportProgress(total = plan.documents.size + plan.images.size),
            )
        )
      }
    }
  }

  fun dismissPackSummary() {
    val summary = _uiState.value.pack.summary ?: return
    viewModelScope.launch { dismissSummaryFiles(summary.planId, keepPermissionFor = null) }
    _uiState.update { it.copy(pack = it.pack.copy(summary = null)) }
  }

  private suspend fun dismissSummaryFiles(planId: String, keepPermissionFor: String?) {
    val plan = withContext(Dispatchers.IO) { packStore.loadPlan(planId) }
    if (plan != null && plan.archiveUri != keepPermissionFor) releasePackPermission(plan.archiveUri)
    withContext(Dispatchers.IO) { packStore.delete(planId) }
    packPrefs.edit().putString(PREF_DISMISSED_PLAN, planId).apply()
  }

  private fun observePackImport() {
    viewModelScope.launch {
      WorkManager.getInstance(context)
        .getWorkInfosForUniqueWorkFlow(KnowledgePackImportWorker.UNIQUE_WORK_NAME)
        .collect { infos -> onPackWorkInfo(infos.lastOrNull()) }
    }
  }

  private suspend fun onPackWorkInfo(info: WorkInfo?) {
    if (info == null) return
    val planId =
      info.tags.firstOrNull { it.startsWith(KnowledgePackImportWorker.TAG_PLAN_PREFIX) }
        ?.removePrefix(KnowledgePackImportWorker.TAG_PLAN_PREFIX)
    val previous = lastWorkState
    lastWorkState = info.state
    if (!info.state.isFinished) {
      val d = info.progress
      val plan = planId?.let { withContext(Dispatchers.IO) { packStore.loadPlan(it) } }
      _uiState.update {
        it.copy(
          pack =
            it.pack.copy(
              running = true,
              runningArchive = plan?.archiveName ?: it.pack.runningArchive,
              progress =
                if (d.keyValueMap.isEmpty()) it.pack.progress
                else
                  PackImportProgress(
                    phase = d.getString(KnowledgePackImportWorker.P_PHASE) ?: KnowledgePackImportWorker.PHASE_PREPARING,
                    done = d.getInt(KnowledgePackImportWorker.P_DONE, 0),
                    total = d.getInt(KnowledgePackImportWorker.P_TOTAL, it.pack.progress.total),
                    documents = d.getInt(KnowledgePackImportWorker.P_DOCUMENTS, 0),
                    passages = d.getInt(KnowledgePackImportWorker.P_PASSAGES, 0),
                    images = d.getInt(KnowledgePackImportWorker.P_IMAGES, 0),
                    duplicates = d.getInt(KnowledgePackImportWorker.P_DUPLICATES, 0),
                    resumed = d.getInt(KnowledgePackImportWorker.P_RESUMED, 0),
                    failed = d.getInt(KnowledgePackImportWorker.P_FAILED, 0),
                    current = d.getString(KnowledgePackImportWorker.P_CURRENT).orEmpty(),
                  ),
            )
        )
      }
      // Imported items become searchable as they are committed.
      if (d.getInt(KnowledgePackImportWorker.P_DONE, 0) % 10 == 0) refreshSources()
      return
    }
    val dismissed = packPrefs.getString(PREF_DISMISSED_PLAN, null)
    val summary =
      if (planId == null || planId == dismissed) null
      else
        withContext(Dispatchers.IO) { packStore.loadSummary(planId) }
          ?: withContext(Dispatchers.IO) { packStore.loadPlan(planId) }?.let { plan ->
            // The worker could not write a summary (e.g. it was stopped before starting).
            ImportSummary(
              planId = planId,
              archiveName = plan.archiveName,
              outcome =
                if (info.state == WorkInfo.State.CANCELLED) ImportSummary.OUTCOME_CANCELLED
                else ImportSummary.OUTCOME_FAILED,
              documentsImported = 0,
              passagesIndexed = 0,
              imagesImported = 0,
              duplicatesSkipped = 0,
              alreadyImportedFromThisPack = 0,
              failedFiles = 0,
              skippedInScan = plan.skippedInScan,
              failures = emptyList(),
              fatalError = if (info.state == WorkInfo.State.FAILED) "The import stopped unexpectedly." else null,
              finishedAt = System.currentTimeMillis(),
            )
          }
    _uiState.update { it.copy(pack = it.pack.copy(running = false, summary = summary)) }
    if (previous == null || !previous.isFinished) refreshSources()
  }

  private fun updateReview(transform: (PackReview) -> PackReview) =
    _uiState.update { s -> s.pack.review?.let { s.copy(pack = s.pack.copy(review = transform(it))) } ?: s }

  private fun nameAndSize(uri: Uri): Pair<String, Long?> {
    var name: String? = null
    var size: Long? = null
    context.contentResolver
      .query(uri, arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE), null, null, null)
      ?.use { c ->
        if (c.moveToFirst()) {
          if (!c.isNull(0)) name = c.getString(0)
          if (!c.isNull(1)) size = c.getLong(1)
        }
      }
    return (name ?: uri.lastPathSegment?.substringAfterLast('/') ?: "knowledge-pack.zip") to size
  }

  private fun releasePackPermission(uriString: String) {
    try {
      context.contentResolver.releasePersistableUriPermission(
        Uri.parse(uriString),
        Intent.FLAG_GRANT_READ_URI_PERMISSION,
      )
    } catch (ignored: SecurityException) {}
  }

  private fun showError(title: String, message: String) =
    _uiState.update { it.copy(error = MedicalUiError(title, message, canOverride = false)) }

  // ---------------------------------------------------------------------------------------------
  // Internals

  private fun currentEmbedding(): EmbeddingProfile? {
    val s = _uiState.value
    val choice = s.embeddingChoices.firstOrNull { it.name == s.settings.embeddingModelName } ?: return null
    val facts = s.embeddingFacts ?: return null
    return EmbeddingProfile(choice, facts, s.settings)
  }

  private fun requireEmbedding(): EmbeddingProfile =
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
        val provenance =
          when (m.hit.effectiveLabelOrigin) {
            LabelOrigin.DERIVED -> "unverified label guessed from a file name"
            LabelOrigin.MANIFEST -> "label from a knowledge-pack manifest"
            LabelOrigin.USER -> "label entered by the user"
          }
        appendLine(
          "- \"${m.hit.text.orEmpty()}\" ($provenance; cosine similarity ${"%.2f".format(m.hit.cosineSimilarity)})"
        )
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

  companion object {
    /** Upper bound on the archive file itself (contents are bounded separately by [PackLimits]). */
    const val MAX_ARCHIVE_BYTES = 4L * 1024 * 1024 * 1024
    private const val PREF_DISMISSED_PLAN = "dismissed_plan"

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
