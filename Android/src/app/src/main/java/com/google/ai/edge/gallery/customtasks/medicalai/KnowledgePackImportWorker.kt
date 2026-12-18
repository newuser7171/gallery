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

import android.R as AndroidR
import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import android.content.pm.ServiceInfo
import android.net.Uri
import android.os.Process
import android.os.StatFs
import android.util.Log
import androidx.annotation.Keep
import androidx.core.app.NotificationCompat
import androidx.work.CoroutineWorker
import androidx.work.ExistingWorkPolicy
import androidx.work.ForegroundInfo
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import com.google.ai.edge.gallery.R
import com.google.ai.edge.gallery.common.ImageUtils
import com.google.gson.Gson
import java.io.BufferedInputStream
import java.io.File
import java.io.FileOutputStream
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.withContext

private const val TAG = "AGMedicalPackImport"

/** One file the user chose to import (stored in the plan file; strings keep the JSON stable). */
@Keep
data class ImportPlanItem(
  val path: String,
  val kind: String,
  val sizeBytes: Long,
  val label: String? = null,
  val labelOrigin: String? = null,
  val sourceUrl: String? = null,
  val creator: String? = null,
  val license: String? = null,
) {
  fun fileKind(): PackFileKind = PackFileKind.valueOf(kind)

  companion object {
    fun from(entry: PackEntry) =
      ImportPlanItem(
        path = entry.path,
        kind = entry.kind.name,
        sizeBytes = entry.sizeBytes,
        label = entry.label?.trim(),
        labelOrigin = entry.labelOrigin?.dbValue,
        sourceUrl = entry.sourceUrl,
        creator = entry.creator,
        license = entry.license,
      )
  }
}

/** Everything the worker needs; written to a private file because WorkManager input is ≤10 KB. */
@Keep
data class ImportPlan(
  val planId: String,
  val archiveUri: String,
  val archiveName: String,
  val embeddingName: String,
  val embeddingLabel: String,
  val embeddingPath: String,
  val documents: List<ImportPlanItem>,
  val images: List<ImportPlanItem>,
  val skippedInScan: Int,
  val createdAt: Long,
)

@Keep data class ImportFailure(val path: String, val reason: String)

/** Result of one import run, kept on disk so it survives cancellation and process death. */
@Keep
data class ImportSummary(
  val planId: String,
  val archiveName: String,
  /** completed | cancelled | failed */
  val outcome: String,
  val documentsImported: Int,
  val passagesIndexed: Int,
  val imagesImported: Int,
  /** Same content already in the knowledge base from another import. */
  val duplicatesSkipped: Int,
  /** Imported by an earlier, interrupted run of this same pack (a retry resumes after them). */
  val alreadyImportedFromThisPack: Int,
  val failedFiles: Int,
  val skippedInScan: Int,
  val failures: List<ImportFailure>,
  val fatalError: String?,
  val finishedAt: Long,
) {
  val isRetryable: Boolean
    get() = outcome != OUTCOME_COMPLETED || failedFiles > 0

  companion object {
    const val OUTCOME_COMPLETED = "completed"
    const val OUTCOME_CANCELLED = "cancelled"
    const val OUTCOME_FAILED = "failed"
  }
}

/** Plan and summary files under the app's private storage. */
class PackImportStore(context: Context) {
  private val dir = File(context.filesDir, "medical_ai/imports").apply { mkdirs() }
  private val gson = Gson()

  private fun planFile(id: String) = File(dir, "plan_${safeId(id)}.json")

  private fun summaryFile(id: String) = File(dir, "summary_${safeId(id)}.json")

  fun savePlan(plan: ImportPlan) = writeAtomically(planFile(plan.planId), gson.toJson(plan))

  fun loadPlan(id: String): ImportPlan? = read(planFile(id), ImportPlan::class.java)

  fun saveSummary(summary: ImportSummary) =
    writeAtomically(summaryFile(summary.planId), gson.toJson(summary))

  fun loadSummary(id: String): ImportSummary? = read(summaryFile(id), ImportSummary::class.java)

  fun delete(id: String) {
    planFile(id).delete()
    summaryFile(id).delete()
  }

  private fun <T> read(file: File, type: Class<T>): T? =
    try {
      if (file.exists()) gson.fromJson(file.readText(), type) else null
    } catch (e: Exception) {
      Log.w(TAG, "Unreadable ${file.name}: ${e.message}")
      null
    }

  private fun writeAtomically(file: File, text: String) {
    val tmp = File(file.parentFile, file.name + ".tmp")
    tmp.writeText(text)
    if (!tmp.renameTo(file)) {
      file.delete()
      tmp.renameTo(file)
    }
  }

  /** Plan ids are UUIDs generated by the app; anything else is rejected rather than used as a path. */
  private fun safeId(id: String): String {
    require(id.matches(Regex("[A-Za-z0-9-]{1,64}"))) { "Invalid plan id" }
    return id
  }
}

/**
 * Imports the files selected from a knowledge pack: streams the ZIP once more (never extracting it
 * as a whole), copies one entry at a time to a private temp file while hashing it, skips content
 * that is already in the knowledge base, then extracts passages / decodes images and embeds them
 * with the shared Medical AI embedding engine. Runs as a foreground `dataSync` job so the import
 * continues while the user does other things.
 */
class KnowledgePackImportWorker(context: Context, params: WorkerParameters) :
  CoroutineWorker(context, params) {

  private val notificationManager =
    context.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
  private val notificationId = params.id.hashCode()
  private val store = PackImportStore(context)
  private val limits = PackLimits()

  private class Stats {
    var done = 0
    var total = 0
    var documents = 0
    var passages = 0
    var images = 0
    var duplicates = 0
    var resumed = 0
    var failedCount = 0
    val failures = mutableListOf<ImportFailure>()
    var current = ""
    var phase = PHASE_PREPARING

    fun fail(path: String, reason: String) {
      failedCount++
      note(path, reason)
    }

    /** Reported in the summary without counting the file as failed. */
    fun note(path: String, reason: String) {
      if (failures.size < MAX_REPORTED_FAILURES) failures += ImportFailure(path, reason.take(300))
    }
  }

  private var lastProgressAt = 0L
  private var lastNotificationAt = 0L

  override suspend fun doWork(): Result =
    withContext(Dispatchers.IO) {
      try {
        Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
      } catch (ignored: Exception) {}
      val planId = inputData.getString(KEY_PLAN_ID) ?: return@withContext Result.failure()
      val plan =
        store.loadPlan(planId)
          ?: return@withContext Result.failure(workDataOf(KEY_PLAN_ID to planId))
      val stats = Stats().apply { total = plan.documents.size + plan.images.size }
      val tempDir = File(applicationContext.cacheDir, "medical_ai_import/${plan.planId}")
      ensureChannel()
      try {
        safeSetForeground(stats)
        runImport(plan, stats, tempDir)
        store.saveSummary(summaryOf(plan, stats, ImportSummary.OUTCOME_COMPLETED, null))
        Result.success(workDataOf(KEY_PLAN_ID to planId))
      } catch (e: CancellationException) {
        withContext(NonCancellable) {
          store.saveSummary(summaryOf(plan, stats, ImportSummary.OUTCOME_CANCELLED, null))
        }
        throw e
      } catch (e: Throwable) {
        val message =
          when (e) {
            is MedicalAiException -> "${e.title}: ${e.message}"
            is PackRejectedException -> "Knowledge pack refused: ${e.message}"
            is OutOfMemoryError -> "The app ran out of memory during the import."
            is SecurityException ->
              "Access to the archive was revoked. Select the knowledge pack again."
            else -> e.message ?: e.javaClass.simpleName
          }
        Log.e(TAG, "Import failed", e)
        store.saveSummary(summaryOf(plan, stats, ImportSummary.OUTCOME_FAILED, message))
        Result.failure(workDataOf(KEY_PLAN_ID to planId))
      } finally {
        withContext(NonCancellable) {
          tempDir.deleteRecursively()
          try {
            MedicalEngineCoordinator.releaseEmbedder()
          } catch (e: Exception) {
            Log.w(TAG, "Releasing the embedder failed: ${e.message}")
          }
        }
      }
    }

  private suspend fun runImport(plan: ImportPlan, stats: Stats, tempDir: File) {
    val context = applicationContext
    val kb = MedicalKnowledgeBase.get(context)
    val settings = MedicalAiSettingsStore(context).load()
    MedicalEngineCoordinator.attach(context, settings.releaseInBackground)
    MedicalEngineCoordinator.useTaskPrompts = settings.useTaskPrompts

    if (!File(plan.embeddingPath).isFile) {
      throw MissingModelException("The embedding model ${plan.embeddingLabel} is no longer on this device.")
    }
    val facts = MedicalEngineCoordinator.inspectEmbeddingModel(plan.embeddingPath)
    val profile =
      EmbeddingProfile(EmbeddingChoice(plan.embeddingName, plan.embeddingLabel, plan.embeddingPath), facts, settings)
    checkStorage(plan)

    // A document whose run was killed mid-way has passages but no registered hash: remove it so
    // the retry imports it cleanly instead of duplicating it.
    kb.deleteUnfinishedPackDocuments(docOriginPrefix(plan.planId))

    tempDir.deleteRecursively()
    if (!tempDir.mkdirs()) throw java.io.IOException("Cannot create the temporary import folder.")
    val wanted = (plan.documents + plan.images).associateBy { it.path }
    val seen = HashSet<String>()
    stats.phase = PHASE_IMPORTING
    publish(stats, force = true)

    val input =
      context.contentResolver.openInputStream(Uri.parse(plan.archiveUri))
        ?: throw java.io.IOException("Cannot open ${plan.archiveName}.")
    BufferedInputStream(input, 64 * 1024).use { raw ->
      SafeZipReader(raw, limits).use { reader ->
        while (true) {
          val (path, content) = reader.nextFileEntry { isStopped } ?: break
          val item = wanted[path] ?: continue
          if (!seen.add(path)) continue
          MedicalEngineCoordinator.checkActive()
          stats.current = path
          publish(stats)
          importEntry(plan, item, content, kb, profile, settings, stats, tempDir)
          stats.done++
          publish(stats)
        }
      }
    }
    for (missing in wanted.keys - seen) {
      stats.fail(missing, "Not found in the archive (the file changed since it was scanned).")
      stats.done++
    }
    stats.phase = PHASE_FINISHING
    stats.current = ""
    publish(stats, force = true)
  }

  private suspend fun importEntry(
    plan: ImportPlan,
    item: ImportPlanItem,
    content: GuardedEntryStream,
    kb: MedicalKnowledgeBase,
    profile: EmbeddingProfile,
    settings: MedicalAiSettings,
    stats: Stats,
    tempDir: File,
  ) {
    val kind = item.fileKind()
    val tmp = File(tempDir, "entry.${PackFileTypes.extension(item.path).ifEmpty { "bin" }}")
    try {
      content.setLimit(limits.maxBytesFor(kind))
      val sha =
        try {
          FileOutputStream(tmp).use { out -> Sha256.copyAndHash(content, out) }
        } catch (e: EntryTooLargeException) {
          stats.fail(item.path, "File ${e.message}")
          return
        }
      // Re-check the type on the bytes actually imported (the archive may have changed since the scan).
      val prefix = readPrefix(tmp, PackFileTypes.SNIFF_BYTES)
      if (!PackFileTypes.contentMatches(kind, prefix, prefix.size)) {
        stats.fail(item.path, "Content does not match its file type.")
        return
      }
      val known = withContext(Dispatchers.IO) { kb.findImportedFile(sha) }
      if (known != null) {
        if (known.origin?.startsWith(packOriginPrefix(plan.planId)) == true) stats.resumed++
        else stats.duplicates++
        return
      }
      try {
        when (kind) {
          PackFileKind.IMAGE -> importImage(plan, item, tmp, sha, kb, profile, settings, stats)
          PackFileKind.TEXT_DOCUMENT,
          PackFileKind.PDF_DOCUMENT -> importDocument(plan, item, kind, tmp, sha, kb, profile, stats)
        }
      } catch (e: UnsupportedInputException) {
        stats.fail(item.path, e.message ?: "Unreadable file.")
      } catch (e: InferenceException) {
        stats.fail(item.path, e.message ?: "The embedding model failed on this file.")
      }
    } finally {
      tmp.delete()
    }
  }

  private suspend fun importDocument(
    plan: ImportPlan,
    item: ImportPlanItem,
    kind: PackFileKind,
    file: File,
    sha: String,
    kb: MedicalKnowledgeBase,
    profile: EmbeddingProfile,
    stats: Stats,
  ) {
    val name = item.path.substringAfterLast('/')
    val doc = MedicalInputs.extractDocumentFile(file, name, kind, profile.maxPassageChars)
    val sourceId = kb.addSource(ItemKind.TEXT, item.path, docOriginPrefix(plan.planId) + item.path)
    var added = 0
    try {
      val meta = ItemMetadata(relPath = item.path)
      for (batch in doc.passages.withIndex().chunked(EMBED_BATCH)) {
        MedicalEngineCoordinator.checkActive()
        val vectors =
          MedicalEngineCoordinator.withEmbedder(applicationContext, profile.spec(ignoreMemory = false)) { h ->
            batch.map { (_, p) ->
              MedicalEngineCoordinator.checkActive()
              h.embedText(p.text, TextRole.DOCUMENT, doc.title)
            }
          }
        kb.inTransaction {
          for ((j, indexed) in batch.withIndex()) {
            val p = indexed.value
            kb.addItem(sourceId, ItemKind.TEXT, indexed.index, p.page, p.text, null, profile.textKey, vectors[j], meta)
          }
        }
        added += batch.size
        stats.passages += batch.size
        publish(stats)
      }
      kb.registerImportedFile(sha, ItemKind.TEXT, sourceId, item.path)
      stats.documents++
      if (doc.skippedPages > 0) {
        stats.note(item.path, "Imported, but ${doc.skippedPages} page(s) without a text layer were skipped (no OCR).")
      }
    } catch (t: Throwable) {
      withContext(NonCancellable) { kb.deleteSource(sourceId) }
      stats.passages -= added
      throw t
    }
  }

  private suspend fun importImage(
    plan: ImportPlan,
    item: ImportPlanItem,
    file: File,
    sha: String,
    kb: MedicalKnowledgeBase,
    profile: EmbeddingProfile,
    settings: MedicalAiSettings,
    stats: Stats,
  ) {
    val imageKey =
      profile.imageKey
        ?: throw UnsupportedInputException(
          "${profile.choice.label} has no vision encoder, so images cannot be indexed."
        )
    val label = item.label?.trim().orEmpty()
    if (label.isEmpty()) throw UnsupportedInputException("The image has no label.")
    val decoded = MedicalInputs.decodeImageFile(file)
    val stored = MedicalInputs.limitResolution(decoded, STORED_IMAGE_MAX_SIDE)
    if (stored !== decoded) decoded.recycle()
    val saved = MedicalInputs.saveReferenceImage(stored, kb.imageDir)
    try {
      val forEmbedding = MedicalInputs.limitResolution(stored, settings.imageMaxSide)
      val vector =
        MedicalEngineCoordinator.withEmbedder(applicationContext, profile.spec(ignoreMemory = false)) { h ->
          h.embedImage(ImageUtils.encodeTga(forEmbedding))
        }
      if (forEmbedding !== stored) forEmbedding.recycle()
      val origin = imageOrigin(plan.planId)
      val sourceId =
        kb.findSourceByOrigin(origin)
          ?: kb.addSource(ItemKind.IMAGE, "${plan.archiveName} · reference images", origin)
      kb.inTransaction {
        kb.addItem(
          sourceId,
          ItemKind.IMAGE,
          stats.images,
          null,
          label,
          saved.absolutePath,
          imageKey,
          vector,
          ItemMetadata(
            labelOrigin = LabelOrigin.fromDb(item.labelOrigin) ?: LabelOrigin.DERIVED,
            sourceUrl = item.sourceUrl,
            creator = item.creator,
            license = item.license,
            relPath = item.path,
          ),
        )
        kb.registerImportedFile(sha, ItemKind.IMAGE, sourceId, item.path)
      }
      stats.images++
    } catch (t: Throwable) {
      saved.delete()
      throw t
    } finally {
      stored.recycle()
    }
  }

  /** Refuses to start when the device clearly lacks room for the copies, images and vectors. */
  private fun checkStorage(plan: ImportPlan) {
    val all = plan.documents + plan.images
    if (all.isEmpty()) return
    val available = StatFs(applicationContext.filesDir.absolutePath).availableBytes
    val cacheAvailable = StatFs(applicationContext.cacheDir.absolutePath).availableBytes
    val largest = all.maxOf { it.sizeBytes }
    val textBytes = plan.documents.filter { it.kind == PackFileKind.TEXT_DOCUMENT.name }.sumOf { it.sizeBytes }
    val pdfBytes = plan.documents.filter { it.kind == PackFileKind.PDF_DOCUMENT.name }.sumOf { it.sizeBytes }
    // Stored JPEGs (≤1024 px) + vectors, passage text with vectors (~2x), a PDF's text layer, margin.
    val needed = plan.images.size * 450_000L + textBytes * 2 + pdfBytes / 4 + STORAGE_MARGIN_BYTES
    if (cacheAvailable < largest + STORAGE_MARGIN_BYTES / 2 || available < needed) {
      throw InsufficientStorageException(
        "About ${mb(needed + largest)} MB of free storage is needed but only ${mb(minOf(available, cacheAvailable))} MB " +
          "is available. Free some space or import fewer files."
      )
    }
  }

  private suspend fun publish(stats: Stats, force: Boolean = false) {
    val now = System.currentTimeMillis()
    if (!force && now - lastProgressAt < PROGRESS_INTERVAL_MS) return
    lastProgressAt = now
    try {
      setProgress(
        workDataOf(
          P_PHASE to stats.phase,
          P_DONE to stats.done,
          P_TOTAL to stats.total,
          P_DOCUMENTS to stats.documents,
          P_PASSAGES to stats.passages,
          P_IMAGES to stats.images,
          P_DUPLICATES to stats.duplicates,
          P_RESUMED to stats.resumed,
          P_FAILED to stats.failedCount,
          P_CURRENT to stats.current.takeLast(160),
        )
      )
    } catch (e: Exception) {
      if (e is CancellationException) throw e
    }
    if (force || now - lastNotificationAt > NOTIFICATION_INTERVAL_MS) {
      lastNotificationAt = now
      safeSetForeground(stats)
    }
  }

  private suspend fun safeSetForeground(stats: Stats) {
    try {
      setForeground(foregroundInfo(stats))
    } catch (e: Exception) {
      if (e is CancellationException) throw e
      Log.w(TAG, "Unable to run as a foreground service: ${e.message}")
    }
  }

  private fun foregroundInfo(stats: Stats): ForegroundInfo {
    val text =
      if (stats.phase == PHASE_PREPARING || stats.total == 0) "Preparing knowledge pack…"
      else "Imported ${stats.done} of ${stats.total} files · ${stats.passages} passages · ${stats.images} images"
    val notification =
      NotificationCompat.Builder(applicationContext, CHANNEL_ID)
        .setContentTitle(applicationContext.getString(R.string.medical_ai_import_channel_name))
        .setContentText(text)
        .setSmallIcon(AndroidR.drawable.stat_sys_download)
        .setOngoing(true)
        .setOnlyAlertOnce(true)
        .setProgress(stats.total, stats.done, stats.phase == PHASE_PREPARING)
        .setPriority(NotificationCompat.PRIORITY_LOW)
        .build()
    return ForegroundInfo(notificationId, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
  }

  private fun ensureChannel() {
    val channel =
      NotificationChannel(
          CHANNEL_ID,
          applicationContext.getString(R.string.medical_ai_import_channel_name),
          NotificationManager.IMPORTANCE_LOW,
        )
        .apply { description = applicationContext.getString(R.string.medical_ai_import_channel_desc) }
    notificationManager.createNotificationChannel(channel)
  }

  private fun summaryOf(plan: ImportPlan, s: Stats, outcome: String, fatal: String?) =
    ImportSummary(
      planId = plan.planId,
      archiveName = plan.archiveName,
      outcome = outcome,
      documentsImported = s.documents,
      passagesIndexed = s.passages,
      imagesImported = s.images,
      duplicatesSkipped = s.duplicates,
      alreadyImportedFromThisPack = s.resumed,
      failedFiles = s.failedCount,
      skippedInScan = plan.skippedInScan,
      failures = s.failures.toList(),
      fatalError = fatal,
      finishedAt = System.currentTimeMillis(),
    )

  companion object {
    const val UNIQUE_WORK_NAME = "medical_ai_knowledge_pack_import"
    const val TAG_PLAN_PREFIX = "medical_ai_plan:"
    const val KEY_PLAN_ID = "plan_id"

    const val P_PHASE = "phase"
    const val P_DONE = "done"
    const val P_TOTAL = "total"
    const val P_DOCUMENTS = "documents"
    const val P_PASSAGES = "passages"
    const val P_IMAGES = "images"
    const val P_DUPLICATES = "duplicates"
    const val P_RESUMED = "resumed"
    const val P_FAILED = "failed"
    const val P_CURRENT = "current"

    const val PHASE_PREPARING = "preparing"
    const val PHASE_IMPORTING = "importing"
    const val PHASE_FINISHING = "finishing"

    private const val CHANNEL_ID = "medical_ai_import"
    private const val EMBED_BATCH = 16
    private const val STORED_IMAGE_MAX_SIDE = 1024
    private const val MAX_REPORTED_FAILURES = 200
    private const val PROGRESS_INTERVAL_MS = 300L
    private const val NOTIFICATION_INTERVAL_MS = 1500L
    private const val STORAGE_MARGIN_BYTES = 64L * 1024 * 1024

    fun packOriginPrefix(planId: String) = "${MedicalKnowledgeBase.PACK_ORIGIN_PREFIX}$planId:"

    fun docOriginPrefix(planId: String) = packOriginPrefix(planId) + "doc:"

    fun imageOrigin(planId: String) = packOriginPrefix(planId) + "images"

    private fun mb(bytes: Long) = bytes / (1024 * 1024)

    private fun readPrefix(file: File, max: Int): ByteArray =
      file.inputStream().use { input ->
        val buf = ByteArray(max)
        var total = 0
        while (total < max) {
          val n = input.read(buf, total, max - total)
          if (n <= 0) break
          total += n
        }
        buf.copyOf(total)
      }

    /** Starts (or restarts, for retry) the import of a saved plan. */
    fun enqueue(context: Context, planId: String) {
      val request =
        OneTimeWorkRequestBuilder<KnowledgePackImportWorker>()
          .setInputData(workDataOf(KEY_PLAN_ID to planId))
          .addTag(UNIQUE_WORK_NAME)
          .addTag(TAG_PLAN_PREFIX + planId)
          .build()
      WorkManager.getInstance(context).enqueueUniqueWork(UNIQUE_WORK_NAME, ExistingWorkPolicy.REPLACE, request)
    }

    fun cancel(context: Context) {
      WorkManager.getInstance(context).cancelUniqueWork(UNIQUE_WORK_NAME)
    }
  }
}
