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

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Archive
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties

/** MIME types file managers use for ZIP files (some report them as generic binary). */
val KNOWLEDGE_PACK_MIME_TYPES =
  arrayOf("application/zip", "application/x-zip-compressed", "application/x-zip", "application/octet-stream")

/** "Knowledge pack (ZIP)" card on the Knowledge tab: import button, scan/import progress, summary. */
@Composable
fun KnowledgePackCard(pack: PackImportUi, onImport: () -> Unit, vm: MedicalAiViewModel) {
  Card(modifier = Modifier.fillMaxWidth()) {
    Column(modifier = Modifier.padding(12.dp)) {
      Text("Knowledge pack (ZIP)", style = MaterialTheme.typography.titleSmall)
      Text(
        "Bulk-import documents (TXT, MD, CSV, JSON, text PDF) and labelled reference images (JPG, " +
          "PNG, WebP) from a ZIP, including sub-folders. Labels come from image_manifest.json or " +
          "manifest.json when present; otherwise they are guessed from folder and file names and " +
          "marked unverified. You review every label before anything is imported. Everything is " +
          "processed on this device; nothing in the archive is executed.",
        style = MaterialTheme.typography.labelSmall,
      )
      Spacer(Modifier.height(6.dp))
      when {
        pack.scanning -> {
          Text("Checking archive… ${pack.scanEntries} entries", style = MaterialTheme.typography.bodySmall)
          LinearProgressIndicator(modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp))
          TextButton(onClick = vm::cancelScan) { Text("Cancel") }
        }
        pack.running -> PackProgress(pack, onCancel = vm::cancelPackImport)
        else ->
          OutlinedButton(onClick = onImport) {
            Icon(Icons.Outlined.Archive, contentDescription = null)
            Spacer(Modifier.width(6.dp))
            Text("Import Knowledge Pack")
          }
      }
      pack.summary?.let { summary ->
        if (!pack.running) {
          Spacer(Modifier.height(8.dp))
          PackSummary(summary, onRetry = vm::retryPackImport, onDismiss = vm::dismissPackSummary)
        }
      }
    }
  }
}

@Composable
private fun PackProgress(pack: PackImportUi, onCancel: () -> Unit) {
  val p = pack.progress
  Text(
    "Importing ${pack.runningArchive}" +
      if (p.phase == KnowledgePackImportWorker.PHASE_PREPARING) " — loading the embedding model…" else "",
    style = MaterialTheme.typography.bodySmall,
    fontWeight = FontWeight.SemiBold,
  )
  if (p.total > 0 && p.phase != KnowledgePackImportWorker.PHASE_PREPARING) {
    LinearProgressIndicator(
      progress = { (p.done.toFloat() / p.total).coerceIn(0f, 1f) },
      modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
    )
  } else {
    LinearProgressIndicator(modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp))
  }
  Text(
    "${p.done} / ${p.total} files · ${p.documents} documents · ${p.passages} passages · " +
      "${p.images} images · ${p.duplicates + p.resumed} already present · ${p.failed} failed",
    style = MaterialTheme.typography.labelSmall,
  )
  if (p.current.isNotEmpty()) {
    Text(p.current, style = MaterialTheme.typography.labelSmall, maxLines = 1, overflow = TextOverflow.Ellipsis)
  }
  Text(
    "Runs in the background; you can keep using the app. Imported items are searchable as soon as " +
      "they are indexed.",
    style = MaterialTheme.typography.labelSmall,
  )
  TextButton(onClick = onCancel) { Text("Cancel import") }
}

@Composable
private fun PackSummary(s: ImportSummary, onRetry: () -> Unit, onDismiss: () -> Unit) {
  var showProblems by remember { mutableStateOf(false) }
  val (title, color) =
    when (s.outcome) {
      ImportSummary.OUTCOME_COMPLETED ->
        (if (s.failedFiles == 0) "Import complete" else "Import finished with errors") to
          MaterialTheme.colorScheme.secondaryContainer
      ImportSummary.OUTCOME_CANCELLED -> "Import cancelled" to MaterialTheme.colorScheme.surfaceVariant
      else -> "Import failed" to MaterialTheme.colorScheme.errorContainer
    }
  Card(colors = CardDefaults.cardColors(containerColor = color), modifier = Modifier.fillMaxWidth()) {
    Column(modifier = Modifier.padding(10.dp)) {
      Text("$title — ${s.archiveName}", style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.SemiBold)
      s.fatalError?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
      SummaryLine("Documents imported", s.documentsImported)
      SummaryLine("Passages indexed", s.passagesIndexed)
      SummaryLine("Reference images imported", s.imagesImported)
      SummaryLine("Duplicates skipped (already in the knowledge base)", s.duplicatesSkipped)
      if (s.alreadyImportedFromThisPack > 0) {
        SummaryLine("Already imported by an earlier attempt", s.alreadyImportedFromThisPack)
      }
      SummaryLine("Failed files", s.failedFiles)
      SummaryLine("Skipped while checking the archive (unsupported/unsafe)", s.skippedInScan)
      if (s.failures.isNotEmpty()) {
        TextButton(onClick = { showProblems = !showProblems }) {
          Text(if (showProblems) "Hide details" else "Show ${s.failures.size} problem(s) and notes")
        }
        if (showProblems) {
          for (f in s.failures) {
            Text("• ${f.path}: ${f.reason}", style = MaterialTheme.typography.labelSmall)
          }
          if (s.failures.size >= 200) {
            Text("(only the first 200 are listed)", style = MaterialTheme.typography.labelSmall)
          }
        }
      }
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        if (s.isRetryable) {
          Button(onClick = onRetry) { Text("Retry") }
        }
        TextButton(onClick = onDismiss) { Text("Dismiss") }
      }
      if (s.isRetryable) {
        Text(
          "Retry processes the same selection again; files already imported are recognised by their " +
            "SHA-256 hash and skipped.",
          style = MaterialTheme.typography.labelSmall,
        )
      }
    }
  }
}

@Composable
private fun SummaryLine(label: String, value: Int) {
  Row(modifier = Modifier.fillMaxWidth()) {
    Text(label, style = MaterialTheme.typography.bodySmall, modifier = Modifier.weight(1f))
    Text(value.toString(), style = MaterialTheme.typography.bodySmall, fontWeight = FontWeight.SemiBold)
  }
}

/** Label provenance shown next to every pack image and every image match. */
@Composable
fun LabelOriginBadge(origin: LabelOrigin) {
  val (text, color) =
    when (origin) {
      LabelOrigin.DERIVED -> "Unverified — guessed from file path" to MaterialTheme.colorScheme.errorContainer
      LabelOrigin.MANIFEST -> "From pack manifest" to MaterialTheme.colorScheme.secondaryContainer
      LabelOrigin.USER -> "Your label" to MaterialTheme.colorScheme.tertiaryContainer
    }
  Surface(color = color, shape = MaterialTheme.shapes.small) {
    Text(text, style = MaterialTheme.typography.labelSmall, modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp))
  }
}

/** Full-screen review of a scanned pack: edit labels, choose files, then start the import. */
@Composable
fun KnowledgePackReviewDialog(review: PackReview, embeddingLabel: String?, vm: MedicalAiViewModel) {
  var showSkipped by remember { mutableStateOf(false) }
  Dialog(
    onDismissRequest = vm::dismissPackReview,
    properties = DialogProperties(usePlatformDefaultWidth = false, dismissOnClickOutside = false),
  ) {
    Surface(modifier = Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
      Column(modifier = Modifier.fillMaxSize()) {
        Column(modifier = Modifier.padding(start = 16.dp, end = 16.dp, top = 16.dp)) {
          Text("Review knowledge pack", style = MaterialTheme.typography.titleMedium)
          Text(review.archiveName, style = MaterialTheme.typography.bodySmall, maxLines = 1, overflow = TextOverflow.Ellipsis)
          Text(
            "Labels are annotations for similarity search, not diagnoses. A similar-looking reference " +
              "image does not mean your image shows the same finding.",
            style = MaterialTheme.typography.labelSmall,
          )
        }
        val visibleImages =
          review.images.withIndex().filter { !review.unverifiedOnly || it.value.entry.labelOrigin == LabelOrigin.DERIVED }
        LazyColumn(
          modifier = Modifier.weight(1f).fillMaxWidth(),
          contentPadding = PaddingValues(16.dp),
          verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
          item {
            Card(modifier = Modifier.fillMaxWidth()) {
              Column(modifier = Modifier.padding(10.dp)) {
                val scan = review.scan
                Text(
                  "${scan.documents.size} documents · ${scan.images.size} images · " +
                    "${scan.imagesLabelledByManifest} labelled by manifest · ${scan.skipped.size} skipped",
                  style = MaterialTheme.typography.bodySmall,
                )
                Text(
                  "Expanded size ${scan.totalUncompressedBytes / (1024 * 1024)} MB in ${scan.entryCount} entries" +
                    (review.archiveSizeBytes?.let { " (archive ${it / (1024 * 1024)} MB)" } ?: ""),
                  style = MaterialTheme.typography.labelSmall,
                )
                if (scan.manifestPaths.isNotEmpty()) {
                  Text("Manifests: ${scan.manifestPaths.joinToString()}", style = MaterialTheme.typography.labelSmall)
                }
                Text(
                  "Embedding model: ${embeddingLabel ?: "none selected — choose one in Settings"}",
                  style = MaterialTheme.typography.labelSmall,
                )
                for (w in scan.warnings) {
                  Text("⚠ $w", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.error)
                }
                if (scan.skipped.isNotEmpty()) {
                  TextButton(onClick = { showSkipped = !showSkipped }) {
                    Text(if (showSkipped) "Hide skipped files" else "Show ${scan.skipped.size} skipped file(s)")
                  }
                  if (showSkipped) {
                    for (sk in scan.skipped.take(300)) {
                      Text("• ${sk.path}: ${sk.reason}", style = MaterialTheme.typography.labelSmall)
                    }
                  }
                }
              }
            }
          }
          if (review.documents.isNotEmpty()) {
            item {
              SectionHeader(
                "Documents (${review.selectedDocuments}/${review.documents.size} selected)",
                allSelected = review.selectedDocuments == review.documents.size,
                onSelectAll = vm::setAllPackDocumentsIncluded,
              )
            }
            items(review.documents.withIndex().toList(), key = { "d" + it.index }) { (i, d) ->
              Row(verticalAlignment = Alignment.CenterVertically) {
                Checkbox(checked = d.include, onCheckedChange = { vm.setPackDocumentIncluded(i, it) })
                Column(modifier = Modifier.weight(1f)) {
                  Text(d.entry.path, style = MaterialTheme.typography.bodySmall, maxLines = 2, overflow = TextOverflow.Ellipsis)
                  Text(
                    (if (d.entry.kind == PackFileKind.PDF_DOCUMENT) "PDF" else "Text") +
                      " · ${formatSize(d.entry.sizeBytes)}",
                    style = MaterialTheme.typography.labelSmall,
                  )
                }
              }
            }
          }
          if (review.images.isNotEmpty()) {
            item {
              Column {
                SectionHeader(
                  "Reference images (${review.selectedImages}/${review.images.size} selected)",
                  allSelected = review.selectedImages == review.images.size,
                  onSelectAll = vm::setAllPackImagesIncluded,
                )
                Row(verticalAlignment = Alignment.CenterVertically) {
                  Text(
                    "Show only unverified labels (${review.images.count { it.entry.labelOrigin == LabelOrigin.DERIVED }})",
                    style = MaterialTheme.typography.bodySmall,
                    modifier = Modifier.weight(1f),
                  )
                  Switch(checked = review.unverifiedOnly, onCheckedChange = vm::setPackUnverifiedOnly)
                }
              }
            }
            items(visibleImages, key = { "i" + it.index }) { (i, img) -> ReviewImageRow(i, img, vm) }
          }
        }
        HorizontalDivider()
        Column(modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp)) {
          if (review.unverifiedSelected > 0) {
            Text(
              "${review.unverifiedSelected} selected image(s) keep an unverified, path-derived label. " +
                "They are imported marked as unverified; edit a label to confirm it.",
              style = MaterialTheme.typography.labelSmall,
            )
          }
          if (review.blankLabels > 0) {
            Text(
              "${review.blankLabels} selected image(s) have an empty label.",
              style = MaterialTheme.typography.labelSmall,
              color = MaterialTheme.colorScheme.error,
            )
          }
          Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
            TextButton(onClick = vm::dismissPackReview) { Text("Cancel") }
            Spacer(Modifier.weight(1f))
            val count = review.selectedDocuments + review.selectedImages
            Button(onClick = vm::startPackImport, enabled = count > 0 && review.blankLabels == 0) {
              Text("Import $count file(s)")
            }
          }
        }
      }
    }
  }
}

@Composable
private fun SectionHeader(title: String, allSelected: Boolean, onSelectAll: (Boolean) -> Unit) {
  Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
    Text(title, style = MaterialTheme.typography.titleSmall, modifier = Modifier.weight(1f))
    TextButton(onClick = { onSelectAll(!allSelected) }) { Text(if (allSelected) "Select none" else "Select all") }
  }
}

@Composable
private fun ReviewImageRow(index: Int, img: ReviewImage, vm: MedicalAiViewModel) {
  val e = img.entry
  Card(
    modifier = Modifier.fillMaxWidth(),
    colors =
      CardDefaults.cardColors(
        containerColor =
          if (img.include) MaterialTheme.colorScheme.surfaceVariant else MaterialTheme.colorScheme.surface
      ),
  ) {
    Row(modifier = Modifier.padding(6.dp)) {
      Checkbox(checked = img.include, onCheckedChange = { vm.setPackImageIncluded(index, it) })
      Column(modifier = Modifier.weight(1f)) {
        Text(e.path, style = MaterialTheme.typography.labelMedium, maxLines = 2, overflow = TextOverflow.Ellipsis)
        Spacer(Modifier.height(2.dp))
        LabelOriginBadge(e.labelOrigin ?: LabelOrigin.DERIVED)
        OutlinedTextField(
          value = e.label.orEmpty(),
          onValueChange = { vm.setPackImageLabel(index, it) },
          label = { Text("Label") },
          singleLine = true,
          enabled = img.include,
          isError = img.include && e.label.isNullOrBlank(),
          modifier = Modifier.fillMaxWidth(),
        )
        val credit = listOfNotNull(e.creator?.let { "by $it" }, e.license, e.sourceUrl).joinToString(" · ")
        if (credit.isNotEmpty()) {
          Text(credit, style = MaterialTheme.typography.labelSmall, maxLines = 2, overflow = TextOverflow.Ellipsis, color = Color.Unspecified)
        }
      }
    }
  }
}

private fun formatSize(bytes: Long): String =
  when {
    bytes >= 1024 * 1024 -> "%.1f MB".format(bytes / (1024.0 * 1024))
    bytes >= 1024 -> "${bytes / 1024} KB"
    else -> "$bytes B"
  }
