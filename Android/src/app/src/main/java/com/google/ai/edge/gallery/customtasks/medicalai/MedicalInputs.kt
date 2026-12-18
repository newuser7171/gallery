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
import android.graphics.ImageDecoder
import android.graphics.pdf.PdfRenderer
import android.net.Uri
import android.os.Build
import android.os.ParcelFileDescriptor
import android.provider.OpenableColumns
import java.io.File
import java.io.FileOutputStream
import kotlin.math.max
import kotlin.math.roundToInt

/** A passage extracted from a document, with its 1-based PDF page when known. */
data class DocumentPassage(val text: String, val page: Int?)

data class ExtractedDocument(
  val title: String,
  val passages: List<DocumentPassage>,
  val skippedPages: Int,
)

object MedicalInputs {
  private const val MAX_TEXT_BYTES = 8L * 1024 * 1024
  private const val MAX_PASSAGES_PER_DOCUMENT = 3000
  /** Decoded images are capped so a 50 MP photo cannot exhaust the Java heap. */
  private const val MAX_DECODE_SIDE = 2048
  /** Images whose header claims more pixels than this are refused before decoding (image bombs). */
  const val MAX_SOURCE_PIXELS = 150L * 1000 * 1000

  fun displayName(context: Context, uri: Uri): String {
    context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
      ?.use { c -> if (c.moveToFirst() && !c.isNull(0)) return c.getString(0) }
    return uri.lastPathSegment?.substringAfterLast('/') ?: "document"
  }

  /**
   * Reads a document and splits it into passages sized for the embedding model.
   *
   * Supported: plain text, Markdown, CSV, JSON and PDFs that contain a text layer (Android 15+).
   * Scanned PDFs without text are reported as skipped pages, because no OCR is performed.
   */
  fun extractDocument(context: Context, uri: Uri, maxPassageChars: Int): ExtractedDocument {
    val name = displayName(context, uri)
    val mime = context.contentResolver.getType(uri) ?: ""
    val isPdf = mime == "application/pdf" || name.endsWith(".pdf", ignoreCase = true)
    val pages: List<Pair<String, Int?>>
    var skipped = 0
    if (isPdf) {
      if (Build.VERSION.SDK_INT < Build.VERSION_CODES.VANILLA_ICE_CREAM) {
        throw UnsupportedInputException(
          "Reading PDF text needs Android 15 or newer. Convert the PDF to .txt and add that instead."
        )
      }
      val pfd =
        context.contentResolver.openFileDescriptor(uri, "r")
          ?: throw UnsupportedInputException("Cannot open $name.")
      val (result, skippedPages) = readPdfPages(pfd, name)
      skipped = skippedPages
      pages = result
    } else {
      val looksTextual =
        mime.startsWith("text/") ||
          mime == "application/json" ||
          listOf(".txt", ".md", ".markdown", ".csv", ".tsv", ".json").any {
            name.endsWith(it, ignoreCase = true)
          }
      if (!looksTextual) {
        throw UnsupportedInputException(
          "$name ($mime) is not supported. Add .txt, .md, .csv, .json or text-based PDF files."
        )
      }
      val bytes =
        context.contentResolver.openInputStream(uri)?.use { input ->
          val buffer = java.io.ByteArrayOutputStream()
          val chunk = ByteArray(64 * 1024)
          var total = 0L
          while (true) {
            val n = input.read(chunk)
            if (n < 0) break
            total += n
            if (total > MAX_TEXT_BYTES) {
              throw UnsupportedInputException("$name is larger than 8 MB of text; split it first.")
            }
            buffer.write(chunk, 0, n)
          }
          buffer.toByteArray()
        } ?: throw UnsupportedInputException("Cannot open $name.")
      pages = listOf(String(bytes, Charsets.UTF_8) to null)
    }

    return toPassages(name, pages, skipped, isPdf, maxPassageChars)
  }

  /**
   * Same as [extractDocument] for a file already validated and copied into the app's private cache
   * (knowledge-pack import). [kind] comes from the archive scan, which checked the magic bytes.
   */
  fun extractDocumentFile(file: File, name: String, kind: PackFileKind, maxPassageChars: Int): ExtractedDocument {
    return when (kind) {
      PackFileKind.PDF_DOCUMENT -> {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.VANILLA_ICE_CREAM) {
          throw UnsupportedInputException("Reading PDF text needs Android 15 or newer.")
        }
        val pfd = ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY)
        val (pages, skipped) = readPdfPages(pfd, name)
        toPassages(name, pages, skipped, isPdf = true, maxPassageChars)
      }
      PackFileKind.TEXT_DOCUMENT -> {
        if (file.length() > MAX_TEXT_BYTES) {
          throw UnsupportedInputException("$name is larger than 8 MB of text; split it first.")
        }
        val text = file.readBytes().toString(Charsets.UTF_8).removePrefix("\uFEFF")
        toPassages(name, listOf(text to null), 0, isPdf = false, maxPassageChars)
      }
      PackFileKind.IMAGE -> throw UnsupportedInputException("$name is an image, not a document.")
    }
  }

  /** Reads the text layer of every page; closes [pfd]. Returns (page text, 1-based page) + skipped. */
  @Suppress("NewApi") // Callers check for Android 15 (PdfRenderer.Page.getTextContents).
  private fun readPdfPages(pfd: ParcelFileDescriptor, name: String): Pair<List<Pair<String, Int?>>, Int> {
    val result = mutableListOf<Pair<String, Int?>>()
    var skipped = 0
    try {
      PdfRenderer(pfd).use { renderer ->
        for (i in 0 until renderer.pageCount) {
          renderer.openPage(i).use { page ->
            val text = page.textContents.joinToString("\n") { it.text }.trim()
            if (text.isEmpty()) skipped++ else result += text to (i + 1)
          }
        }
      }
    } catch (e: SecurityException) {
      throw UnsupportedInputException("$name is password-protected or encrypted.", e)
    } catch (e: java.io.IOException) {
      throw UnsupportedInputException("$name is not a readable PDF: ${e.message}", e)
    } finally {
      try {
        pfd.close()
      } catch (ignored: java.io.IOException) {}
    }
    return result to skipped
  }

  private fun toPassages(
    name: String,
    pages: List<Pair<String, Int?>>,
    skipped: Int,
    isPdf: Boolean,
    maxPassageChars: Int,
  ): ExtractedDocument {
    val passages = mutableListOf<DocumentPassage>()
    for ((text, page) in pages) {
      for (chunk in chunkText(text, maxPassageChars)) {
        passages += DocumentPassage(chunk, page)
        if (passages.size >= MAX_PASSAGES_PER_DOCUMENT) break
      }
      if (passages.size >= MAX_PASSAGES_PER_DOCUMENT) break
    }
    if (passages.isEmpty()) {
      throw UnsupportedInputException(
        if (isPdf) "$name has no extractable text (it may be a scanned PDF; OCR is not performed)."
        else "$name is empty."
      )
    }
    return ExtractedDocument(name, passages, skipped)
  }

  /**
   * Paragraph-aware chunking with ~15% overlap. Long paragraphs are split on sentence boundaries,
   * and anything still too long is split hard.
   */
  fun chunkText(raw: String, maxChars: Int): List<String> {
    val text = raw.replace("\r\n", "\n").replace(Regex("[ \\t\\u00A0]+"), " ").trim()
    if (text.isEmpty()) return emptyList()
    val units = mutableListOf<String>()
    for (para in text.split(Regex("\\n\\s*\\n"))) {
      val p = para.replace('\n', ' ').trim()
      if (p.isEmpty()) continue
      if (p.length <= maxChars) {
        units += p
        continue
      }
      for (sentence in p.split(Regex("(?<=[.!?;])\\s+"))) {
        if (sentence.length <= maxChars) units += sentence
        else sentence.chunked(maxChars).forEach { units += it }
      }
    }
    val overlap = maxChars * 15 / 100
    val chunks = mutableListOf<String>()
    val current = StringBuilder()
    for (unit in units) {
      if (current.isNotEmpty() && current.length + 1 + unit.length > maxChars) {
        val done = current.toString()
        chunks += done
        current.clear()
        if (overlap > 0 && done.length > overlap) {
          val tail = done.takeLast(overlap)
          current.append(tail.substringAfter(' ', tail))
        }
      }
      if (current.isNotEmpty()) current.append(' ')
      current.append(unit)
    }
    if (current.isNotBlank()) chunks += current.toString()
    return chunks
  }

  /** Decodes an image (honouring EXIF orientation) into a software ARGB bitmap. */
  fun decodeImage(context: Context, uri: Uri): Bitmap {
    try {
      val source = ImageDecoder.createSource(context.contentResolver, uri)
      return ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
        decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
        val w = info.size.width
        val h = info.size.height
        val longest = max(w, h)
        if (longest > MAX_DECODE_SIDE) {
          val scale = MAX_DECODE_SIDE.toFloat() / longest
          decoder.setTargetSize((w * scale).roundToInt().coerceAtLeast(1), (h * scale).roundToInt().coerceAtLeast(1))
        }
      }
    } catch (e: Exception) {
      throw UnsupportedInputException(
        "Could not decode the image (${e.message}). Use JPEG, PNG, WebP or HEIC; export DICOM " +
          "studies to PNG first.",
        e,
      )
    } catch (e: OutOfMemoryError) {
      throw UnsupportedInputException("The image is too large to decode on this device.", null)
    }
  }

  /**
   * Decodes an image file from the app's private cache. The header is checked first, so a small
   * file that claims an enormous resolution (an image bomb) is refused without allocating it, and
   * large images are subsampled while decoding.
   */
  fun decodeImageFile(file: File, maxSide: Int = MAX_DECODE_SIDE): Bitmap {
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeFile(file.absolutePath, bounds)
    val w = bounds.outWidth
    val h = bounds.outHeight
    if (w <= 0 || h <= 0) throw UnsupportedInputException("Not a decodable image.")
    if (w.toLong() * h > MAX_SOURCE_PIXELS) {
      throw UnsupportedInputException("Image is ${w}x$h pixels, above the ${MAX_SOURCE_PIXELS / 1_000_000} MP limit.")
    }
    try {
      val source = ImageDecoder.createSource(file)
      return ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
        decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
        val longest = max(info.size.width, info.size.height)
        if (longest > maxSide) {
          val scale = maxSide.toFloat() / longest
          decoder.setTargetSize(
            (info.size.width * scale).roundToInt().coerceAtLeast(1),
            (info.size.height * scale).roundToInt().coerceAtLeast(1),
          )
        }
      }
    } catch (e: OutOfMemoryError) {
      throw UnsupportedInputException("The image is too large to decode on this device.", null)
    } catch (e: Exception) {
      throw UnsupportedInputException("Could not decode the image (${e.message}).", e)
    }
  }

  /** SHA-256 of the bytes behind [uri], streamed (used to skip files that were already imported). */
  fun sha256(context: Context, uri: Uri): String =
    context.contentResolver.openInputStream(uri)?.use { Sha256.of(it) }
      ?: throw UnsupportedInputException("Cannot open ${displayName(context, uri)}.")

  /** Scales [bitmap] so its longest side is at most [maxSide] pixels (never upscales). */
  fun limitResolution(bitmap: Bitmap, maxSide: Int): Bitmap {
    val longest = max(bitmap.width, bitmap.height)
    if (longest <= maxSide) return bitmap
    val scale = maxSide.toFloat() / longest
    return Bitmap.createScaledBitmap(
      bitmap,
      (bitmap.width * scale).roundToInt().coerceAtLeast(1),
      (bitmap.height * scale).roundToInt().coerceAtLeast(1),
      true,
    )
  }

  /** Saves a JPEG copy of a reference image inside the task's private directory. */
  fun saveReferenceImage(bitmap: Bitmap, dir: File): File {
    val file = File(dir, "ref_${System.currentTimeMillis()}_${(0..9999).random()}.jpg")
    FileOutputStream(file).use { out -> bitmap.compress(Bitmap.CompressFormat.JPEG, 92, out) }
    return file
  }
}
