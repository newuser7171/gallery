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

// Pure-JVM logic for knowledge-pack (ZIP) import: no android.* imports, so it is unit-tested on the
// JVM. Archive contents are only ever read as bytes; nothing from an archive is executed, loaded as
// code, or written outside the app's private directories under a name taken from the archive.

import com.google.gson.JsonElement
import com.google.gson.JsonObject
import com.google.gson.JsonParser
import java.io.FilterInputStream
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.charset.CodingErrorAction
import java.security.MessageDigest
import java.util.Locale
import java.util.zip.ZipException
import java.util.zip.ZipInputStream

/** What a file inside a knowledge pack is treated as. */
enum class PackFileKind {
  TEXT_DOCUMENT,
  PDF_DOCUMENT,
  IMAGE,
}

/** Where an image label came from. Stored with each item so the UI can show its provenance. */
enum class LabelOrigin(val dbValue: String, val description: String) {
  /** Typed or reviewed by the user. */
  USER("user", "Label set by you"),
  /** Provided by the pack's manifest (the pack author's annotation). */
  MANIFEST("manifest", "Label from the pack manifest"),
  /** Guessed from folder and file names; an unverified annotation. */
  DERIVED("derived", "Unverified label derived from the file path");

  companion object {
    fun fromDb(value: String?): LabelOrigin? = entries.firstOrNull { it.dbValue == value }
  }
}

/** Security and resource limits for archive import. */
data class PackLimits(
  val maxEntries: Int = 20_000,
  val maxTotalUncompressedBytes: Long = 8L * 1024 * 1024 * 1024,
  val maxTextDocumentBytes: Long = 8L * 1024 * 1024,
  val maxPdfBytes: Long = 96L * 1024 * 1024,
  val maxImageBytes: Long = 40L * 1024 * 1024,
  val maxManifestBytes: Long = 4L * 1024 * 1024,
  /** Uncompressed:compressed ratio above which an entry is treated as a decompression bomb. */
  val maxCompressionRatio: Long = 100,
  /** The ratio check only applies once an entry has produced this many bytes. */
  val ratioCheckThresholdBytes: Long = 1024L * 1024,
  val maxPathLength: Int = 1024,
  val maxPathDepth: Int = 32,
) {
  fun maxBytesFor(kind: PackFileKind): Long =
    when (kind) {
      PackFileKind.TEXT_DOCUMENT -> maxTextDocumentBytes
      PackFileKind.PDF_DOCUMENT -> maxPdfBytes
      PackFileKind.IMAGE -> maxImageBytes
    }
}

/** The whole archive was refused (unsafe or over a global limit). Nothing is imported. */
class PackRejectedException(message: String) : IOException(message)

/** A single entry exceeded its limit; the entry is skipped. */
class EntryTooLargeException(message: String) : IOException(message)

object ZipPathSafety {
  private val DRIVE_LETTER = Regex("^[A-Za-z]:")

  /**
   * Returns a normalised, relative, forward-slash path for a ZIP entry name, or null if the name is
   * unsafe (absolute, drive-qualified, contains `..` segments or control characters) or exceeds
   * [limits]. Callers must treat null as "reject" and never use the raw name for file I/O.
   */
  fun normalize(rawName: String, limits: PackLimits = PackLimits()): String? {
    if (rawName.isEmpty() || rawName.length > limits.maxPathLength) return null
    if (rawName.any { it == '\u0000' || it.code < 0x20 }) return null
    val name = rawName.replace('\\', '/')
    if (name.startsWith("/") || DRIVE_LETTER.containsMatchIn(name)) return null
    val parts = mutableListOf<String>()
    for (segment in name.split('/')) {
      when (segment) {
        "",
        "." -> continue
        ".." -> return null
        else -> parts += segment
      }
    }
    if (parts.isEmpty() || parts.size > limits.maxPathDepth) return null
    return parts.joinToString("/")
  }

  /** Files that archivers add and that are never content (macOS forks, Windows thumbnails). */
  fun isJunk(path: String): Boolean {
    val segments = path.split('/')
    if (segments.any { it == "__MACOSX" }) return true
    val name = segments.last()
    return name.startsWith(".") || name.equals("Thumbs.db", ignoreCase = true) ||
      name.equals("desktop.ini", ignoreCase = true)
  }
}

object PackFileTypes {
  private val TEXT_EXTENSIONS = setOf("txt", "md", "markdown", "csv", "tsv", "json")
  private val IMAGE_EXTENSIONS = setOf("jpg", "jpeg", "png", "webp")
  private val MANIFEST_NAMES = setOf("image_manifest.json", "manifest.json")

  /** Bytes of each entry kept for content sniffing. */
  const val SNIFF_BYTES = 8192

  fun extension(path: String): String =
    path.substringAfterLast('/').substringAfterLast('.', "").lowercase(Locale.ROOT)

  fun isManifest(path: String): Boolean =
    path.substringAfterLast('/').lowercase(Locale.ROOT) in MANIFEST_NAMES

  fun isNestedArchive(path: String): Boolean =
    extension(path) in setOf("zip", "7z", "rar", "tar", "gz", "tgz", "bz2", "xz", "jar", "apk")

  /** Classifies by extension only; [contentMatches] must confirm before import. */
  fun kindForExtension(path: String): PackFileKind? =
    when (extension(path)) {
      in TEXT_EXTENSIONS -> PackFileKind.TEXT_DOCUMENT
      "pdf" -> PackFileKind.PDF_DOCUMENT
      in IMAGE_EXTENSIONS -> PackFileKind.IMAGE
      else -> null
    }

  /** Checks magic bytes (or text validity) so a renamed binary is never treated as content. */
  fun contentMatches(kind: PackFileKind, prefix: ByteArray, length: Int): Boolean =
    when (kind) {
      PackFileKind.PDF_DOCUMENT -> isPdf(prefix, length)
      PackFileKind.IMAGE -> isJpeg(prefix, length) || isPng(prefix, length) || isWebp(prefix, length)
      PackFileKind.TEXT_DOCUMENT -> looksLikeUtf8Text(prefix, length)
    }

  fun isJpeg(b: ByteArray, n: Int) =
    n >= 3 && b[0] == 0xFF.toByte() && b[1] == 0xD8.toByte() && b[2] == 0xFF.toByte()

  fun isPng(b: ByteArray, n: Int): Boolean {
    val sig = byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A)
    return n >= sig.size && sig.indices.all { b[it] == sig[it] }
  }

  fun isWebp(b: ByteArray, n: Int) =
    n >= 12 && ascii(b, 0, 4) == "RIFF" && ascii(b, 8, 4) == "WEBP"

  /** PDF allows a little junk before the header; accept `%PDF-` within the first 1 KB. */
  fun isPdf(b: ByteArray, n: Int): Boolean {
    val limit = minOf(n, 1024) - 5
    for (i in 0..limit) {
      if (b[i] == '%'.code.toByte() && ascii(b, i, 5) == "%PDF-") return true
    }
    return false
  }

  /** UTF-8 (optionally with BOM), no NUL bytes. A multi-byte char cut at the end is tolerated. */
  fun looksLikeUtf8Text(b: ByteArray, n: Int): Boolean {
    if (n == 0) return true
    for (i in 0 until n) if (b[i] == 0.toByte()) return false
    val decoder =
      Charsets.UTF_8.newDecoder()
        .onMalformedInput(CodingErrorAction.REPORT)
        .onUnmappableCharacter(CodingErrorAction.REPORT)
    val out = java.nio.CharBuffer.allocate(n + 1)
    val result = decoder.decode(ByteBuffer.wrap(b, 0, n), out, /* endOfInput= */ false)
    return !result.isError
  }

  private fun ascii(b: ByteArray, offset: Int, len: Int): String =
    if (offset + len > b.size) "" else String(b, offset, len, Charsets.US_ASCII)
}

/** One image annotation read from a manifest. Paths are relative to the manifest's folder. */
data class ManifestRecord(
  val file: String,
  val label: String?,
  val sourceUrl: String?,
  val creator: String?,
  val license: String?,
)

class ManifestParseException(message: String) : Exception(message)

object ManifestParser {
  private val FILE_KEYS = listOf("file", "filename", "file_name", "path", "image", "relative_path", "name")
  private val LABEL_KEYS = listOf("label", "suggested_label", "caption", "title", "description")
  private val URL_KEYS = listOf("source_url", "sourceUrl", "url", "source")
  private val CREATOR_KEYS = listOf("creator", "author", "artist", "attribution")
  private val LICENSE_KEYS = listOf("license", "licence", "license_name", "license_url")
  private val LIST_KEYS = listOf("images", "items", "files", "entries", "data")

  /**
   * Accepts the common shapes: a list of objects, an object holding such a list under
   * images/items/files/entries/data, or a map of filename -> object or filename -> label string.
   */
  fun parse(json: String): List<ManifestRecord> {
    val root =
      try {
        JsonParser.parseString(json)
      } catch (e: Exception) {
        throw ManifestParseException("Manifest is not valid JSON: ${e.message?.take(120)}")
      }
    val records = mutableListOf<ManifestRecord>()
    when {
      root.isJsonArray -> root.asJsonArray.forEach { el -> recordFrom(el, null)?.let(records::add) }
      root.isJsonObject -> {
        val obj = root.asJsonObject
        val listKey = LIST_KEYS.firstOrNull { obj.has(it) && obj.get(it).isJsonArray }
        if (listKey != null) {
          obj.getAsJsonArray(listKey).forEach { el -> recordFrom(el, null)?.let(records::add) }
        } else {
          for ((key, value) in obj.entrySet()) recordFrom(value, key)?.let(records::add)
        }
      }
      else -> throw ManifestParseException("Manifest must be a JSON array or object.")
    }
    return records
  }

  private fun recordFrom(el: JsonElement, keyAsFile: String?): ManifestRecord? {
    if (el.isJsonPrimitive && el.asJsonPrimitive.isString && keyAsFile != null) {
      return ManifestRecord(keyAsFile, el.asString.trim().ifEmpty { null }, null, null, null)
    }
    if (!el.isJsonObject) return null
    val o = el.asJsonObject
    val file = string(o, FILE_KEYS) ?: keyAsFile ?: return null
    return ManifestRecord(
      file = file,
      label = string(o, LABEL_KEYS),
      sourceUrl = string(o, URL_KEYS),
      creator = string(o, CREATOR_KEYS),
      license = string(o, LICENSE_KEYS),
    )
  }

  private fun string(o: JsonObject, keys: List<String>): String? {
    for (k in keys) {
      val v = o.get(k) ?: continue
      if (v.isJsonPrimitive) return v.asString.trim().ifEmpty { null }?.take(500)
    }
    return null
  }
}

object LabelDeriver {
  private val GENERIC_DIRS =
    setOf("images", "image", "img", "imgs", "pictures", "photos", "data", "dataset", "files", "reference",
      "references", "reference images", "train", "test", "val", "valid", "validation")
  private val GENERIC_STEM_TOKENS =
    setOf("img", "image", "dsc", "pic", "photo", "scan", "copy", "final", "case", "sample", "example", "fig", "figure")

  /**
   * Builds a provisional label from folder names and the file name, e.g.
   * `chest_xray/pneumothorax/case-012.png` -> "chest xray / pneumothorax". It is an unverified
   * annotation and is always stored with [LabelOrigin.DERIVED].
   */
  fun derive(relPath: String): String {
    val segments = relPath.split('/')
    val dirs =
      segments.dropLast(1).map(::humanize).filter { it.isNotEmpty() && it.lowercase() !in GENERIC_DIRS }
    val stemTokens =
      humanize(segments.last().substringBeforeLast('.'))
        .split(' ')
        .filter { t ->
          // Drop numbering ("012", "IMG1"): a token whose letters are generic or absent.
          val letters = t.trimEnd(Char::isDigit).lowercase()
          letters.isNotEmpty() && letters !in GENERIC_STEM_TOKENS
        }
    val stem = stemTokens.joinToString(" ")
    val parts = dirs.toMutableList()
    if (stem.isNotEmpty() && parts.none { it.equals(stem, ignoreCase = true) }) parts += stem
    return parts.joinToString(" / ").ifEmpty { segments.last() }.take(200)
  }

  fun humanize(s: String): String =
    s.replace(Regex("[_\\-.+]+"), " ").replace(Regex("\\s+"), " ").trim()
}

/** A file selected for import, with its label and provenance (images only). */
data class PackEntry(
  val path: String,
  val kind: PackFileKind,
  val sizeBytes: Long,
  val label: String? = null,
  val labelOrigin: LabelOrigin? = null,
  val sourceUrl: String? = null,
  val creator: String? = null,
  val license: String? = null,
)

data class SkippedEntry(val path: String, val reason: String)

data class PackScanResult(
  val archiveName: String,
  val documents: List<PackEntry>,
  val images: List<PackEntry>,
  val skipped: List<SkippedEntry>,
  val warnings: List<String>,
  val manifestPaths: List<String>,
  val imagesLabelledByManifest: Int,
  val totalUncompressedBytes: Long,
  val entryCount: Int,
)

/** Counts bytes pulled from the underlying (compressed) stream. */
class CountingInputStream(input: InputStream) : FilterInputStream(input) {
  @Volatile var count: Long = 0
    private set

  override fun read(): Int {
    val b = super.read()
    if (b >= 0) count++
    return b
  }

  override fun read(b: ByteArray, off: Int, len: Int): Int {
    val n = super.read(b, off, len)
    if (n > 0) count += n
    return n
  }

  override fun skip(n: Long): Long {
    val s = super.skip(n)
    if (s > 0) count += s
    return s
  }
}

/**
 * Streams the entries of a ZIP one at a time, enforcing every limit while bytes are inflated:
 * path safety (whole archive refused on traversal), entry count, total size, per-entry size and
 * compression ratio. Nothing is buffered beyond one read chunk.
 */
class SafeZipReader(source: InputStream, private val limits: PackLimits = PackLimits()) :
  AutoCloseable {
  private val counter = CountingInputStream(source)
  private val zip = ZipInputStream(counter)
  private var entries = 0
  private var totalUncompressed = 0L
  private var current: GuardedEntryStream? = null

  val totalUncompressedBytes: Long
    get() = totalUncompressed

  val entryCount: Int
    get() = entries

  /** Calls [onEntry] for every file entry with its safe path and a guarded content stream. */
  fun forEachEntry(isCancelled: () -> Boolean = { false }, onEntry: (path: String, content: GuardedEntryStream) -> Unit) {
    while (true) {
      val (path, content) = nextFileEntry(isCancelled) ?: break
      onEntry(path, content)
    }
  }

  /**
   * Advances to the next file entry (the previous entry is drained so its bytes are still checked)
   * and returns its safe path and content stream, or null at the end of the archive. Lets callers
   * do suspending work per entry.
   */
  fun nextFileEntry(isCancelled: () -> Boolean = { false }): Pair<String, GuardedEntryStream>? {
    current?.drain()
    current = null
    while (true) {
      if (isCancelled()) throw java.util.concurrent.CancellationException("Import cancelled")
      val entry =
        try {
          zip.nextEntry ?: return null
        } catch (e: ZipException) {
          throw PackRejectedException("The archive is damaged or not a ZIP file (${e.message}).")
        } catch (e: IllegalArgumentException) {
          // Thrown for undecodable entry names.
          throw PackRejectedException("The archive has an unreadable file name (${e.message}).")
        }
      entries++
      if (entries > limits.maxEntries) {
        throw PackRejectedException("The archive has more than ${limits.maxEntries} entries.")
      }
      val safe = ZipPathSafety.normalize(entry.name, limits)
        ?: throw PackRejectedException(
          "The archive contains an unsafe path (\"${entry.name.take(80)}\"); it was refused."
        )
      if (entry.isDirectory) continue
      val guarded = GuardedEntryStream(zip, counter, limits) { produced ->
        totalUncompressed += produced
        if (totalUncompressed > limits.maxTotalUncompressedBytes) {
          throw PackRejectedException(
            "The archive expands beyond ${limits.maxTotalUncompressedBytes / (1024 * 1024)} MB."
          )
        }
      }
      current = guarded
      return safe to guarded
    }
  }

  override fun close() {
    zip.close()
  }
}

/**
 * Read-only view of one ZIP entry. Enforces a per-entry byte cap ([setLimit]) and a compression
 * ratio cap; exceeding the ratio refuses the whole archive (decompression bomb).
 */
class GuardedEntryStream internal constructor(
  private val zip: ZipInputStream,
  private val counter: CountingInputStream,
  private val limits: PackLimits,
  private val onBytes: (Int) -> Unit,
) : InputStream() {
  private val compressedAtStart = counter.count
  private var produced = 0L
  private var maxBytes = Long.MAX_VALUE

  val bytesRead: Long
    get() = produced

  fun setLimit(bytes: Long) {
    maxBytes = bytes
  }

  override fun read(): Int {
    val one = ByteArray(1)
    return if (read(one, 0, 1) <= 0) -1 else one[0].toInt() and 0xFF
  }

  override fun read(b: ByteArray, off: Int, len: Int): Int {
    val n =
      try {
        zip.read(b, off, len)
      } catch (e: ZipException) {
        throw PackRejectedException("The archive is damaged (${e.message}).")
      }
    if (n <= 0) return n
    produced += n
    onBytes(n)
    if (produced > maxBytes) {
      throw EntryTooLargeException("larger than the ${humanBytes(maxBytes)} limit")
    }
    val compressed = maxOf(1L, counter.count - compressedAtStart)
    if (produced > limits.ratioCheckThresholdBytes && produced / compressed > limits.maxCompressionRatio) {
      throw PackRejectedException(
        "An entry expands more than ${limits.maxCompressionRatio}x (possible decompression bomb); " +
          "the archive was refused."
      )
    }
    return n
  }

  /** Reads up to [max] bytes into a new array (used for sniffing and small files). */
  fun readPrefix(max: Int): ByteArray {
    val buf = ByteArray(max)
    var total = 0
    while (total < max) {
      val n = read(buf, total, max - total)
      if (n <= 0) break
      total += n
    }
    return if (total == max) buf else buf.copyOf(total)
  }

  /** Reads to the end of the entry while keeping the per-entry size limit. */
  fun consumeWithinLimit() {
    val buf = ByteArray(64 * 1024)
    while (read(buf, 0, buf.size) > 0) {}
  }

  /** Consumes the rest of the entry so the ratio/size checks also cover skipped content. */
  internal fun drain() {
    val skipBuf = ByteArray(64 * 1024)
    val previous = maxBytes
    maxBytes = Long.MAX_VALUE // Size caps only matter for content we keep.
    try {
      while (read(skipBuf, 0, skipBuf.size) > 0) {}
    } finally {
      maxBytes = previous
    }
  }

  override fun close() {
    // Never close the shared ZipInputStream here.
  }
}

/** Pass 1: validates the whole archive and builds the import plan shown to the user. */
class KnowledgePackScanner(private val limits: PackLimits = PackLimits()) {

  fun scan(
    input: InputStream,
    archiveName: String,
    isCancelled: () -> Boolean = { false },
    onProgress: (entriesSeen: Int) -> Unit = {},
  ): PackScanResult {
    val documents = mutableListOf<PackEntry>()
    val images = mutableListOf<PackEntry>()
    val skipped = mutableListOf<SkippedEntry>()
    val warnings = mutableListOf<String>()
    val manifests = mutableListOf<Pair<String, String>>() // path -> json text
    val reader = SafeZipReader(input, limits)
    reader.use {
      it.forEachEntry(isCancelled) { path, content ->
        onProgress(it.entryCount)
        when {
          ZipPathSafety.isJunk(path) -> Unit
          PackFileTypes.isManifest(path) -> {
            content.setLimit(limits.maxManifestBytes)
            try {
              manifests += path to String(content.readPrefix(limits.maxManifestBytes.toInt() + 1), Charsets.UTF_8)
            } catch (e: EntryTooLargeException) {
              skipped += SkippedEntry(path, "Manifest ${e.message}")
            }
          }
          PackFileTypes.isNestedArchive(path) ->
            skipped += SkippedEntry(path, "Nested archives are not extracted")
          else -> {
            val kind = PackFileTypes.kindForExtension(path)
            if (kind == null) {
              skipped += SkippedEntry(path, "Unsupported file type (.${PackFileTypes.extension(path)})")
            } else {
              content.setLimit(limits.maxBytesFor(kind))
              try {
                val prefix = content.readPrefix(PackFileTypes.SNIFF_BYTES)
                if (!PackFileTypes.contentMatches(kind, prefix, prefix.size)) {
                  skipped += SkippedEntry(path, "Content does not match the .${PackFileTypes.extension(path)} extension")
                } else {
                  content.consumeWithinLimit() // Enforces the per-file cap on the real size.
                  val size = content.bytesRead
                  if (size == 0L) {
                    skipped += SkippedEntry(path, "Empty file")
                  } else if (kind == PackFileKind.IMAGE) {
                    images += PackEntry(path, kind, size)
                  } else {
                    documents += PackEntry(path, kind, size)
                  }
                }
              } catch (e: EntryTooLargeException) {
                skipped += SkippedEntry(path, "File ${e.message}")
              }
            }
          }
        }
      }
    }
    if (reader.entryCount == 0) {
      throw PackRejectedException("The file is empty or is not a ZIP archive.")
    }
    val labelled = applyManifests(images, manifests, warnings)
    if (manifests.isEmpty() && images.isNotEmpty()) {
      warnings += "No image_manifest.json or manifest.json found: image labels were derived from " +
        "folder and file names and are unverified until you review them."
    }
    return PackScanResult(
      archiveName = archiveName,
      documents = documents,
      images = labelled,
      skipped = skipped,
      warnings = warnings,
      manifestPaths = manifests.map { it.first },
      imagesLabelledByManifest = labelled.count { it.labelOrigin == LabelOrigin.MANIFEST },
      totalUncompressedBytes = reader.totalUncompressedBytes,
      entryCount = reader.entryCount,
    )
  }

  companion object {
    /**
     * Associates manifest records with images by relative path (relative to the manifest's folder,
     * then to the archive root), falling back to a unique file-name match. Deeper manifests win.
     * Images without a manifest label get a [LabelOrigin.DERIVED] label.
     */
    fun applyManifests(
      images: List<PackEntry>,
      manifests: List<Pair<String, String>>,
      warnings: MutableList<String>,
    ): List<PackEntry> {
      val byPath = images.associateBy { it.path.lowercase(Locale.ROOT) }
      val byName = images.groupBy { it.path.substringAfterLast('/').lowercase(Locale.ROOT) }
      val assigned = mutableMapOf<String, ManifestRecord>()
      for ((manifestPath, json) in manifests.sortedBy { it.first.count { c -> c == '/' } }) {
        val records =
          try {
            ManifestParser.parse(json)
          } catch (e: ManifestParseException) {
            warnings += "$manifestPath: ${e.message} Labels were derived from file names instead."
            continue
          }
        val dir = manifestPath.substringBeforeLast('/', "")
        var unmatched = 0
        for (record in records) {
          val rel = ZipPathSafety.normalize(record.file)
          if (rel == null) {
            unmatched++
            continue
          }
          val candidates = listOfNotNull(if (dir.isEmpty()) null else "$dir/$rel", rel)
          val target =
            candidates.firstNotNullOfOrNull { byPath[it.lowercase(Locale.ROOT)] }
              ?: byName[rel.substringAfterLast('/').lowercase(Locale.ROOT)]?.singleOrNull()
          if (target == null) unmatched++ else assigned[target.path] = record
        }
        if (unmatched > 0) {
          warnings += "$manifestPath: $unmatched record(s) did not match any image in the archive."
        }
      }
      return images.map { img ->
        val rec = assigned[img.path]
        val manifestLabel = rec?.label
        img.copy(
          label = manifestLabel ?: LabelDeriver.derive(img.path),
          labelOrigin = if (manifestLabel != null) LabelOrigin.MANIFEST else LabelOrigin.DERIVED,
          sourceUrl = rec?.sourceUrl,
          creator = rec?.creator,
          license = rec?.license,
        )
      }
    }
  }
}

/** "8 MB", "512 KB", "900 B" for user-facing limits. */
fun humanBytes(bytes: Long): String =
  when {
    bytes >= 1024L * 1024 -> "${bytes / (1024 * 1024)} MB"
    bytes >= 1024 -> "${bytes / 1024} KB"
    else -> "$bytes B"
  }

object Sha256 {
  /** Copies [input] to [output] while hashing; returns the lowercase hex digest. */
  fun copyAndHash(input: InputStream, output: OutputStream): String {
    val md = MessageDigest.getInstance("SHA-256")
    val buf = ByteArray(64 * 1024)
    while (true) {
      val n = input.read(buf)
      if (n < 0) break
      md.update(buf, 0, n)
      output.write(buf, 0, n)
    }
    return hex(md.digest())
  }

  fun of(input: InputStream): String {
    val md = MessageDigest.getInstance("SHA-256")
    val buf = ByteArray(64 * 1024)
    while (true) {
      val n = input.read(buf)
      if (n < 0) break
      md.update(buf, 0, n)
    }
    return hex(md.digest())
  }

  fun hex(bytes: ByteArray): String = bytes.joinToString("") { "%02x".format(it) }
}
