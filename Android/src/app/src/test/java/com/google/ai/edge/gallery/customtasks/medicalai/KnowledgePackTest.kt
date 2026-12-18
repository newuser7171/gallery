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

import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.util.Random
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class KnowledgePackTest {

  // ---------------------------------------------------------------------------------------------
  // Helpers

  private val png = byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A) + ByteArray(64) { 1 }
  private val jpeg = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xE0.toByte()) + ByteArray(64) { 2 }
  private val webp = "RIFF".toByteArray() + byteArrayOf(10, 0, 0, 0) + "WEBPVP8 ".toByteArray() + ByteArray(32)
  private val pdf = "%PDF-1.7\n1 0 obj\n<<>>\nendobj\n%%EOF\n".toByteArray()

  private fun zip(vararg entries: Pair<String, ByteArray>): ByteArray {
    val out = ByteArrayOutputStream()
    ZipOutputStream(out).use { z ->
      for ((name, data) in entries) {
        z.putNextEntry(ZipEntry(name))
        z.write(data)
        z.closeEntry()
      }
    }
    return out.toByteArray()
  }

  private fun scan(bytes: ByteArray, limits: PackLimits = PackLimits()): PackScanResult =
    KnowledgePackScanner(limits).scan(ByteArrayInputStream(bytes), "test.zip")

  private fun randomBytes(n: Int, seed: Long = 7): ByteArray = ByteArray(n).also { Random(seed).nextBytes(it) }

  // ---------------------------------------------------------------------------------------------
  // Path safety

  @Test
  fun normalize_keepsSafeRelativePaths() {
    assertEquals("a/b/c.txt", ZipPathSafety.normalize("a/b/c.txt"))
    assertEquals("a/b.txt", ZipPathSafety.normalize("a/./b.txt"))
    assertEquals("a/b.txt", ZipPathSafety.normalize("a//b.txt"))
    assertEquals("dir/file.png", ZipPathSafety.normalize("dir\\file.png"))
  }

  @Test
  fun normalize_rejectsTraversalAndAbsolutePaths() {
    assertNull(ZipPathSafety.normalize("../evil.txt"))
    assertNull(ZipPathSafety.normalize("a/../../evil.txt"))
    assertNull(ZipPathSafety.normalize("a\\..\\..\\evil.txt"))
    assertNull(ZipPathSafety.normalize("/etc/passwd"))
    assertNull(ZipPathSafety.normalize("\\windows\\system32"))
    assertNull(ZipPathSafety.normalize("C:\\evil.txt"))
    assertNull(ZipPathSafety.normalize("c:evil.txt"))
    assertNull(ZipPathSafety.normalize("bad\u0000name.txt"))
    assertNull(ZipPathSafety.normalize(""))
    assertNull(ZipPathSafety.normalize("./"))
  }

  @Test
  fun normalize_enforcesLengthAndDepth() {
    val limits = PackLimits(maxPathLength = 20, maxPathDepth = 3)
    assertNull(ZipPathSafety.normalize("a".repeat(21), limits))
    assertNull(ZipPathSafety.normalize("a/b/c/d.txt", limits))
    assertEquals("a/b/c.txt", ZipPathSafety.normalize("a/b/c.txt", limits))
  }

  @Test
  fun isJunk_detectsArchiverDebris() {
    assertTrue(ZipPathSafety.isJunk("__MACOSX/images/._a.png"))
    assertTrue(ZipPathSafety.isJunk("images/.DS_Store"))
    assertTrue(ZipPathSafety.isJunk("images/Thumbs.db"))
    assertFalse(ZipPathSafety.isJunk("images/a.png"))
  }

  // ---------------------------------------------------------------------------------------------
  // File types

  @Test
  fun fileTypes_classifyByExtension() {
    assertEquals(PackFileKind.TEXT_DOCUMENT, PackFileTypes.kindForExtension("x/notes.MD"))
    assertEquals(PackFileKind.TEXT_DOCUMENT, PackFileTypes.kindForExtension("table.csv"))
    assertEquals(PackFileKind.TEXT_DOCUMENT, PackFileTypes.kindForExtension("data.json"))
    assertEquals(PackFileKind.PDF_DOCUMENT, PackFileTypes.kindForExtension("paper.PDF"))
    assertEquals(PackFileKind.IMAGE, PackFileTypes.kindForExtension("a.JPEG"))
    assertEquals(PackFileKind.IMAGE, PackFileTypes.kindForExtension("a.webp"))
    assertNull(PackFileTypes.kindForExtension("run.sh"))
    assertNull(PackFileTypes.kindForExtension("app.apk"))
    assertNull(PackFileTypes.kindForExtension("noextension"))
    assertTrue(PackFileTypes.isManifest("deep/folder/IMAGE_MANIFEST.json"))
    assertTrue(PackFileTypes.isManifest("manifest.json"))
    assertFalse(PackFileTypes.isManifest("other.json"))
    assertTrue(PackFileTypes.isNestedArchive("inner.zip"))
  }

  @Test
  fun fileTypes_sniffMagicBytes() {
    assertTrue(PackFileTypes.contentMatches(PackFileKind.IMAGE, png, png.size))
    assertTrue(PackFileTypes.contentMatches(PackFileKind.IMAGE, jpeg, jpeg.size))
    assertTrue(PackFileTypes.contentMatches(PackFileKind.IMAGE, webp, webp.size))
    assertFalse(PackFileTypes.contentMatches(PackFileKind.IMAGE, "hello".toByteArray(), 5))
    assertTrue(PackFileTypes.contentMatches(PackFileKind.PDF_DOCUMENT, pdf, pdf.size))
    assertFalse(PackFileTypes.contentMatches(PackFileKind.PDF_DOCUMENT, png, png.size))
    val text = "Pneumothorax — ein Luftansammlung, 気胸".toByteArray()
    assertTrue(PackFileTypes.contentMatches(PackFileKind.TEXT_DOCUMENT, text, text.size))
    assertFalse(PackFileTypes.contentMatches(PackFileKind.TEXT_DOCUMENT, png, png.size))
    // A multi-byte character cut by the sniff window is still text.
    val cut = "abc気".toByteArray().let { it.copyOf(it.size - 1) }
    assertTrue(PackFileTypes.contentMatches(PackFileKind.TEXT_DOCUMENT, cut, cut.size))
  }

  // ---------------------------------------------------------------------------------------------
  // Manifests and labels

  @Test
  fun manifestParser_acceptsCommonShapes() {
    val array =
      ManifestParser.parse(
        """[{"filename":"a.png","suggested_label":"Normal chest X-ray","source_url":"https://x/a",
             "creator":"Dr A","license":"CC BY 4.0"}]"""
      )
    assertEquals(ManifestRecord("a.png", "Normal chest X-ray", "https://x/a", "Dr A", "CC BY 4.0"), array.single())

    val wrapped = ManifestParser.parse("""{"images":[{"path":"b.jpg","label":"Effusion"}]}""")
    assertEquals("b.jpg", wrapped.single().file)
    assertEquals("Effusion", wrapped.single().label)

    val map = ManifestParser.parse("""{"c.png":"Fracture","d.png":{"caption":"Normal","author":"Z"}}""")
    assertEquals(2, map.size)
    assertEquals("Fracture", map.first { it.file == "c.png" }.label)
    assertEquals("Z", map.first { it.file == "d.png" }.creator)
  }

  @Test(expected = ManifestParseException::class)
  fun manifestParser_rejectsInvalidJson() {
    ManifestParser.parse("{not json")
  }

  @Test
  fun labelDeriver_buildsReadableProvisionalLabels() {
    assertEquals("chest xray / pneumothorax", LabelDeriver.derive("chest_xray/pneumothorax/case-012.png"))
    assertEquals("dermoscopy / melanoma", LabelDeriver.derive("images/dermoscopy/melanoma_0001.jpg"))
    assertEquals("normal knee", LabelDeriver.derive("normal-knee.png"))
    assertEquals("brain mri / T1 axial", LabelDeriver.derive("brain_mri/T1_axial_003.png"))
    assertEquals("fractures / wrist", LabelDeriver.derive("fractures/wrist/img1.png"))
    // Nothing meaningful left: fall back to the file name.
    assertEquals("IMG_0001.jpg", LabelDeriver.derive("IMG_0001.jpg"))
  }

  @Test
  fun applyManifests_matchesByRelativePathThenUniqueName() {
    val images =
      listOf(
        PackEntry("pack/xray/a.png", PackFileKind.IMAGE, 10),
        PackEntry("pack/xray/sub/b.png", PackFileKind.IMAGE, 10),
        PackEntry("pack/other/c.png", PackFileKind.IMAGE, 10),
        PackEntry("pack/derm/unlisted.png", PackFileKind.IMAGE, 10),
      )
    val manifest =
      """[{"file":"a.png","label":"Label A","license":"CC0"},
          {"file":"sub/b.png","label":"Label B"},
          {"file":"c.png","label":"Label C"},
          {"file":"missing.png","label":"Nope"}]"""
    val warnings = mutableListOf<String>()
    val out = KnowledgePackScanner.applyManifests(images, listOf("pack/xray/image_manifest.json" to manifest), warnings)
    val byPath = out.associateBy { it.path }
    assertEquals("Label A", byPath["pack/xray/a.png"]!!.label)
    assertEquals(LabelOrigin.MANIFEST, byPath["pack/xray/a.png"]!!.labelOrigin)
    assertEquals("CC0", byPath["pack/xray/a.png"]!!.license)
    assertEquals("Label B", byPath["pack/xray/sub/b.png"]!!.label)
    // Not under the manifest folder, but the file name is unique in the archive.
    assertEquals("Label C", byPath["pack/other/c.png"]!!.label)
    val unlisted = byPath["pack/derm/unlisted.png"]!!
    assertEquals(LabelOrigin.DERIVED, unlisted.labelOrigin)
    assertEquals("pack / derm / unlisted", unlisted.label)
    assertTrue(warnings.any { it.contains("1 record(s) did not match") })
  }

  @Test
  fun applyManifests_deeperManifestWins() {
    val images = listOf(PackEntry("x/y/a.png", PackFileKind.IMAGE, 1))
    val root = "manifest.json" to """[{"file":"x/y/a.png","label":"Root label"}]"""
    val deep = "x/y/manifest.json" to """[{"file":"a.png","label":"Deep label"}]"""
    val out = KnowledgePackScanner.applyManifests(images, listOf(deep, root), mutableListOf())
    assertEquals("Deep label", out.single().label)
  }

  // ---------------------------------------------------------------------------------------------
  // Scanner on real ZIP streams

  @Test
  fun scan_findsSupportedFilesInNestedFoldersAndAppliesManifest() {
    val bytes =
      zip(
        "pack/README.md" to "# Notes\n\nPneumothorax is air in the pleural space.".toByteArray(),
        "pack/docs/guide.pdf" to pdf,
        "pack/docs/table.csv" to "a,b\n1,2\n".toByteArray(),
        "pack/images/image_manifest.json" to
          """[{"filename":"xray/normal.png","suggested_label":"Normal PA chest","creator":"Open-i"}]""".toByteArray(),
        "pack/images/xray/normal.png" to png,
        "pack/images/derm/naevus_01.jpg" to jpeg,
        "pack/images/derm/lesion.webp" to webp,
        "pack/run.sh" to "rm -rf /".toByteArray(),
        "pack/inner.zip" to zip("x.txt" to "x".toByteArray()),
        "pack/fake.png" to "not an image".toByteArray(),
        "__MACOSX/pack/._README.md" to ByteArray(10),
        "pack/empty.txt" to ByteArray(0),
      )
    val result = scan(bytes)
    assertEquals(setOf("pack/README.md", "pack/docs/guide.pdf", "pack/docs/table.csv"), result.documents.map { it.path }.toSet())
    assertEquals(3, result.images.size)
    val normal = result.images.first { it.path == "pack/images/xray/normal.png" }
    assertEquals("Normal PA chest", normal.label)
    assertEquals(LabelOrigin.MANIFEST, normal.labelOrigin)
    assertEquals("Open-i", normal.creator)
    val naevus = result.images.first { it.path.endsWith("naevus_01.jpg") }
    assertEquals(LabelOrigin.DERIVED, naevus.labelOrigin)
    // Folder names are kept (they often carry modality); generic ones like "images" are dropped.
    assertEquals("pack / derm / naevus", naevus.label)
    assertEquals(1, result.imagesLabelledByManifest)
    assertEquals(listOf("pack/images/image_manifest.json"), result.manifestPaths)
    val skipped = result.skipped.associate { it.path to it.reason }
    assertTrue(skipped["pack/run.sh"]!!.startsWith("Unsupported"))
    assertTrue(skipped["pack/inner.zip"]!!.contains("Nested"))
    assertTrue(skipped["pack/fake.png"]!!.contains("does not match"))
    assertTrue(skipped["pack/empty.txt"]!!.contains("Empty"))
    assertFalse(skipped.keys.any { it.startsWith("__MACOSX") })
    assertEquals(normal.sizeBytes, png.size.toLong())
  }

  @Test
  fun scan_withoutManifestWarnsThatLabelsAreUnverified() {
    val result = scan(zip("fractures/wrist/img1.png" to png))
    assertEquals(LabelOrigin.DERIVED, result.images.single().labelOrigin)
    assertEquals("fractures / wrist", result.images.single().label)
    assertTrue(result.warnings.any { it.contains("unverified") })
  }

  @Test
  fun scan_rejectsPathTraversal() {
    try {
      scan(zip("ok.txt" to "fine".toByteArray(), "../../evil.txt" to "x".toByteArray()))
      fail("Traversal entry should refuse the archive")
    } catch (e: PackRejectedException) {
      assertTrue(e.message!!.contains("unsafe path"))
    }
    try {
      scan(zip("/abs/evil.png" to png))
      fail("Absolute entry should refuse the archive")
    } catch (e: PackRejectedException) {}
  }

  @Test
  fun scan_rejectsDecompressionBomb() {
    // 40 MB of zeros deflates to ~40 KB: far above the 100x ratio limit.
    val out = ByteArrayOutputStream()
    ZipOutputStream(out).use { z ->
      z.putNextEntry(ZipEntry("bomb.bin"))
      val chunk = ByteArray(1024 * 1024)
      repeat(40) { z.write(chunk) }
      z.closeEntry()
    }
    try {
      scan(out.toByteArray())
      fail("Bomb should refuse the archive")
    } catch (e: PackRejectedException) {
      assertTrue(e.message!!.contains("decompression bomb"))
    }
  }

  @Test
  fun scan_rejectsArchivesThatExpandBeyondTotalLimit() {
    val limits = PackLimits(maxTotalUncompressedBytes = 50_000)
    try {
      scan(zip("a.png" to png + randomBytes(30_000, 1), "b.png" to png + randomBytes(30_000, 2)), limits)
      fail("Total size limit should refuse the archive")
    } catch (e: PackRejectedException) {}
  }

  @Test
  fun scan_skipsOversizedEntriesButKeepsOthers() {
    val limits = PackLimits(maxImageBytes = 4_000)
    val result = scan(zip("big.png" to png + randomBytes(10_000), "small.png" to png), limits)
    assertEquals(listOf("small.png"), result.images.map { it.path })
    assertTrue(result.skipped.single { it.path == "big.png" }.reason.contains("limit"))
  }

  @Test
  fun scan_enforcesEntryCount() {
    val entries = (1..6).map { "f$it.txt" to "t".toByteArray() }.toTypedArray()
    try {
      scan(zip(*entries), PackLimits(maxEntries = 5))
      fail("Entry limit should refuse the archive")
    } catch (e: PackRejectedException) {}
  }

  @Test(expected = PackRejectedException::class)
  fun scan_rejectsNonZipInput() {
    scan("this is not a zip archive".toByteArray())
  }

  @Test
  fun scan_honoursCancellation() {
    var calls = 0
    try {
      KnowledgePackScanner().scan(
        ByteArrayInputStream(zip("a.txt" to "a".toByteArray(), "b.txt" to "b".toByteArray())),
        "x.zip",
        isCancelled = { ++calls > 1 },
      )
      fail("Expected cancellation")
    } catch (e: java.util.concurrent.CancellationException) {}
  }

  @Test
  fun safeZipReader_streamsEntriesOneAtATime() {
    val reader = SafeZipReader(ByteArrayInputStream(zip("d/a.txt" to "hello".toByteArray(), "b.png" to png)))
    reader.use {
      val (p1, c1) = it.nextFileEntry()!!
      assertEquals("d/a.txt", p1)
      assertEquals("hello", String(c1.readPrefix(100)))
      val (p2, _) = it.nextFileEntry()!! // b.png is not read by the caller: it is drained.
      assertEquals("b.png", p2)
      assertNull(it.nextFileEntry())
      assertEquals(2, it.entryCount)
    }
  }

  // ---------------------------------------------------------------------------------------------
  // Hashing and chunking

  @Test
  fun sha256_matchesKnownVectorAndCopies() {
    val expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assertEquals(expected, Sha256.of(ByteArrayInputStream("abc".toByteArray())))
    val out = ByteArrayOutputStream()
    assertEquals(expected, Sha256.copyAndHash(ByteArrayInputStream("abc".toByteArray()), out))
    assertEquals("abc", out.toString(Charsets.UTF_8.name()))
  }

  @Test
  fun labelOrigin_roundTripsThroughDbValue() {
    for (o in LabelOrigin.entries) assertEquals(o, LabelOrigin.fromDb(o.dbValue))
    assertNull(LabelOrigin.fromDb(null))
    assertNull(LabelOrigin.fromDb("bogus"))
  }

  @Test
  fun chunkText_respectsMaxLengthAndKeepsAllText() {
    val text = (1..60).joinToString(" ") { "Sentence number $it describes a finding." }
    val chunks = MedicalInputs.chunkText(text, 300)
    assertTrue(chunks.size > 1)
    assertTrue(chunks.all { it.length <= 300 })
    assertTrue(chunks.last().contains("Sentence number 60"))
    assertTrue(MedicalInputs.chunkText("   ", 300).isEmpty())
  }
}
