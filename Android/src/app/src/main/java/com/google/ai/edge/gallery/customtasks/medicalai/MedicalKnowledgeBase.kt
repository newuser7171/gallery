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

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Kind of an indexed item. */
enum class ItemKind(val dbValue: String) {
  TEXT("text"),
  IMAGE("image");

  companion object {
    fun from(value: String): ItemKind = entries.first { it.dbValue == value }
  }
}

/** A document or a reference-image collection entry the user added. */
data class KbSource(
  val id: Long,
  val kind: ItemKind,
  val title: String,
  val itemCount: Int,
  val addedAt: Long,
  val staleCount: Int,
)

/** One indexed item that a search can return. */
data class KbHit(
  val itemId: Long,
  val sourceId: Long,
  val sourceTitle: String,
  val kind: ItemKind,
  val text: String?,
  val page: Int?,
  val imagePath: String?,
  /** Cosine similarity between L2-normalised embeddings, in [-1, 1]. Not a probability. */
  val cosineSimilarity: Float,
)

/** An item whose vector must be (re)computed. */
data class KbItemForEmbedding(
  val itemId: Long,
  val kind: ItemKind,
  val text: String?,
  val sourceTitle: String,
  val imagePath: String?,
)

/**
 * Local, offline vector store for the Medical AI task (SQLite, exact cosine search).
 *
 * Every vector is tagged with the embedding "key" (model file + settings) that produced it, so
 * vectors from different models are never compared with each other.
 */
class MedicalKnowledgeBase(context: Context) :
  SQLiteOpenHelper(context.applicationContext, DB_NAME, null, DB_VERSION) {

  val rootDir: File = File(context.filesDir, "medical_ai").apply { mkdirs() }
  val imageDir: File = File(rootDir, "reference_images").apply { mkdirs() }

  private val cacheLock = Any()
  private var cache: MutableMap<String, VectorMatrix> = mutableMapOf()

  private class VectorMatrix(val ids: LongArray, val dim: Int, val data: FloatArray)

  override fun onConfigure(db: SQLiteDatabase) {
    db.setForeignKeyConstraintsEnabled(true)
  }

  override fun onCreate(db: SQLiteDatabase) {
    db.execSQL(
      """CREATE TABLE sources(
           id INTEGER PRIMARY KEY AUTOINCREMENT,
           kind TEXT NOT NULL,
           title TEXT NOT NULL,
           origin TEXT,
           added_at INTEGER NOT NULL)"""
    )
    db.execSQL(
      """CREATE TABLE items(
           id INTEGER PRIMARY KEY AUTOINCREMENT,
           source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
           kind TEXT NOT NULL,
           ordinal INTEGER NOT NULL,
           page INTEGER,
           text TEXT,
           image_path TEXT,
           embed_key TEXT NOT NULL,
           dim INTEGER NOT NULL,
           vector BLOB NOT NULL)"""
    )
    db.execSQL("CREATE INDEX items_kind_key ON items(kind, embed_key)")
    db.execSQL("CREATE INDEX items_source ON items(source_id)")
  }

  override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
    // Version 1 is the first schema; nothing to migrate yet.
  }

  fun addSource(kind: ItemKind, title: String, origin: String?): Long {
    val values =
      ContentValues().apply {
        put("kind", kind.dbValue)
        put("title", title)
        put("origin", origin)
        put("added_at", System.currentTimeMillis())
      }
    return writableDatabase.insertOrThrow("sources", null, values)
  }

  fun addItem(
    sourceId: Long,
    kind: ItemKind,
    ordinal: Int,
    page: Int?,
    text: String?,
    imagePath: String?,
    embedKey: String,
    vector: FloatArray,
  ): Long {
    val values =
      ContentValues().apply {
        put("source_id", sourceId)
        put("kind", kind.dbValue)
        put("ordinal", ordinal)
        if (page != null) put("page", page) else putNull("page")
        put("text", text)
        put("image_path", imagePath)
        put("embed_key", embedKey)
        put("dim", vector.size)
        put("vector", toBlob(vector))
      }
    val id = writableDatabase.insertOrThrow("items", null, values)
    invalidate()
    return id
  }

  fun updateVector(itemId: Long, embedKey: String, vector: FloatArray) {
    val values =
      ContentValues().apply {
        put("embed_key", embedKey)
        put("dim", vector.size)
        put("vector", toBlob(vector))
      }
    writableDatabase.update("items", values, "id = ?", arrayOf(itemId.toString()))
    invalidate()
  }

  fun deleteSource(sourceId: Long) {
    // Remove copied reference images first.
    readableDatabase
      .rawQuery(
        "SELECT image_path FROM items WHERE source_id = ? AND image_path IS NOT NULL",
        arrayOf(sourceId.toString()),
      )
      .use { c ->
        while (c.moveToNext()) {
          val path = c.getString(0)
          val file = File(path)
          // Only delete files this task created inside its own directory.
          if (file.canonicalPath.startsWith(imageDir.canonicalPath)) file.delete()
        }
      }
    writableDatabase.delete("sources", "id = ?", arrayOf(sourceId.toString()))
    invalidate()
  }

  fun deleteSourceIfEmpty(sourceId: Long) {
    val count =
      readableDatabase
        .rawQuery("SELECT COUNT(*) FROM items WHERE source_id = ?", arrayOf(sourceId.toString()))
        .use { c -> if (c.moveToFirst()) c.getInt(0) else 0 }
    if (count == 0) deleteSource(sourceId)
  }

  /** Sources with the number of items whose vectors don't match the current keys. */
  fun listSources(textKey: String?, imageKey: String?): List<KbSource> {
    val out = mutableListOf<KbSource>()
    readableDatabase
      .rawQuery(
        """SELECT s.id, s.kind, s.title, s.added_at, COUNT(i.id),
                  SUM(CASE WHEN i.kind = 'text' AND i.embed_key != ? THEN 1
                           WHEN i.kind = 'image' AND ? != '' AND i.embed_key != ? THEN 1
                           ELSE 0 END)
           FROM sources s LEFT JOIN items i ON i.source_id = s.id
           GROUP BY s.id ORDER BY s.added_at DESC""",
        arrayOf(textKey ?: "", imageKey ?: "", imageKey ?: ""),
      )
      .use { c ->
        while (c.moveToNext()) {
          out +=
            KbSource(
              id = c.getLong(0),
              kind = ItemKind.from(c.getString(1)),
              title = c.getString(2),
              addedAt = c.getLong(3),
              itemCount = c.getInt(4),
              staleCount = if (c.isNull(5)) 0 else c.getInt(5),
            )
        }
      }
    return out
  }

  fun itemsNeedingEmbedding(textKey: String, imageKey: String?): List<KbItemForEmbedding> {
    val out = mutableListOf<KbItemForEmbedding>()
    readableDatabase
      .rawQuery(
        """SELECT i.id, i.kind, i.text, s.title, i.image_path FROM items i
           JOIN sources s ON s.id = i.source_id
           WHERE (i.kind = 'text' AND i.embed_key != ?) OR (i.kind = 'image' AND i.embed_key != ?)
           ORDER BY i.id""",
        arrayOf(textKey, imageKey ?: ""),
      )
      .use { c ->
        while (c.moveToNext()) {
          out +=
            KbItemForEmbedding(
              itemId = c.getLong(0),
              kind = ItemKind.from(c.getString(1)),
              text = c.getString(2),
              sourceTitle = c.getString(3),
              imagePath = c.getString(4),
            )
        }
      }
    return out
  }

  fun countItems(kind: ItemKind): Int =
    readableDatabase
      .rawQuery("SELECT COUNT(*) FROM items WHERE kind = ?", arrayOf(kind.dbValue))
      .use { c -> if (c.moveToFirst()) c.getInt(0) else 0 }

  fun countItems(kind: ItemKind, embedKey: String): Int =
    readableDatabase
      .rawQuery(
        "SELECT COUNT(*) FROM items WHERE kind = ? AND embed_key = ?",
        arrayOf(kind.dbValue, embedKey),
      )
      .use { c -> if (c.moveToFirst()) c.getInt(0) else 0 }

  /**
   * Exact top-k cosine search over items of [kind] embedded with [embedKey]. Vectors are stored
   * L2-normalised, so cosine similarity is the dot product.
   */
  fun search(query: FloatArray, kind: ItemKind, embedKey: String, topK: Int): List<KbHit> {
    val matrix = loadMatrix(kind, embedKey) ?: return emptyList()
    if (matrix.dim != query.size) {
      throw IndexMismatchException(
        "Stored vectors have ${matrix.dim} dimensions but the current embedding model produces " +
          "${query.size}. Re-index the knowledge base."
      )
    }
    val n = matrix.ids.size
    val scores = FloatArray(n)
    for (row in 0 until n) {
      var dot = 0f
      val base = row * matrix.dim
      for (j in 0 until matrix.dim) dot += matrix.data[base + j] * query[j]
      scores[row] = dot
    }
    val order = (0 until n).sortedByDescending { scores[it] }.take(topK)
    if (order.isEmpty()) return emptyList()
    val byId = loadItemDetails(order.map { matrix.ids[it] })
    return order.mapNotNull { row ->
      byId[matrix.ids[row]]?.copy(cosineSimilarity = scores[row])
    }
  }

  private fun loadMatrix(kind: ItemKind, embedKey: String): VectorMatrix? {
    val cacheKey = "${kind.dbValue}|$embedKey"
    synchronized(cacheLock) { cache[cacheKey]?.let { return it } }
    val ids = ArrayList<Long>()
    var dim = -1
    var data = FloatArray(0)
    var count = 0
    readableDatabase
      .rawQuery(
        "SELECT id, dim, vector FROM items WHERE kind = ? AND embed_key = ? ORDER BY id",
        arrayOf(kind.dbValue, embedKey),
      )
      .use { c ->
        while (c.moveToNext()) {
          val d = c.getInt(1)
          if (dim == -1) {
            dim = d
            data = FloatArray(maxOf(1, c.count) * d)
          }
          if (d != dim) continue
          val vec = fromBlob(c.getBlob(2))
          System.arraycopy(vec, 0, data, count * dim, dim)
          ids += c.getLong(0)
          count++
        }
      }
    if (count == 0) return null
    val matrix = VectorMatrix(ids.toLongArray(), dim, data)
    synchronized(cacheLock) { cache[cacheKey] = matrix }
    return matrix
  }

  private fun loadItemDetails(ids: List<Long>): Map<Long, KbHit> {
    if (ids.isEmpty()) return emptyMap()
    val placeholders = ids.joinToString(",") { "?" }
    val out = mutableMapOf<Long, KbHit>()
    readableDatabase
      .rawQuery(
        """SELECT i.id, i.source_id, s.title, i.kind, i.text, i.page, i.image_path
           FROM items i JOIN sources s ON s.id = i.source_id WHERE i.id IN ($placeholders)""",
        ids.map { it.toString() }.toTypedArray(),
      )
      .use { c ->
        while (c.moveToNext()) {
          val id = c.getLong(0)
          out[id] =
            KbHit(
              itemId = id,
              sourceId = c.getLong(1),
              sourceTitle = c.getString(2),
              kind = ItemKind.from(c.getString(3)),
              text = c.getString(4),
              page = if (c.isNull(5)) null else c.getInt(5),
              imagePath = c.getString(6),
              cosineSimilarity = 0f,
            )
        }
      }
    return out
  }

  private fun invalidate() {
    synchronized(cacheLock) { cache = mutableMapOf() }
  }

  private fun toBlob(vector: FloatArray): ByteArray {
    val buf = ByteBuffer.allocate(vector.size * 4).order(ByteOrder.LITTLE_ENDIAN)
    buf.asFloatBuffer().put(vector)
    return buf.array()
  }

  private fun fromBlob(blob: ByteArray): FloatArray {
    val fb = ByteBuffer.wrap(blob).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
    return FloatArray(fb.remaining()).also { fb.get(it) }
  }

  companion object {
    const val DB_NAME = "medical_ai_kb.db"
    const val DB_VERSION = 1
  }
}
