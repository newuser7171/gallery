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

/** Errors surfaced by the Medical AI task. Each carries a user-facing title and explanation. */
sealed class MedicalAiException(val title: String, message: String, cause: Throwable? = null) :
  Exception(message, cause)

/** No usable model file was selected or the file is missing on disk. */
class MissingModelException(message: String) : MedicalAiException("Model not available", message)

/** The selected file is not the kind of LiteRT-LM model the operation needs. */
class IncompatibleModelException(message: String, cause: Throwable? = null) :
  MedicalAiException("Incompatible model", message, cause)

/**
 * The RAM pre-flight check estimated that loading would likely fail or get the app killed. The user
 * may override it, so the estimate is kept for display.
 */
class InsufficientMemoryException(val estimate: MemoryEstimate) :
  MedicalAiException("Not enough free RAM", estimate.describe())

/** The engine failed to initialise on every backend that was tried. */
class EngineInitException(message: String, cause: Throwable? = null) :
  MedicalAiException("Engine failed to start", message, cause)

/** Inference started but the runtime reported an error. */
class InferenceException(message: String, cause: Throwable? = null) :
  MedicalAiException("Inference failed", message, cause)

/** Stored vectors were produced by a different embedding model or settings and must be rebuilt. */
class IndexMismatchException(message: String) : MedicalAiException("Re-index required", message)

/** A document or image could not be read. */
class UnsupportedInputException(message: String, cause: Throwable? = null) :
  MedicalAiException("Unsupported input", message, cause)

/** Not enough free storage to import (checked before any file is written). */
class InsufficientStorageException(message: String) : MedicalAiException("Not enough storage", message)
