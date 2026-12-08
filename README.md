# TinyASR Persian Audio Transcriber (GUI)

A lightweight, offline Windows desktop GUI application built with Rust (`eframe`/`egui`) and [`tinyasr`](https://github.com/dkaraush/tinyasr) for transcribing Persian speech to text.

## Features

* **Offline Persian Speech-to-Text:** Powered by `tinyasr` with a Zipformer model (`fa.tzf`) and Silero VAD (`silero_vad.onnx`).
* **Automatic Format Conversion:** Converts common audio formats (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`, `.opus`, `.aac`, `.wma`) to 16 kHz mono WAV automatically using `ffmpeg.exe`.
* **Live Preview & Early Stop (`Stop & Save`):** Displays transcribed segments as they finish and allows stopping mid-transcription while saving all partial results to a `.txt` file.
* **Adjustable CPU Threads:** Configure thread count (`1–16`) directly from the UI.
* **Portable Build:** Statically linked CRT (`+crt-static`) with relative path resolution so no Rust toolchain or Visual Studio Redistributable is required on target Windows machines.

---

## Quick Start (Portable Release)

1. Download **`TinyASR_Portable.zip`** from the [Releases](../../releases) page.
2. Extract the entire archive into a folder.
3. Verify that all four required files are in the same directory:
   * `TinyASR.exe`
   * `fa.tzf`
   * `silero_vad.onnx`
   * `ffmpeg.exe`
4. Double-click **`TinyASR.exe`** to launch the application.

### How to Use

1. Click **Browse...** to select an audio file.
2. Adjust the **Output TXT** path using **Save As...** if needed (defaults to `output/<audio_name>.txt` inside the app folder).
3. Set the desired number of **Threads** (default: `4`).
4. Click **Convert to WAV & Transcribe**.
5. To stop early and keep the text transcribed so far, click **Stop & Save**.

---

## Building from Source

### Prerequisites

* [Rust](https://www.rust-lang.org/tools/install) (MSVC toolchain on Windows)
* Visual Studio C++ Build Tools

### Build Steps

```powershell
git clone [https://github.com/SIMONxGHOST/tinyasr-persian-gui.git](https://github.com/SIMONxGHOST/tinyasr-persian-gui.git)
cd tinyasr-persian-gui
cargo build --release