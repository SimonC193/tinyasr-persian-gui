#![windows_subsystem = "windows"]

use eframe::egui;
use hound::WavReader;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

fn get_app_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|exe_path| exe_path.parent().map(|p| p.to_path_buf()))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
}

fn convert_to_wav_16k_mono(
    ffmpeg_path: &Path,
    input_audio: &Path,
    output_wav: &Path,
) -> Result<(), String> {
    if !ffmpeg_path.exists() {
        return Err(format!("ffmpeg.exe not found at: {}", ffmpeg_path.display()));
    }

    let mut cmd = Command::new(ffmpeg_path);
    cmd.args([
        "-y",
        "-i",
        input_audio.to_str().ok_or("Invalid input audio path")?,
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        output_wav.to_str().ok_or("Invalid output WAV path")?,
    ]);

    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let status = cmd
        .output()
        .map_err(|e| format!("Failed to run ffmpeg: {e}"))?;

    if !status.status.success() {
        let stderr = String::from_utf8_lossy(&status.stderr);
        return Err(format!("WAV conversion failed:\n{stderr}"));
    }

    Ok(())
}

fn read_wav_mono_16k(path: &Path) -> Result<Vec<f32>, String> {
    let mut reader = WavReader::open(path).map_err(|e| format!("Failed to open WAV: {e}"))?;
    let spec = reader.spec();

    if spec.sample_rate != 16000 {
        return Err(format!(
            "Sample rate must be 16000 Hz, found {} Hz.",
            spec.sample_rate
        ));
    }

    let channels = spec.channels as usize;
    if channels == 0 {
        return Err("Invalid channel count in WAV file.".to_string());
    }

    let mono_samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => {
            let max_val = (1_i64 << (spec.bits_per_sample - 1)) as f32;
            let all: Vec<f32> = reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / max_val))
                .collect::<Result<_, _>>()
                .map_err(|e| format!("Failed to read integer WAV samples: {e}"))?;

            if channels == 1 {
                all
            } else {
                all.chunks(channels)
                    .map(|chunk| chunk.iter().sum::<f32>() / channels as f32)
                    .collect()
            }
        }
        hound::SampleFormat::Float => {
            let all: Vec<f32> = reader
                .samples::<f32>()
                .collect::<Result<_, _>>()
                .map_err(|e| format!("Failed to read float WAV samples: {e}"))?;

            if channels == 1 {
                all
            } else {
                all.chunks(channels)
                    .map(|chunk| chunk.iter().sum::<f32>() / channels as f32)
                    .collect()
            }
        }
    };

    Ok(mono_samples)
}

fn save_transcript_to_file(output_txt: &Path, text: &str) -> Result<(), String> {
    if let Some(parent) = output_txt.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create output folder: {e}"))?;
        }
    }

    fs::write(output_txt, text).map_err(|e| format!("Failed to save output TXT: {e}"))?;
    Ok(())
}

#[derive(Default)]
struct SharedState {
    is_running: bool,
    status: String,
    transcript: String,
}

fn run_pipeline(
    app_dir: PathBuf,
    input_audio: PathBuf,
    output_txt: PathBuf,
    threads: usize,
    stop_flag: Arc<AtomicBool>,
    state_arc: Arc<Mutex<SharedState>>,
    repaint_ctx: egui::Context,
) -> Result<(String, bool), String> {
    let ffmpeg_path = app_dir.join("ffmpeg.exe");
    let asr_path = app_dir.join("fa.tzf");
    let vad_path = app_dir.join("silero_vad.onnx");
    let temp_wav = app_dir.join("temp_converted_16k.wav");

    if !asr_path.exists() {
        return Err(format!("ASR model not found: {}", asr_path.display()));
    }
    if !vad_path.exists() {
        return Err(format!("VAD model not found: {}", vad_path.display()));
    }

    if stop_flag.load(Ordering::Relaxed) {
        save_transcript_to_file(&output_txt, "")?;
        return Ok((String::new(), true));
    }

    convert_to_wav_16k_mono(&ffmpeg_path, &input_audio, &temp_wav)?;
    let audio = read_wav_mono_16k(&temp_wav)?;
    let _ = fs::remove_file(&temp_wav);

    let asr_bytes = fs::read(&asr_path).map_err(|e| format!("Failed to read fa.tzf: {e}"))?;
    let vad_bytes =
        fs::read(&vad_path).map_err(|e| format!("Failed to read silero_vad.onnx: {e}"))?;

    let files = tinyasr::Files {
        asr: &asr_bytes,
        vad: &vad_bytes,
    };
    let models = tinyasr::Models::load(files).map_err(|e| format!("Failed to load models: {e}"))?;
    let transcription = tinyasr::Transcription::new(&models, &audio, &["fa"], threads);

    let mut lines: Vec<String> = Vec::new();
    let mut stopped_early = false;

    for words in transcription {
        let line: String = words
            .into_iter()
            .map(|w| w.text)
            .collect::<Vec<_>>()
            .join(" ");

        if !line.trim().is_empty() {
            lines.push(line);
            let current_text = lines.join("\n");
            {
                let mut guard = state_arc.lock().unwrap();
                guard.transcript = current_text;
            }
            repaint_ctx.request_repaint();
        }

        if stop_flag.load(Ordering::Relaxed) {
            stopped_early = true;
            break;
        }
    }

    let full_text = lines.join("\n");
    save_transcript_to_file(&output_txt, &full_text)?;

    Ok((full_text, stopped_early))
}

struct TinyAsrGui {
    app_dir: PathBuf,
    input_audio: String,
    output_txt: String,
    threads: usize,
    stop_flag: Arc<AtomicBool>,
    state: Arc<Mutex<SharedState>>,
}

impl TinyAsrGui {
    fn new() -> Self {
        let app_dir = get_app_dir();
        let default_output = app_dir
            .join("output")
            .join("transcript.txt")
            .to_string_lossy()
            .to_string();

        Self {
            app_dir,
            input_audio: String::new(),
            output_txt: default_output,
            threads: 4,
            stop_flag: Arc::new(AtomicBool::new(false)),
            state: Arc::new(Mutex::new(SharedState {
                is_running: false,
                status: "Ready. Select an audio file and start transcription.".to_string(),
                transcript: String::new(),
            })),
        }
    }
}

impl eframe::App for TinyAsrGui {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let (is_running, status_text, transcript_text) = {
            let guard = self.state.lock().unwrap();
            (
                guard.is_running,
                guard.status.clone(),
                guard.transcript.clone(),
            )
        };

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("TinyASR Persian Audio Transcriber");
            ui.add_space(8.0);

            ui.horizontal(|ui| {
                ui.label("Input audio:");
                ui.text_edit_singleline(&mut self.input_audio);
                if ui
                    .add_enabled(!is_running, egui::Button::new("Browse..."))
                    .clicked()
                {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter(
                            "Audio",
                            &["wav", "mp3", "m4a", "ogg", "flac", "opus", "aac", "wma"],
                        )
                        .pick_file()
                    {
                        self.input_audio = path.display().to_string();
                        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                            self.output_txt = self
                                .app_dir
                                .join("output")
                                .join(format!("{stem}.txt"))
                                .display()
                                .to_string();
                        }
                    }
                }
            });

            ui.add_space(6.0);

            ui.horizontal(|ui| {
                ui.label("Output TXT:");
                ui.text_edit_singleline(&mut self.output_txt);
                if ui
                    .add_enabled(!is_running, egui::Button::new("Save As..."))
                    .clicked()
                {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Text", &["txt"])
                        .set_file_name("transcript.txt")
                        .save_file()
                    {
                        self.output_txt = path.display().to_string();
                    }
                }
            });

            ui.add_space(6.0);

            ui.horizontal(|ui| {
                ui.label("Threads:");
                ui.add_enabled(
                    !is_running,
                    egui::Slider::new(&mut self.threads, 1..=16),
                );
            });

            ui.add_space(10.0);

            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        !is_running && !self.input_audio.trim().is_empty(),
                        egui::Button::new("Convert to WAV & Transcribe"),
                    )
                    .clicked()
                {
                    self.stop_flag.store(false, Ordering::SeqCst);

                    let app_dir = self.app_dir.clone();
                    let input_path = PathBuf::from(self.input_audio.trim());
                    let output_path = PathBuf::from(self.output_txt.trim());
                    let threads = self.threads;
                    let stop_flag = Arc::clone(&self.stop_flag);
                    let state_arc = Arc::clone(&self.state);
                    let repaint_ctx = ctx.clone();

                    {
                        let mut guard = state_arc.lock().unwrap();
                        guard.is_running = true;
                        guard.status =
                            "Converting to 16kHz mono WAV and transcribing...".to_string();
                        guard.transcript.clear();
                    }

                    let thread_state = Arc::clone(&state_arc);
                    let thread_ctx = repaint_ctx.clone();

                    thread::spawn(move || {
                        let res = run_pipeline(
                            app_dir,
                            input_path,
                            output_path,
                            threads,
                            stop_flag,
                            thread_state,
                            thread_ctx,
                        );
                        let mut guard = state_arc.lock().unwrap();
                        guard.is_running = false;
                        match res {
                            Ok((text, stopped_early)) => {
                                guard.transcript = text;
                                if stopped_early {
                                    guard.status =
                                        "Stopped early. Partial transcript saved to TXT file."
                                            .to_string();
                                } else {
                                    guard.status =
                                        "Done. Full transcript saved to TXT file.".to_string();
                                }
                            }
                            Err(err) => {
                                guard.status = format!("Error: {err}");
                            }
                        }
                        repaint_ctx.request_repaint();
                    });
                }

                if ui
                    .add_enabled(is_running, egui::Button::new("Stop & Save"))
                    .clicked()
                {
                    self.stop_flag.store(true, Ordering::SeqCst);
                    let mut guard = self.state.lock().unwrap();
                    guard.status =
                        "Stopping after current segment and saving partial transcript...".to_string();
                }
            });

            ui.add_space(8.0);
            ui.label(format!("Status: {status_text}"));
            ui.add_space(8.0);
            ui.separator();
            ui.add_space(6.0);

            ui.label("Transcript preview:");
            egui::ScrollArea::vertical()
                .max_height(260.0)
                .show(ui, |ui| {
                    let mut editable = transcript_text;
                    ui.add(
                        egui::TextEdit::multiline(&mut editable)
                            .desired_width(f32::INFINITY)
                            .desired_rows(10),
                    );
                });
        });

        if is_running {
            ctx.request_repaint_after(std::time::Duration::from_millis(150));
        }
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([680.0, 480.0]),
        ..Default::default()
    };

    eframe::run_native(
        "TinyASR Persian GUI",
        options,
        Box::new(|_cc| Ok(Box::new(TinyAsrGui::new()))),
    )
}