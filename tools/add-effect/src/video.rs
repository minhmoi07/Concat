// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Concat contributors
//!
//! Video I/O through an `ffmpeg` binary used as a raw-frame pipe:
//! decode `ffmpeg -i <in> -f rawvideo -pix_fmt rgba -` on stdout,
//! encode the reverse on stdin. This keeps the standalone test app free
//! of native decode libraries (and of building Concat's whole media
//! stack); any reasonably recent `ffmpeg` works.
//!
//! Lookup order: `$FFMPEG`, `./tools/ffmpeg`, `<exe-dir>/tools/ffmpeg`,
//! then `$PATH`. A static build for testing can be dropped into
//! `tools/` (see README.md) - it is not required at runtime.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use crate::frame::Frame;

/// Dimensions and frame rate of a video stream.
#[derive(Clone, Copy, Debug)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    /// Container duration in seconds (`0.0` when ffmpeg did not say).
    pub duration_secs: f64,
}

/// Finds an `ffmpeg` executable (see module docs for the search order).
pub fn find_ffmpeg() -> Option<PathBuf> {
    if let Ok(env_path) = std::env::var("FFMPEG") {
        if !env_path.is_empty() {
            return Some(PathBuf::from(env_path));
        }
    }
    let mut candidates = vec![PathBuf::from("tools").join("ffmpeg")];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("tools").join("ffmpeg"));
            candidates.push(dir.join("..").join("tools").join("ffmpeg"));
        }
    }
    for candidate in candidates {
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join("ffmpeg");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Reads width/height/fps from `ffmpeg -i` stderr output.
pub fn probe(ffmpeg: &Path, input: &Path) -> Result<VideoInfo, String> {
    let output = Command::new(ffmpeg)
        .arg("-i")
        .arg(input)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .map_err(|error| format!("could not run {}: {error}", ffmpeg.display()))?;
    let text = String::from_utf8_lossy(&output.stderr);
    parse_probe(&text).ok_or_else(|| {
        format!(
            "could not read video info from {} (ffmpeg said: {})",
            input.display(),
            first_error_line(&text)
        )
    })
}

fn first_error_line(text: &str) -> String {
    text.lines()
        .find(|line| line.contains(": ") && !line.contains("Stream"))
        .unwrap_or("no video stream found")
        .trim()
        .to_owned()
}

/// Parses the first `Video:` line of `ffmpeg -i` output.
fn parse_probe(text: &str) -> Option<VideoInfo> {
    let line = text.lines().find(|line| line.contains("Video:"))?;
    let mut width = None;
    let mut height = None;
    let mut fps = None;
    let tokens: Vec<&str> = line.split_whitespace().collect();
    for (i, token) in tokens.iter().enumerate() {
        let trimmed = token.trim_matches(|c: char| c == ',' || c == '[' || c == ']');
        if width.is_none() {
            if let Some((w, h)) = trimmed.split_once('x') {
                if let (Ok(w), Ok(h)) = (w.parse::<u32>(), h.parse::<u32>()) {
                    if w > 0 && h > 0 {
                        width = Some(w);
                        height = Some(h);
                        continue;
                    }
                }
            }
        }
        if fps.is_none() && (*token == "fps" || token.ends_with("fps") || token.ends_with("fps,")) {
            if i > 0 {
                if let Ok(value) = tokens[i - 1].trim_matches(',').parse::<f64>() {
                    if value > 0.0 {
                        fps = Some(value);
                    }
                }
            }
        }
    }
    Some(VideoInfo {
        width: width?,
        height: height?,
        fps: fps.unwrap_or(30.0),
        duration_secs: parse_duration(text),
    })
}

/// Parses the `Duration: 00:00:03.frac,` field of `ffmpeg -i` output.
fn parse_duration(text: &str) -> f64 {
    let Some(line) = text.lines().find(|line| line.contains("Duration:")) else {
        return 0.0;
    };
    let Some(after) = line.split("Duration:").nth(1) else {
        return 0.0;
    };
    let token = after.split_whitespace().next().unwrap_or("");
    let mut parts = token.trim_end_matches(',').split(':');
    let (Some(h), Some(m), Some(s)) = (parts.next(), parts.next(), parts.next()) else {
        return 0.0;
    };
    let parse = |part: &str| part.parse::<f64>().unwrap_or(0.0);
    parse(h) * 3600.0 + parse(m) * 60.0 + parse(s)
}

/// Streaming raw-RGBA frame decoder over an `ffmpeg` child process.
pub struct FrameReader {
    child: Child,
    stdout: ChildStdout,
    frame_bytes: usize,
    info: VideoInfo,
}

impl FrameReader {
    pub fn open(ffmpeg: &Path, input: &Path, info: VideoInfo) -> Result<FrameReader, String> {
        let frame_bytes = Frame::byte_len(info.width, info.height);
        let mut child = Command::new(ffmpeg)
            .arg("-v")
            .arg("error")
            .arg("-i")
            .arg(input)
            .arg("-f")
            .arg("rawvideo")
            .arg("-pix_fmt")
            .arg("rgba")
            .arg("-")
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|error| format!("could not start {}: {error}", ffmpeg.display()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "ffmpeg decoder has no stdout".to_owned())?;
        Ok(FrameReader {
            child,
            stdout,
            frame_bytes,
            info,
        })
    }

    pub fn info(&self) -> VideoInfo {
        self.info
    }

    /// Next decoded frame, or `None` at end of stream.
    pub fn next_frame(&mut self) -> Result<Option<Frame>, String> {
        let mut buffer = vec![0u8; self.frame_bytes];
        match self.stdout.read_exact(&mut buffer) {
            Ok(()) => Ok(Some(Frame::new(self.info.width, self.info.height, buffer))),
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
            Err(error) => Err(format!("ffmpeg decode: {error}")),
        }
    }
}

impl Drop for FrameReader {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Streaming raw-RGBA frame encoder over an `ffmpeg` child process.
pub struct FrameWriter {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
}

impl FrameWriter {
    pub fn open(ffmpeg: &Path, info: VideoInfo, output: &Path) -> Result<FrameWriter, String> {
        let fps = format_fps(info.fps);
        let size = format!("{}x{}", info.width, info.height);
        let mut child = Command::new(ffmpeg)
            .arg("-y")
            .arg("-v")
            .arg("error")
            .arg("-f")
            .arg("rawvideo")
            .arg("-pix_fmt")
            .arg("rgba")
            .arg("-s")
            .arg(size)
            .arg("-r")
            .arg(fps)
            .arg("-i")
            .arg("-")
            .arg("-an")
            // yuv420p needs even dimensions; shave at most 1px off odd sizes.
            .args(if info.width % 2 == 1 || info.height % 2 == 1 {
                vec!["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2"]
            } else {
                vec![]
            })
            .arg("-c:v")
            .arg("libx264")
            .arg("-pix_fmt")
            .arg("yuv420p")
            .arg("-crf")
            .arg("18")
            .arg("-preset")
            .arg("veryfast")
            .arg(output)
            .stdin(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|error| format!("could not start {}: {error}", ffmpeg.display()))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "ffmpeg encoder has no stdin".to_owned())?;
        Ok(FrameWriter {
            child: Some(child),
            stdin: Some(stdin),
        })
    }

    pub fn write_frame(&mut self, frame: &Frame) -> Result<(), String> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| "ffmpeg encoder already closed".to_owned())?;
        stdin
            .write_all(frame.pixels())
            .map_err(|error| format!("ffmpeg encode: {error}"))
    }

    /// Closes the pipe and waits; errors if ffmpeg failed.
    pub fn finish(mut self) -> Result<(), String> {
        drop(self.stdin.take());
        let mut child = self
            .child
            .take()
            .ok_or_else(|| "ffmpeg encoder already finished".to_owned())?;
        let status = child
            .wait()
            .map_err(|error| format!("ffmpeg encode wait: {error}"))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("ffmpeg encoder exited with {status}"))
        }
    }
}

fn format_fps(fps: f64) -> String {
    let text = format!("{fps:.3}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text.is_empty() { "30" } else { text }.to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ffmpeg_probe_output() {
        let text = "Input #0, mov,mp4:\n  Duration: 00:01:23.45, start: 0.000000, bitrate: 1234 kb/s\n  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 1920x1080 [SAR 1:1 DAR 16:9], 29.97 fps, 29.97 tbr, 30k tbn\n";
        let info = parse_probe(text).expect("probe line parses");
        assert_eq!((info.width, info.height), (1920, 1080));
        assert!((info.fps - 29.97).abs() < 1e-9);
        assert!((info.duration_secs - 83.45).abs() < 1e-9);
    }

    #[test]
    fn formats_fps_without_trailing_zeros() {
        assert_eq!(format_fps(30.0), "30");
        assert_eq!(format_fps(29.97), "29.97");
        assert_eq!(format_fps(23.976), "23.976");
    }
}
