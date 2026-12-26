//! Test videos made by GStreamer itself, so the tests need no other program (the media layer's own plugins make
//! what the media layer reads). Why not ffmpeg as before: ffmpeg is no longer a dependency of the project.
//! [Claude Sonnet 5.5, 2026-12-18]

#![allow(dead_code)]

use std::path::{Path, PathBuf};

use gst::prelude::*;
use gstreamer as gst;
use gstreamer_app as gst_app;

pub fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("cube-capture-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

/// What a test video is
#[derive(Clone)]
pub struct Clip {
    pub width: u32,
    pub height: u32,
    /// When each frame is shown, ns: one frame for each
    pub times_ns: Vec<u64>,
    /// "x264enc" or "x265enc"
    pub encoder: &'static str,
    /// mp4 or matroska (the latter also holds a second of sound, to try a file with an audio stream)
    pub mux: &'static str,
}

/// When frames number `n` are shown at 30 fps, ns (exact: 33 333 333.33… ns a frame, as a camera's clock gives)
pub fn at_30_fps(frames: impl Iterator<Item = u64>) -> impl Iterator<Item = u64> {
    frames.map(|n| n * 1_000_000_000 / 30)
}

impl Clip {
    /// `frames` frames at 30 fps, h264 in an mp4
    pub fn new(width: u32, height: u32, frames: u64) -> Clip {
        Clip { width, height, times_ns: at_30_fps(0..frames).collect(), encoder: "x264enc", mux: "mp4mux" }
    }
}

pub fn has(element: &str) -> bool {
    gst::init().unwrap();
    gst::ElementFactory::find(element).is_some()
}

/// A frame of the test pattern: a gradient that moves a little each frame, so no frame is one flat colour
fn i420(width: u32, height: u32, n: u64) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let mut data = Vec::with_capacity(w * h * 3 / 2);
    for y in 0..h {
        data.extend((0..w).map(|x| ((x + y + n as usize * 6) % 200) as u8 + 20));
    }
    data.extend((0..w * h / 4).map(|i| (60 + i % 90) as u8));
    data.extend((0..w * h / 4).map(|i| (160 - i % 90) as u8));
    data
}

/// What: marks an mp4 as filmed sideways, to be shown a quarter turn clockwise, as a phone does: in the matrix of the track's
/// header, with the picture's `height` as the shift. Why in the file's bytes: GStreamer only writes it since some version, and the
/// 1.24 of Ubuntu made a file without it, though it reads the mark well. [Claude Opus 5.6, 2026-12-24]
#[allow(dead_code)]
pub fn film_sideways(path: &Path, height: u32) {
    let mut bytes = std::fs::read(path).unwrap();
    let header = bytes.windows(4).position(|name| name == b"tkhd").expect("the track's header") + 4;
    // Its version says how long the times before the matrix are
    let matrix = header + if bytes[header] == 0 { 40 } else { 52 };
    let one = 1i32 << 16;
    for (i, value) in [0, one, 0, -one, 0, 0, height as i32 * one, 0, 1 << 30].into_iter().enumerate() {
        bytes[matrix + 4 * i..matrix + 4 * i + 4].copy_from_slice(&value.to_be_bytes());
    }
    std::fs::write(path, bytes).unwrap();
}

/// What: writes the clip to `path` and waits until the file is whole. Why `faststart`: the file's index comes
/// first, so a copy cut short (a test of that) still has one. [Claude Sonnet 5.5, 2026-12-18]
pub fn encode(path: &Path, clip: &Clip) {
    gst::init().unwrap();
    let make = |name: &str| gst::ElementFactory::make(name).build().unwrap_or_else(|_| panic!("GStreamer has no {name}"));
    let caps = gst::Caps::builder("video/x-raw")
        .field("format", "I420")
        .field("width", clip.width as i32)
        .field("height", clip.height as i32)
        .field("framerate", gst::Fraction::new(30, 1))
        .build();
    let source = gst_app::AppSrc::builder().caps(&caps).format(gst::Format::Time).build();
    let encoder = make(clip.encoder);
    if clip.encoder == "x264enc" {
        encoder.set_property_from_str("tune", "zerolatency");
        encoder.set_property_from_str("speed-preset", "ultrafast");
    }
    let parser = make(if clip.encoder == "x264enc" { "h264parse" } else { "h265parse" });
    let mux = make(clip.mux);
    if clip.mux == "mp4mux" {
        mux.set_property("faststart", true);
    }
    let sink = gst::ElementFactory::make("filesink").property("location", path.to_str().unwrap()).build().unwrap();
    let pipeline = gst::Pipeline::new();
    let convert = make("videoconvert");
    let mut chain = vec![source.clone().upcast::<gst::Element>(), convert, encoder, parser];
    chain.push(mux.clone());
    pipeline.add_many(&chain).unwrap();
    pipeline.add(&sink).unwrap();
    gst::Element::link_many(&chain).unwrap();
    mux.link(&sink).unwrap();
    // A second of sound beside the picture, for the files that hold a sound track
    if clip.mux == "matroskamux" {
        let audio = [make("audiotestsrc"), make("audioconvert"), make("vorbisenc")];
        audio[0].set_property("num-buffers", 40);
        pipeline.add_many(&audio).unwrap();
        gst::Element::link_many(&audio).unwrap();
        audio[2].link(&mux).unwrap();
    }
    pipeline.set_state(gst::State::Playing).unwrap();
    for (n, ns) in clip.times_ns.iter().enumerate() {
        let mut buffer = gst::Buffer::from_slice(i420(clip.width, clip.height, n as u64));
        let at = gst::ClockTime::from_nseconds(*ns);
        let b = buffer.get_mut().unwrap();
        b.set_pts(at);
        b.set_duration(gst::ClockTime::from_mseconds(33));
        source.push_buffer(buffer).unwrap();
    }
    source.end_of_stream().unwrap();
    let bus = pipeline.bus().unwrap();
    let done = bus.timed_pop_filtered(gst::ClockTime::from_seconds(60), &[gst::MessageType::Eos, gst::MessageType::Error]);
    pipeline.set_state(gst::State::Null).unwrap();
    match done.as_ref().map(|m| m.view()) {
        Some(gst::MessageView::Eos(_)) => {}
        Some(gst::MessageView::Error(e)) => panic!("{} cannot be made: {} {:?}", path.display(), e.error(), e.debug()),
        _ => panic!("{} was not finished in time", path.display()),
    }
}

/// A test video of `frames` frames at 30 fps, h264 in an mp4
pub fn test_video(name: &str, width: u32, height: u32, frames: u64) -> PathBuf {
    let path = scratch(name);
    encode(&path, &Clip::new(width, height, frames));
    path
}

/// What: a second of sound and no picture, as an Ogg file. [Claude Sonnet 5.5, 2026-12-18]
pub fn sound_only(path: &Path) {
    gst::init().unwrap();
    let make = |name: &str| gst::ElementFactory::make(name).build().unwrap_or_else(|_| panic!("GStreamer has no {name}"));
    let source = make("audiotestsrc");
    source.set_property("num-buffers", 40);
    let sink = gst::ElementFactory::make("filesink").property("location", path.to_str().unwrap()).build().unwrap();
    let chain = [source, make("audioconvert"), make("vorbisenc"), make("oggmux"), sink];
    let pipeline = gst::Pipeline::new();
    pipeline.add_many(&chain).unwrap();
    gst::Element::link_many(&chain).unwrap();
    pipeline.set_state(gst::State::Playing).unwrap();
    let done = pipeline.bus().unwrap().timed_pop_filtered(gst::ClockTime::from_seconds(30), &[gst::MessageType::Eos]);
    pipeline.set_state(gst::State::Null).unwrap();
    assert!(done.is_some(), "the sound was not written");
}
