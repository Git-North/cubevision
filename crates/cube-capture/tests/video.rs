//! Frames out of video files; the test videos are made by GStreamer in a temporary folder (see `common`)

mod common;

use std::path::Path;
use std::time::{Duration, Instant};

use common::{Clip, encode, film_sideways, has, scratch, test_video};
use cube_capture::{Image, VideoOptions, VideoReader};

fn all(path: &Path, options: &VideoOptions) -> Vec<Image> {
    let mut reader = VideoReader::open(path, options).unwrap();
    let mut images = Vec::new();
    while let Some(image) = reader.next_image().unwrap() {
        images.push(image);
    }
    images
}

/// Breaks if a frame is lost, mis-sized, not opaque RGBA, or not given the time it is shown.
#[test]
fn reads_every_frame() {
    let path = test_video("plain.mp4", 320, 240, 30);
    let reader = VideoReader::open(&path, &VideoOptions::default()).unwrap();
    let info = reader.info();
    assert_eq!((info.width, info.height, info.fps, info.rotation), (320, 240, 30.0, 0));
    assert!(info.codec.contains("H.264"), "{}", info.codec);
    assert!((info.duration.unwrap() - 1.0).abs() < 0.1, "{:?}", info.duration);
    assert!(info.frames.is_some_and(|n| (29..=31).contains(&n)), "{:?}", info.frames);
    let images = all(&path, &VideoOptions::default());
    assert_eq!(images.len(), 30);
    assert!(images.iter().all(|f| f.data.len() == 320 * 240 * 4 && (f.width, f.height) == (320, 240)));
    // RGBA, opaque; the test pattern is not one flat colour
    assert!(images[0].data.chunks(4).all(|px| px[3] == 255));
    assert!(images[0].data.chunks(4).any(|px| px[..3] != images[0].data[..3]));
    // The times are the frames' own, in ms
    let times: Vec<f64> = images.iter().map(|f| f.t).collect();
    assert_eq!(times[..4], [0.0, 33.0, 67.0, 100.0]);
    assert_eq!(times[29], 967.0);
}

/// Breaks if a wide video is not shrunk to the width ChronoCube reads, or its height is not made even.
#[test]
fn a_wide_video_is_scaled_to_1280() {
    let path = test_video("wide.mp4", 1920, 1080, 30);
    let reader = VideoReader::open(&path, &VideoOptions::default()).unwrap();
    assert_eq!((reader.info().width, reader.info().height), (1280, 720));
    let images = all(&path, &VideoOptions::default());
    assert_eq!(images.len(), 30);
    assert!(images.iter().all(|f| (f.width, f.height) == (1280, 720) && f.data.len() == 1280 * 720 * 4));
    // As filmed when asked
    let full = VideoOptions { max_width: None, ..VideoOptions::default() };
    assert_eq!(all(&path, &full).iter().map(|f| (f.width, f.height, f.data.len())).next(), Some((1920, 1080, 1920 * 1080 * 4)));
    // The height is even, as the site makes it: 853 rows become 854
    let odd = test_video("odd.mp4", 1920, 1280, 4);
    let narrow = VideoOptions { max_width: Some(1279), ..VideoOptions::default() };
    assert_eq!(all(&odd, &narrow).iter().map(|f| (f.width, f.height)).next(), Some((1279, 852)));
}

/// Breaks if a phone's video, filmed sideways and tagged with its rotation, comes out sideways.
#[test]
fn rotated_video_swaps_size() {
    let out = scratch("rotated.mp4");
    encode(&out, &Clip::new(320, 240, 30));
    let plain = all(&out, &VideoOptions::default());
    film_sideways(&out, 240);
    let reader = VideoReader::open(&out, &VideoOptions::default()).unwrap();
    assert_eq!((reader.info().width, reader.info().height), (240, 320));
    assert_eq!(reader.info().rotation.abs(), 90);
    let images = all(&out, &VideoOptions::default());
    assert_eq!(images.len(), 30);
    assert!(images.iter().all(|f| (f.width, f.height) == (240, 320) && f.data.len() == 240 * 320 * 4));
    // Turned clockwise, not the other way, which would stand on its head: what was at the left is at the top. [Claude Opus 5.6, 2026-12-24]
    let green = |image: &Image, x: usize, y: usize| i32::from(image.data[(y * image.width + x) * 4 + 1]);
    let apart = |from: &dyn Fn(usize, usize) -> (usize, usize)| {
        let places = (0..320).step_by(7).flat_map(|y| (0..240).step_by(7).map(move |x| (x, y)));
        let gaps: Vec<i32> = places.map(|(x, y)| (green(&images[9], x, y) - green(&plain[9], from(x, y).0, from(x, y).1)).abs()).collect();
        gaps.iter().sum::<i32>() / gaps.len() as i32
    };
    let (clockwise, back) = (apart(&|x, y| (y, 239 - x)), apart(&|x, y| (319 - y, x)));
    assert!(clockwise < 6 && back > 20, "off by {clockwise} turned clockwise, by {back} the other way");
}

/// Breaks if a file cut short does not give its frames and then end, as a whole one does.
#[test]
fn truncated_video_ends_cleanly() {
    let path = test_video("whole.mp4", 320, 240, 30);
    let bytes = std::fs::read(&path).unwrap();
    let cut = scratch("cut.mp4");
    std::fs::write(&cut, &bytes[..bytes.len() * 6 / 10]).unwrap();
    let images = all(&cut, &VideoOptions::default());
    assert!(!images.is_empty() && images.len() < 30, "{} frames", images.len());
    assert!(images.iter().all(|f| f.data.len() == 320 * 240 * 4));
}

/// Breaks if a file that is no video, a missing file, or a sound alone is not explained by its name and reason.
#[test]
fn a_file_that_is_no_video_is_explained() {
    let text = scratch("notes.mp4");
    std::fs::write(&text, "not a video").unwrap();
    let error = format!("{:#}", VideoReader::open(&text, &VideoOptions::default()).err().expect("no video in it"));
    assert!(error.contains("notes.mp4 couldn't be opened as a video. If other apps") && error.contains("(GStreamer said: "), "{error}");
    let missing = scratch("nowhere.mp4");
    let error = format!("{:#}", VideoReader::open(&missing, &VideoOptions::default()).err().expect("no file"));
    assert!(error.starts_with("There's no file at ") && error.contains("nowhere.mp4"), "{error}");
    // Sound only: no video stream
    let sound = scratch("sound.ogg");
    common::sound_only(&sound);
    let error = format!("{:#}", VideoReader::open(&sound, &VideoOptions::default()).err().expect("no picture"));
    assert!(error.starts_with("There's no video in ") && error.contains("sound.ogg"), "{error}");
}

/// Breaks if the frames get the times of a steady 30 fps instead of their own (a pause shifts them).
#[test]
fn frame_times_follow_the_timestamps() {
    // A pause of five frames after every ten: the times are not those of a steady 30 fps
    let path = scratch("uneven.mp4");
    let times_ns: Vec<u64> = common::at_30_fps((0..30u64).map(|n| n + n / 10 * 5)).collect();
    encode(&path, &Clip { times_ns: times_ns.clone(), ..Clip::new(160, 120, 30) });
    let times: Vec<f64> = all(&path, &VideoOptions::default()).iter().map(|f| f.t).collect();
    assert_eq!(times.len(), 30);
    // The pause is kept: frame 9 at 300 ms, frame 10 at 500
    assert_eq!((times[9], times[10]), (300.0, 500.0), "{times:?}");
    // Each is the frame's time in ms, halves up
    assert_eq!(times, times_ns.iter().map(|ns| (*ns as f64 / 1e6 + 0.5).floor()).collect::<Vec<_>>());
}

/// Breaks if a reader dropped before the end hangs the program or keeps the decoder running.
#[test]
fn a_reader_dropped_early_stops() {
    let path = test_video("left.mp4", 1920, 1080, 30);
    let mut reader = VideoReader::open(&path, &VideoOptions::default()).unwrap();
    assert!(reader.next_image().unwrap().is_some());
    drop(reader);
}

/// Breaks if reading from a time asked loses the video's own times, or a start past the end is not said.
#[test]
fn a_video_is_read_from_where_asked_with_its_own_times() {
    let path = test_video("later.mp4", 320, 240, 30);
    let from = VideoOptions { start: 0.5, ..VideoOptions::default() };
    let images = all(&path, &from);
    // Half of the 30 frames, the first one at half a second of the video
    assert!((14..=16).contains(&images.len()), "{} frames", images.len());
    assert!((images[0].t - 500.0).abs() <= 34.0, "starts at {} ms", images[0].t);
    assert_eq!(images.last().unwrap().t, 967.0);
    assert!(images.windows(2).all(|w| w[1].t > w[0].t));
    // Past the end: no frame, said as such; a start that is no number is the beginning
    let past = VideoOptions { start: 30.0, ..VideoOptions::default() };
    let mut reader = VideoReader::open(&path, &past).unwrap();
    assert!(reader.next_image().is_err());
    assert_eq!(all(&path, &VideoOptions { start: f64::NAN, ..VideoOptions::default() }).len(), 30);
}

/// Breaks if a stand-in for a camera (a video at its own pace) runs as fast as it can instead.
#[test]
fn a_video_can_be_played_at_its_own_pace() {
    let path = test_video("paced.mp4", 160, 120, 30);
    let started = Instant::now();
    let images = all(&path, &VideoOptions { realtime: true, ..VideoOptions::default() });
    assert_eq!(images.len(), 30);
    assert!(started.elapsed() > Duration::from_millis(800), "{:?}", started.elapsed());
}

/// Breaks if a file with a sound track is not read, or its picture is lost to the sound (phone videos have both).
#[test]
fn a_video_with_sound_is_read() {
    let path = scratch("sound.mkv");
    encode(&path, &Clip { mux: "matroskamux", ..Clip::new(160, 120, 30) });
    assert_eq!(all(&path, &VideoOptions::default()).len(), 30);
}

/// Breaks if the video a phone makes (HEVC) cannot be decoded here. Skipped where this system's GStreamer cannot
/// make an HEVC file to try.
#[test]
fn an_hevc_video_is_read() {
    if !has("x265enc") {
        eprintln!("no x265enc: HEVC not tried");
        return;
    }
    let path = scratch("hevc.mp4");
    encode(&path, &Clip { encoder: "x265enc", ..Clip::new(320, 240, 30) });
    let reader = VideoReader::open(&path, &VideoOptions::default()).unwrap();
    assert!(reader.info().codec.contains("H.265"), "{}", reader.info().codec);
    assert_eq!(all(&path, &VideoOptions::default()).len(), 30);
}

/// Breaks if a busy computer loses frames: the last one of about one video in a hundred went missing, and with it maybe a
/// solve's last move. Many reads at once are the load; each must give every frame, in its time.
/// [Claude Opus 5.6, 2026-12-23]
#[test]
fn many_videos_read_at_once_are_whole() {
    let (mp4, mkv) = (test_video("busy.mp4", 160, 120, 30), scratch("busy.mkv"));
    encode(&mkv, &Clip { mux: "matroskamux", ..Clip::new(160, 120, 30) });
    std::thread::scope(|scope| {
        for reader in 0..8 {
            let path = if reader % 2 == 0 { &mp4 } else { &mkv };
            scope.spawn(move || {
                for time in 0..12 {
                    let images = all(path, &VideoOptions::default());
                    assert_eq!(images.len(), 30, "reader {reader}, time {time}");
                    assert_eq!(images.last().unwrap().t, 967.0, "reader {reader}, time {time}");
                }
            });
        }
    });
}
