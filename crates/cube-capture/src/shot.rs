//! A camera's frame as it was sent, made a picture only when it is read.
//!
//! What: `Shot` is a picture, or the camera's own bytes (JPEG, NV12, YUY2…) with the `Developer` that makes a picture of them.
//! Why: frames that wait for a slow reader took 3.7 MB each at 1280×720 as RGBA; as sent they take 1.4 MB as NV12 and a
//! fraction of that as JPEG. Why GStreamer again and not our own sums: the elements are those a camera read at once goes
//! through, so the pixels are the same to the last byte. [Claude Opus 5.6, 2026-12-24]

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use gst::prelude::*;
use gstreamer as gst;
use gstreamer_app as gst_app;
use gstreamer_video as gst_video;

use crate::Image;
use crate::media::{self, Shape, Stopped};

/// How long one frame may take to become a picture. None came: it was broken, and the decoder left it out
const DEVELOPING: Duration = Duration::from_secs(2);

/// A frame of a camera or a video. Cheap to clone. [Claude Opus 5.6, 2026-12-24]
#[derive(Clone)]
pub enum Shot {
    Read(Arc<Image>),
    Sent(Sent),
}

/// The camera's own bytes, and what makes a picture of them
#[derive(Clone)]
pub struct Sent {
    buffer: gst::Buffer,
    developer: Arc<Developer>,
    t: f64,
}

/// What stays in memory of a shot whose bytes went to a file: all that is needed to put it together again
pub enum Rest {
    Read { width: usize, height: usize, t: f64 },
    Sent { layout: Option<Layout>, developer: Arc<Developer>, t: f64 },
}

/// What: where the rows and planes of a raw frame start. Why: a camera that pads them says so beside its bytes, not in them;
/// left out, the frame would be read askew. [Claude Opus 5.6, 2026-12-24]
pub struct Layout {
    format: gst_video::VideoFormat,
    size: (u32, u32),
    offsets: Vec<usize>,
    strides: Vec<i32>,
}

impl From<Image> for Shot {
    fn from(image: Image) -> Self {
        Shot::Read(Arc::new(image))
    }
}

impl Shot {
    /// The memory it takes, bytes
    pub fn size(&self) -> usize {
        match self {
            Shot::Read(image) => image.data.len(),
            Shot::Sent(sent) => sent.buffer.size(),
        }
    }

    /// The picture; None: the camera sent a broken one, which its decoder leaves out
    pub fn image(self) -> Result<Option<Image>> {
        match self {
            Shot::Read(image) => Ok(Some(Arc::unwrap_or_clone(image))),
            Shot::Sent(sent) => Ok(sent.developer.develop(&sent.buffer)?.map(|image| Image { t: sent.t, ..image })),
        }
    }

    /// What: its bytes for a file, and the rest of it. A picture goes without its alpha, which is always 255.
    /// [Claude Opus 5.6, 2026-12-24]
    pub fn apart(&self) -> Result<(Rest, Vec<u8>)> {
        match self {
            Shot::Read(image) => {
                let rgb = image.data.as_chunks::<4>().0.iter().flat_map(|&[r, g, b, _]| [r, g, b]).collect();
                Ok((Rest::Read { width: image.width, height: image.height, t: image.t }, rgb))
            }
            Shot::Sent(sent) => {
                let bytes = sent.buffer.map_readable().context("reading a frame of the camera")?.to_vec();
                let layout = sent.buffer.meta::<gst_video::VideoMeta>().map(|meta| Layout {
                    format: meta.format(),
                    size: (meta.width(), meta.height()),
                    offsets: meta.offset().to_vec(),
                    strides: meta.stride().to_vec(),
                });
                Ok((Rest::Sent { layout, developer: sent.developer.clone(), t: sent.t }, bytes))
            }
        }
    }
}

impl Rest {
    /// The shot again, from the bytes `Shot::apart` gave
    pub fn whole(self, bytes: Vec<u8>) -> Result<Shot> {
        match self {
            Rest::Read { width, height, t } => {
                let mut data = Vec::with_capacity(width * height * 4);
                bytes.as_chunks::<3>().0.iter().for_each(|&[r, g, b]| data.extend([r, g, b, 255]));
                Ok(Image { data, width, height, t }.into())
            }
            Rest::Sent { layout, developer, t } => {
                let mut buffer = gst::Buffer::from_mut_slice(bytes);
                if let (Some(layout), Some(buffer)) = (layout, buffer.get_mut()) {
                    let ((width, height), flags) = (layout.size, gst_video::VideoFrameFlags::empty());
                    gst_video::VideoMeta::add_full(buffer, flags, layout.format, width, height, &layout.offsets, &layout.strides)
                        .context("putting a frame together again")?;
                }
                Ok(Shot::Sent(Sent { buffer, developer, t }))
            }
        }
    }
}

/// The elements a camera's frames go through to become pictures, apart from the camera
struct Running {
    source: gst_app::AppSrc,
    sink: gst_app::AppSink,
    bus: gst::Bus,
    /// Frames put in so far: each one's time, so a late picture is not taken for the next one's
    count: u64,
    _pipeline: Stopped,
}

pub struct Developer {
    caps: gst::Caps,
    shape: Shape,
    /// None before the first frame, and after a failure: begun anew then
    running: Mutex<Option<Running>>,
}

impl Developer {
    /// For frames of `caps`, shaped as the camera's own pipeline would
    pub(crate) fn new(caps: gst::Caps, shape: Shape) -> Developer {
        Developer { caps, shape, running: Mutex::new(None) }
    }

    fn start(&self) -> Result<Running> {
        let pipeline = gst::Pipeline::new();
        let source = gst_app::AppSrc::builder().caps(&self.caps).format(gst::Format::Time).build();
        let decode = gst::ElementFactory::make("decodebin")
            .build()
            .with_context(|| format!("GStreamer is missing its part decodebin. {}", media::INCOMPLETE))?;
        let sink = gst_app::AppSink::builder().sync(false).build();
        let head = media::tail(&pipeline, &sink, &self.shape)?;
        pipeline.add_many([source.upcast_ref(), &decode])?;
        source.link(&decode)?;
        media::link_video(&decode, &head);
        let bus = pipeline.bus().context("the pipeline has no bus")?;
        let running = Running { source, sink, bus, count: 0, _pipeline: Stopped(pipeline.clone()) };
        pipeline.set_state(gst::State::Playing).context("GStreamer didn't start reading the camera's frames")?;
        Ok(running)
    }

    /// What: the picture of a frame. Why it waits for this one alone: the frame's time tells its picture from one that
    /// comes late. [Claude Opus 5.6, 2026-12-24]
    fn develop(&self, buffer: &gst::Buffer) -> Result<Option<Image>> {
        let mut slot = self.running.lock().unwrap();
        let mut running = match slot.take() {
            Some(running) => running,
            None => self.start()?,
        };
        let pts = gst::ClockTime::from_mseconds(running.count);
        running.count += 1;
        let mut buffer = buffer.clone();
        {
            let buffer = buffer.make_mut();
            buffer.set_pts(pts);
            buffer.set_dts(None);
            buffer.set_duration(None);
        }
        running.source.push_buffer(buffer).map_err(|e| anyhow!("GStreamer took no more of the camera's frames ({e})"))?;
        let since = Instant::now();
        let mut image = None;
        while image.is_none() && since.elapsed() < DEVELOPING {
            if let Some(sample) = running.sink.try_pull_sample(gst::ClockTime::from_mseconds(50)) {
                if sample.buffer().and_then(|buffer| buffer.pts()).is_none_or(|at| at >= pts) {
                    let (data, width, height) = media::pixels(&sample)?;
                    image = Some(Image { data, width, height, t: 0.0 });
                }
            } else if let Some(error) = media::bus_error(&running.bus) {
                bail!("The camera sent a picture that can't be read. Start again, or use another camera. ({error})");
            }
        }
        *slot = Some(running);
        Ok(image)
    }

    /// What: `sample` as a shot. Why a copy: the camera has a few buffers only, and stops when none comes back.
    /// Why sometimes a picture at once: a small part of a large frame takes less than the frame. [Claude Opus 5.6, 2026-12-24]
    pub(crate) fn shot(self: &Arc<Self>, sample: &gst::Sample, t: f64) -> Result<Option<Shot>> {
        let buffer = sample.buffer().context("a sample without a buffer")?;
        let sent = |buffer| Shot::Sent(Sent { buffer, developer: self.clone(), t });
        let (width, height) = self.shape.out.or(self.shape.frame).unwrap_or((u32::MAX, 1));
        if buffer.size() as u64 >= u64::from(width) * u64::from(height) * 4 {
            return Ok(sent(buffer.to_owned()).image()?.map(Shot::from));
        }
        Ok(Some(sent(buffer.copy_deep().map_err(|_| anyhow!("no memory for a frame"))?)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What: the frames of `source` twice, from one run: as `Shot`s, and as the pictures of a pipeline that decodes at once
    fn both(source: &str, shape: &Shape) -> (Vec<Shot>, Vec<Image>) {
        media::init().unwrap();
        let pipeline = gst::Pipeline::new();
        let source: gst::Element = gst::parse::bin_from_description(&format!("{source} ! identity"), true).unwrap().upcast();
        let part = |name| gst::ElementFactory::make(name).build().unwrap();
        let (tee, queues, decode) = (part("tee"), [part("queue"), part("queue")], part("decodebin"));
        let (raw, read) = (gst_app::AppSink::builder().sync(false).build(), gst_app::AppSink::builder().sync(false).build());
        let head = media::tail(&pipeline, &read, shape).unwrap();
        pipeline.add_many([&source, &tee, &queues[0], &queues[1], raw.upcast_ref(), &decode]).unwrap();
        source.link(&tee).unwrap();
        gst::Element::link_many([&tee, &queues[0], raw.upcast_ref()]).unwrap();
        gst::Element::link_many([&tee, &queues[1], &decode]).unwrap();
        media::link_video(&decode, &head);
        let stopped = Stopped(pipeline.clone());
        pipeline.set_state(gst::State::Playing).unwrap();
        let mut developer = None;
        let mut shots = Vec::new();
        while let Ok(sample) = raw.pull_sample() {
            let developer = developer.get_or_insert_with(|| Arc::new(Developer::new(sample.caps_owned().unwrap(), shape.clone())));
            shots.push(developer.shot(&sample, 0.0).unwrap().unwrap());
        }
        let mut images = Vec::new();
        while let Ok(sample) = read.pull_sample() {
            let (data, width, height) = media::pixels(&sample).unwrap();
            images.push(Image { data, width, height, t: 0.0 });
        }
        drop(stopped);
        (shots, images)
    }

    /// Breaks if one byte of a picture made later differs from the picture made at once, for any way a camera sends its frames,
    /// for a part or another size of it, or after its bytes were in a file. 322 wide: rows padded to four bytes.
    /// [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn a_picture_made_later_is_the_same_to_the_byte() {
        let shapes = [
            Shape::default(),
            Shape { frame: Some((320, 240)), out: Some((320, 240)), ..Shape::default() },
            Shape { frame: Some((322, 242)), crop: Some((200, 160, 41, 21)), out: Some((200, 160)), ..Shape::default() },
        ];
        for (i, pixels) in ["NV12", "YUY2", "UYVY", "I420", "NV21", "BGRx", "JPEG"].iter().enumerate() {
            for (j, shape) in shapes.iter().enumerate() {
                let raw = if *pixels == "JPEG" { "I420" } else { pixels };
                // A moving ball on noise-like colours: no two frames are the same
                let pattern = ["smpte", "ball", "zone-plate kx2=20 ky2=20 kt=3"][(i + j) % 3];
                let mut source =
                    format!("videotestsrc num-buffers=6 pattern={pattern} ! video/x-raw,format={raw},width=322,height=242,framerate=30/1");
                if *pixels == "JPEG" {
                    source.push_str(" ! jpegenc");
                }
                let (shots, images) = both(&source, shape);
                assert_eq!((shots.len(), images.len()), (6, 6), "{pixels}");
                for (k, (shot, image)) in shots.into_iter().zip(&images).enumerate() {
                    let (rest, bytes) = shot.apart().unwrap();
                    let from_file = rest.whole(bytes).unwrap().image().unwrap().expect("a picture");
                    let kept = shot.image().unwrap().expect("a picture");
                    assert!(kept == *image, "{pixels}, shape {j}, frame {k}");
                    assert!(from_file == *image, "{pixels}, shape {j}, frame {k}, from a file");
                }
            }
        }
    }

    /// Breaks if the rows of a camera that pads them (it says so beside its bytes) are read askew, from memory or a file.
    /// [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn padded_rows_are_read_as_the_camera_says() {
        let (width, height, padded) = (320, 240, 384);
        let source = "videotestsrc num-buffers=1 ! video/x-raw,format=NV12,width=320,height=240,framerate=30/1";
        let (shots, images) = both(source, &Shape::default());
        let Shot::Sent(sent) = &shots[0] else { panic!("NV12 is smaller than its picture") };
        let bytes = sent.buffer.map_readable().unwrap();
        let wide: Vec<u8> = bytes.chunks(width).flat_map(|row| row.iter().copied().chain(vec![9; padded - width])).collect();
        let mut buffer = gst::Buffer::from_mut_slice(wide);
        let (format, no_flags) = (gst_video::VideoFormat::Nv12, gst_video::VideoFrameFlags::empty());
        let (offsets, strides) = ([0, padded * height], [padded as i32; 2]);
        gst_video::VideoMeta::add_full(buffer.get_mut().unwrap(), no_flags, format, width as u32, height as u32, &offsets, &strides)
            .unwrap();
        let shot = Shot::Sent(Sent { buffer, ..sent.clone() });
        let (rest, bytes) = shot.apart().unwrap();
        assert!(rest.whole(bytes).unwrap().image().unwrap().unwrap() == images[0], "from a file");
        assert!(shot.image().unwrap().unwrap() == images[0]);
    }

    /// Breaks if a frame is kept as sent although its picture is smaller. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn the_smaller_of_the_two_is_kept() {
        let source = "videotestsrc num-buffers=1 ! video/x-raw,format=NV12,width=320,height=240,framerate=30/1";
        let part = |side| Shape { frame: Some((320, 240)), crop: Some((side, side, 0, 0)), out: Some((side, side)), ..Shape::default() };
        assert!(matches!(both(source, &part(100)).0[0], Shot::Read(_)));
        assert!(matches!(both(source, &part(240)).0[0], Shot::Sent(_)));
        assert_eq!(both(source, &part(240)).0[0].size(), 320 * 240 * 3 / 2);
    }

    /// Breaks if a broken frame stops the camera, or shifts the pictures of those after it. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn a_broken_frame_is_left_out() {
        let source = "videotestsrc num-buffers=3 pattern=ball ! video/x-raw,width=320,height=240,framerate=30/1 ! jpegenc";
        let (shots, images) = both(source, &Shape::default());
        let Shot::Sent(first) = &shots[0] else { panic!("a JPEG is smaller than its picture") };
        let broken = Shot::Sent(Sent { buffer: gst::Buffer::from_slice([0u8; 64]), ..first.clone() });
        assert!(shots[0].clone().image().unwrap().unwrap() == images[0]);
        assert!(broken.image().unwrap().is_none());
        assert!(shots[1].clone().image().unwrap().unwrap() == images[1]);
    }
}
