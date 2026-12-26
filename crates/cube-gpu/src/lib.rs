//! The graphics card for sums, through wgpu: one code path on every system.
//!
//! Why a crate: the search for the fewest turns and the one for a video's moves need the same three things. A device of their
//! own, so that one that fails does not take the window with it; whatever goes wrong told as an error, never as an answer; and
//! the processors from then on. [Claude Opus 5.6, 2026-12-25]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{TryRecvError, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub use wgpu;
use wgpu::BufferUsages as Use;
use wgpu::util::DeviceExt;

/// A job that takes this long will not end
const STUCK: Duration = Duration::from_secs(20);

/// Set by tests: a program that stands in for a graphics card is taken as well
static STAND_IN: AtomicBool = AtomicBool::new(false);

/// What: takes a program that stands in for a graphics card from now on. Why: the computers that run the tests have nothing
/// else, and it goes through the same code. For tests only: it is slower than the processors it runs on.
/// [Claude Opus 5.6, 2026-12-25]
pub fn take_a_stand_in() {
    STAND_IN.store(true, Ordering::Relaxed);
}

/// A graphics card opened for sums
pub struct Card {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// What wgpu said went wrong
    broken: Arc<Mutex<Option<String>>>,
}

/// What: the ways to a card, Vulkan and Metal. Why not DirectX, seen in the tests on Windows: wgpu can't translate the compare-and-swap
/// of one shader for it ("HLSL: Unimplemented"), and preparing the other took more than 17 minutes. Windows' drivers for NVIDIA,
/// AMD and Intel bring Vulkan too; where there is none the processors do the work. [Claude Opus 5.6, 2026-12-26]
const WAYS: wgpu::Backends = wgpu::Backends::PRIMARY.difference(wgpu::Backends::DX12);

/// What `Card::open` says when there is no card at all
pub const NONE: &str = "there is none to use";

impl Card {
    /// What: the graphics card, able to hold buffers of `largest` bytes, eight of them in a shader. Why not OpenGL: without a
    /// driver behind it trying it can end the program, and what draws with OpenGL alone is too old to be faster.
    pub fn open(largest: u64) -> Result<Card, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: WAYS, ..Default::default() });
        let wish = wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() };
        let adapter = pollster::block_on(instance.request_adapter(&wish)).map_err(|e| format!("{NONE}: {e}"))?;
        if adapter.get_info().device_type == wgpu::DeviceType::Cpu && !STAND_IN.load(Ordering::Relaxed) {
            return Err(format!("{NONE}, only a program that stands in for one"));
        }
        if !fits(&adapter.limits(), largest) {
            return Err("its memory is too small".into());
        }
        let asked = wgpu::DeviceDescriptor { required_limits: adapter.limits(), ..Default::default() };
        let (device, queue) = pollster::block_on(adapter.request_device(&asked)).map_err(|e| e.to_string())?;
        let broken: Arc<Mutex<Option<String>>> = Arc::default();
        let (first, lost) = (broken.clone(), broken.clone());
        device.on_uncaptured_error(Box::new(move |e: wgpu::Error| {
            first.lock().unwrap().get_or_insert(e.to_string());
        }));
        device.set_device_lost_callback(move |_, why| {
            lost.lock().unwrap().get_or_insert(format!("it was lost: {why}"));
        });
        Ok(Card { device, queue, broken })
    }

    /// What wgpu said went wrong, if anything did
    pub fn sound(&self) -> Result<(), String> {
        self.broken.lock().unwrap().clone().map_or(Ok(()), Err)
    }

    /// A buffer the shader only reads, with this in it
    pub fn filled(&self, contents: &[u8]) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage: Use::STORAGE })
    }

    /// A buffer of zeros
    pub fn empty(&self, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false })
    }

    /// What: one job, whose last step copies its answer into `back`; `read` is given the first `size` bytes of it. None: `stop`
    /// was set, and the job is left to itself. Why it looks and sleeps (`nap`) instead of waiting: a card that hangs would hold
    /// the thread for ever, and wgpu's own wait sleeps for a millisecond at a time. [Claude Opus 5.6, 2026-12-25]
    pub fn job<T>(
        &self,
        encoder: wgpu::CommandEncoder,
        (back, size): (&wgpu::Buffer, u64),
        nap: Duration,
        stop: &AtomicBool,
        read: impl FnOnce(&[u8]) -> T,
    ) -> Result<Option<T>, String> {
        self.queue.submit([encoder.finish()]);
        let (to, done) = channel();
        back.slice(..size).map_async(wgpu::MapMode::Read, move |mapped| drop(to.send(mapped)));
        let since = Instant::now();
        loop {
            self.device.poll(wgpu::PollType::Poll).map_err(|e| e.to_string())?;
            self.sound()?;
            match done.try_recv() {
                Ok(Ok(())) => break,
                Ok(Err(e)) => return Err(e.to_string()),
                Err(TryRecvError::Disconnected) => return Err("a job was dropped".into()),
                Err(TryRecvError::Empty) => {}
            }
            if stop.load(Ordering::Relaxed) {
                return Ok(None);
            }
            if since.elapsed() > STUCK {
                return Err(format!("a job didn't end within {} s", STUCK.as_secs()));
            }
            std::thread::sleep(nap);
        }
        let answer = read(&back.slice(..size).get_mapped_range());
        back.unmap();
        Ok(Some(answer))
    }
}

/// Whether a card with these limits takes buffers of this size, eight of them in a shader. [Claude Opus 5.6, 2026-12-25]
fn fits(limits: &wgpu::Limits, largest: u64) -> bool {
    u64::from(limits.max_storage_buffer_binding_size) >= largest
        && limits.max_buffer_size >= largest
        && limits.max_storage_buffers_per_shader_stage >= 8
}

/// What a crate keeps on the graphics card for the whole run
pub enum Kept<T> {
    NotTried,
    Open(Arc<T>),
    /// There is none to use, or it failed: not tried again
    Without,
}

impl<T: Send + Sync + 'static> Kept<T> {
    /// What: what `open` made at the first call, kept. None: the processors have to do it; `for_what` says of what, once.
    /// [Claude Opus 5.6, 2026-12-25]
    pub fn get(kept: &Mutex<Kept<T>>, for_what: &str, open: impl FnOnce() -> Result<T, String> + Send + 'static) -> Option<Arc<T>> {
        let mut kept = kept.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Kept::NotTried = *kept {
            *kept = match within(STUCK, open) {
                Ok(opened) => Kept::Open(Arc::new(opened)),
                Err(why) => {
                    eprintln!("note: {for_what} without the graphics card. ({why})");
                    Kept::Without
                }
            };
        }
        match &*kept {
            Kept::Open(opened) => Some(opened.clone()),
            _ => None,
        }
    }

    /// It failed: not used for the rest of this run. [Claude Opus 5.6, 2026-12-25]
    pub fn give_up(kept: &Mutex<Kept<T>>) {
        *kept.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = Kept::Without;
    }
}

/// What: `work` in a thread of its own, given up after `limit`. Why: a driver that prepares a shader for minutes can't be stopped, and who
/// asked would wait as long. The thread is left to itself. [Claude Opus 5.6, 2026-12-26]
fn within<T: Send + 'static>(limit: Duration, work: impl FnOnce() -> Result<T, String> + Send + 'static) -> Result<T, String> {
    let (to, done) = channel();
    std::thread::spawn(move || drop(to.send(guarded(work))));
    done.recv_timeout(limit).unwrap_or_else(|_| Err(format!("it wasn't ready after {} seconds", limit.as_secs())))
}

/// What: `work`, a panic in it told as an error. Why: a fault in a driver would end the thread that asked, and the window would
/// wait for it for ever. [Claude Opus 5.6, 2026-12-25]
pub fn guarded<T>(work: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|_| Err("its driver failed".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Breaks if a card too small for what it is to hold is used. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn a_card_too_small_is_not_used() {
        let enough = wgpu::Limits::default();
        assert!(fits(&enough, 71 << 20));
        assert!(!fits(&wgpu::Limits { max_storage_buffer_binding_size: 64 << 20, ..enough.clone() }, 71 << 20));
        assert!(!fits(&wgpu::Limits { max_buffer_size: 64 << 20, ..enough.clone() }, 71 << 20));
        assert!(!fits(&wgpu::Limits { max_storage_buffers_per_shader_stage: 4, ..enough }, 71 << 20));
    }

    /// Breaks if a driver that never comes back holds the program, or a quick one is not waited for. [Claude Opus 5.6, 2026-12-26]
    #[test]
    fn a_driver_that_hangs_is_given_up() {
        let since = Instant::now();
        let hangs = || {
            std::thread::sleep(Duration::from_secs(60));
            Ok(1)
        };
        assert!(within(Duration::from_millis(50), hangs).unwrap_err().contains("wasn't ready"));
        assert!(since.elapsed() < Duration::from_secs(20));
        assert_eq!(within(Duration::from_secs(20), || Ok(1)), Ok(1));
        assert!(within::<i32>(Duration::from_secs(20), || panic!("a driver's fault")).is_err());
    }

    /// Breaks if what failed, by an error or a panic, is tried again, or what works is opened twice. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn what_failed_is_left_and_what_works_is_kept() {
        let kept = Mutex::new(Kept::NotTried);
        assert_eq!(Kept::get(&kept, "tests run", || Ok(1)).as_deref(), Some(&1));
        assert_eq!(Kept::get(&kept, "tests run", || panic!("opened twice")).as_deref(), Some(&1));
        Kept::give_up(&kept);
        assert!(Kept::get(&kept, "tests run", || Ok(2)).is_none());
        let kept: Mutex<Kept<i32>> = Mutex::new(Kept::NotTried);
        assert!(Kept::get(&kept, "tests run", || panic!("a driver's fault")).is_none());
        assert!(Kept::get(&kept, "tests run", || Ok(2)).is_none());
    }
}
