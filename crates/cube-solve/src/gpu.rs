//! The exhaustive search of one length on the graphics card, thousands of beginnings at a time (`search.wgsl`).
//!
//! Why: on an M2 Max a hard cube's 18 turns are ruled out in 42 s against 192 s on all its processors. Why a device of its own
//! and not the window's: one that fails or is lost must not take the window with it. Whatever goes wrong here is an error, never
//! "there is none": the processors then search the length anew. [Claude Opus 5.6, 2026-12-25]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{TryRecvError, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use wgpu::BufferUsages as Use;
use wgpu::util::DeviceExt;

use crate::fewest::{Along, after, along, seen_along, short};
use crate::pieces::{ORDERS, Pieces, follows, rank, turns, turns_seen, unrank};
use crate::quick::{Turned, Way};
use crate::table::Table;

/// Searches side by side. Of 16, 32, 64 and 262 thousand this was the fastest on an M2 Max
const LANES: u32 = 32768;
/// Lanes of one workgroup, as in the shader
const GROUP: u32 = 64;
/// The most turns a lane adds to a beginning, `DEEPEST` of the shader
const DEEPEST: usize = 16;
/// The bytes of a lane, `Lane` of the shader
const LANE: u64 = 4 * (2 + 4 + 16 * 3);
/// Turns of a beginning: half a million beginnings keep every lane at work nearly to the end
const BEGIN: usize = 5;
/// Room for the solutions of one job that are still to be checked, and the numbers of one
const ROOM: usize = 1 << 14;
const NUMBERS: usize = 5;
/// The numbers before them, `Shared` of the shader
const SHARED: usize = 4;
/// How long a job should take, ms: while a window is drawn or a camera read with the same card, and else. Why so short: the
/// card does one thing after another, and a screen shows a picture every 16 ms, some every 8
const GENTLE: f64 = 6.0;
const ALONE: f64 = 40.0;
/// Steps of a lane in the first job, and the fewest and most in any
const FIRST: f64 = 400.0;
const STEPS: [f64; 2] = [50.0, 50_000.0];
/// A job that takes this long will not end
const STUCK: Duration = Duration::from_secs(20);

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    tables: [wgpu::Buffer; 4],
    /// What each turn makes of the corners' order
    corners: Vec<[u16; 18]>,
    /// What wgpu said went wrong
    broken: Arc<Mutex<Option<String>>>,
}

/// The graphics card of this run
enum Kept {
    NotTried,
    Open(Arc<Gpu>),
    /// There is none to use, or it failed: not tried again
    Without,
}

static KEPT: Mutex<Kept> = Mutex::new(Kept::NotTried);

/// What: the graphics card, opened at the first call and kept. None: the processors have to do it. Why a panic is caught: a
/// driver's fault would end the thread that searches, and the window wait for it for ever. [Claude Opus 5.6, 2026-12-25]
pub fn get(table: &Table) -> Option<Arc<Gpu>> {
    let mut kept = KEPT.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Kept::NotTried = *kept {
        let opened = std::panic::catch_unwind(|| Gpu::open(table, false)).unwrap_or_else(|_| Err("its driver failed".into()));
        *kept = match opened {
            Ok(gpu) => Kept::Open(Arc::new(gpu)),
            Err(why) => {
                eprintln!("note: the fewest moves are looked for without the graphics card. ({why})");
                Kept::Without
            }
        };
    }
    match &*kept {
        Kept::Open(gpu) => Some(gpu.clone()),
        _ => None,
    }
}

/// It failed: the processors search for the rest of this run. [Claude Opus 5.6, 2026-12-25]
pub fn give_up() {
    *KEPT.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = Kept::Without;
}

/// Whether a card with these limits takes buffers of these sizes. [Claude Opus 5.6, 2026-12-25]
fn fits(limits: &wgpu::Limits, largest: u64) -> bool {
    u64::from(limits.max_storage_buffer_binding_size) >= largest
        && limits.max_buffer_size >= largest
        && limits.max_storage_buffers_per_shader_stage >= 8
}

/// Coordinates along one axis in one number, as the shader takes them: twist, flip and slice in 12, 11 and 9 bits
fn packed(at: &Along) -> u32 {
    u32::from(at[0]) | u32::from(at[1]) << 12 | u32::from(at[2]) << 23
}

/// A beginning: its turns, and the cube after them
struct Beginning {
    turns: [u8; BEGIN],
    cube: [u32; 4],
}

/// Grows every beginning that may still end in time
struct Grow<'a> {
    table: &'a Table,
    corners: &'a [[u16; 18]],
    seen: [&'static [u8; 18]; 3],
    turns: [u8; BEGIN],
    all: Vec<Beginning>,
}

impl Grow<'_> {
    /// `made` turns are made, `more` are to come in the beginning, `left` in all. [Claude Opus 5.6, 2026-12-25]
    fn on(&mut self, at: &[Along; 3], corners: u16, [made, more, left]: [usize; 3]) {
        let last = made.checked_sub(1).map(|before| self.turns[before]);
        if more == 0 {
            let [x, y, z] = at.each_ref().map(packed);
            self.all.push(Beginning { turns: self.turns, cube: [x, y, z, u32::from(last.unwrap_or(18)) | u32::from(corners) << 8] });
            return;
        }
        for m in (0..18u8).filter(|m| follows(last, *m)) {
            let next = after(Turned::get(), &self.seen, at, m);
            if short(self.table, &next, (left - 1) as u8) == 0 {
                self.turns[made] = m;
                self.on(&next, self.corners[corners as usize][m as usize], [made + 1, more - 1, left - 1]);
            }
        }
    }
}

/// What a job came back with: how many beginnings are ended by now, and a solution if it found one
struct Answer {
    ended: u32,
    solution: Option<Vec<u8>>,
}

/// One search of one cube for one length: its buffers
struct Work {
    ask: wgpu::Buffer,
    shared: wgpu::Buffer,
    found: wgpu::Buffer,
    back: wgpu::Buffer,
    group: wgpu::BindGroup,
}

impl Gpu {
    /// What: the graphics card with the tables on it, tried on a small cube. `software`: a card that is a program is taken too
    /// (a test's; it is slower than the processors it runs on). Why not OpenGL: without a driver behind it trying it can end the
    /// program, and what draws with OpenGL alone is too old to be faster. [Claude Opus 5.6, 2026-12-25]
    fn open(table: &Table, software: bool) -> Result<Gpu, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::PRIMARY, ..Default::default() });
        let wish = wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() };
        let adapter = pollster::block_on(instance.request_adapter(&wish)).map_err(|e| format!("there is none to use: {e}"))?;
        if adapter.get_info().device_type == wgpu::DeviceType::Cpu && !software {
            return Err("there is none, only a program that stands in for one".into());
        }
        if !fits(&adapter.limits(), table.far.len() as u64 + 4) {
            return Err("it can't hold the solver's table".into());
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
        let shader = device.create_shader_module(wgpu::include_wgsl!("search.wgsl"));
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let corners: Vec<[u16; 18]> = (0..ORDERS)
            .map(|n| {
                let cube = Pieces { corners: unrank(n), ..Pieces::solved() };
                turns().map(|turn| rank(&cube.then(&turn).corners) as u16)
            })
            .collect();
        let mut far: Vec<u8> = table.far.iter().map(|byte| byte.load(Ordering::Relaxed)).collect();
        far.resize(far.len().next_multiple_of(4), u8::MAX);
        let twist: Vec<u32> = table.twist.iter().flatten().map(|&t| u32::from(t)).collect();
        let turned = Turned::get();
        let seen = [0, 16, 32].map(|way: usize| turns_seen()[way].map(u16::from));
        let each = turned.twist.iter().chain(&turned.flip).chain(&turned.slice).chain(&seen).chain(&corners);
        let turned: Vec<u32> = each.flatten().map(|&to| u32::from(to)).collect();
        let buffer =
            |contents: &[u8]| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage: Use::STORAGE });
        let words = |words: &[u32]| buffer(bytemuck::cast_slice(words));
        let tables = [buffer(&far), words(&table.class), words(&twist), words(&turned)];
        let gpu = Gpu { device, queue, pipeline, tables, corners, broken };
        gpu.tried(table)?;
        Ok(gpu)
    }

    /// What: a cube of seven turns must be solved in seven, and in no fewer. Why: a driver that counts wrong would have the
    /// program say "no shorter solution" of a cube that has one. [Claude Opus 5.6, 2026-12-25]
    fn tried(&self, table: &Table) -> Result<(), String> {
        let cube = [Pieces::solved().turned(&[3, 1, 11, 15, 9, 12, 7])];
        let found = |length| self.of_length(&cube, length, table, &AtomicBool::new(false), &|| false);
        match (found(6)?, found(7)?) {
            (None, Some(_)) => Ok(()),
            _ => Err("it counts wrong".into()),
        }
    }

    /// What wgpu said went wrong, if anything did
    fn sound(&self) -> Result<(), String> {
        self.broken.lock().unwrap().clone().map_or(Ok(()), Err)
    }

    /// What: a solution of exactly `length` turns of one of the cubes. None: every beginning was gone through to its end and there
    /// is none, or `stop` was set. [Claude Opus 5.6, 2026-12-25]
    pub fn of_length(
        &self,
        cubes: &[Pieces],
        length: usize,
        table: &Table,
        stop: &AtomicBool,
        gentle: &dyn Fn() -> bool,
    ) -> Result<Option<Way>, String> {
        let begin = BEGIN.min(length.saturating_sub(1));
        if begin == 0 || length - begin > DEEPEST {
            return Err(format!("{length} turns are not for it"));
        }
        let mut steps = FIRST;
        for (number, cube) in cubes.iter().enumerate() {
            let mut grow = Grow { table, corners: &self.corners, seen: seen_along(), turns: [0; BEGIN], all: Vec::new() };
            let at = along(cube);
            if short(table, &at, length as u8) == 0 {
                grow.on(&at, rank(&cube.corners) as u16, [0, begin, length]);
            }
            if stop.load(Ordering::Relaxed) {
                return Ok(None);
            }
            let all = grow.all;
            let there = |way: &[u32]| {
                let more = bytemuck::cast_slice::<u32, u8>(&way[1..]);
                let turns = [&all.get(way[0] as usize)?.turns[..begin], more.get(..length - begin)?].concat();
                // Thousands are done along all axes with their corners right and not solved
                (cube.turned(&turns) == Pieces::solved()).then_some(turns)
            };
            // A lost card panics where a buffer is filled
            self.sound()?;
            if !all.is_empty()
                && let Some(turns) = self.search(&all, length - begin, &mut steps, (stop, gentle), &there)?
            {
                return Ok(Some(Way { cube: number, turns }));
            }
            if stop.load(Ordering::Relaxed) {
                return Ok(None);
            }
        }
        Ok(None)
    }

    /// Job after job until a solution is there, every beginning is ended, or `stop` is set. [Claude Opus 5.6, 2026-12-25]
    fn search(
        &self,
        all: &[Beginning],
        left: usize,
        steps: &mut f64,
        (stop, gentle): (&AtomicBool, &dyn Fn() -> bool),
        there: &dyn Fn(&[u32]) -> Option<Vec<u8>>,
    ) -> Result<Option<Vec<u8>>, String> {
        let work = self.work(all);
        loop {
            let since = Instant::now();
            self.queue.write_buffer(&work.ask, 0, bytemuck::cast_slice(&[all.len() as u32, left as u32, *steps as u32, LANES]));
            let Some(answer) = self.job(&work, stop, there)? else { return Ok(None) };
            if answer.solution.is_some() || answer.ended as usize == all.len() {
                return Ok(answer.solution);
            }
            // The next one longer or shorter, by half or double at most: one that had to wait for a window says little
            let took = since.elapsed().as_secs_f64() * 1000.0;
            let wanted = if gentle() { GENTLE } else { ALONE };
            *steps = (*steps * (wanted / took).clamp(0.5, 2.0)).clamp(STEPS[0], STEPS[1]);
        }
    }

    fn work(&self, all: &[Beginning]) -> Work {
        let cubes: Vec<[u32; 4]> = all.iter().map(|begin| begin.cube).collect();
        let made = wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&cubes), usage: Use::STORAGE };
        let begin = self.device.create_buffer_init(&made);
        let empty =
            |size, usage| self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        let ask = empty(16, Use::UNIFORM | Use::COPY_DST);
        // wgpu gives buffers full of zeros: no lane has a beginning yet
        let lanes = empty(LANE * u64::from(LANES), Use::STORAGE);
        let shared = empty(SHARED as u64 * 4, Use::STORAGE | Use::COPY_SRC | Use::COPY_DST);
        let found = empty((ROOM * NUMBERS) as u64 * 4, Use::STORAGE | Use::COPY_SRC);
        let back = empty((SHARED + ROOM * NUMBERS) as u64 * 4, Use::MAP_READ | Use::COPY_DST);
        let buffers = std::iter::once(&ask).chain(&self.tables).chain([&begin, &lanes, &shared, &found]);
        let entries: Vec<_> = buffers
            .enumerate()
            .map(|(i, buffer)| wgpu::BindGroupEntry { binding: i as u32, resource: buffer.as_entire_binding() })
            .collect();
        let layout = self.pipeline.get_bind_group_layout(0);
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &entries });
        Work { ask, shared, found, back, group }
    }

    /// What: one job. None: `stop` was set, and the job is left to itself. Why it looks and sleeps instead of waiting: a card that hangs would hold the thread for ever.
    /// [Claude Opus 5.6, 2026-12-25]
    fn job(&self, work: &Work, stop: &AtomicBool, there: &dyn Fn(&[u32]) -> Option<Vec<u8>>) -> Result<Option<Answer>, String> {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        // The room for solutions is free again
        encoder.clear_buffer(&work.shared, 8, Some(4));
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &work.group, &[]);
            pass.dispatch_workgroups(LANES.div_ceil(GROUP), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&work.shared, 0, &work.back, 0, SHARED as u64 * 4);
        encoder.copy_buffer_to_buffer(&work.found, 0, &work.back, SHARED as u64 * 4, (ROOM * NUMBERS) as u64 * 4);
        self.queue.submit([encoder.finish()]);
        let (to, done) = channel();
        work.back.slice(..).map_async(wgpu::MapMode::Read, move |mapped| drop(to.send(mapped)));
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
            std::thread::sleep(Duration::from_micros(200));
        }
        let answer = {
            let mapped = work.back.slice(..).get_mapped_range();
            let numbers: &[u32] = bytemuck::cast_slice(&mapped);
            let found = (numbers[2] as usize).min(ROOM);
            Answer { ended: numbers[1], solution: numbers[SHARED..].chunks(NUMBERS).take(found).find_map(there) }
        };
        work.back.unmap();
        Ok(Some(answer))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use cube_core::Cube;

    /// What: the graphics card, or a program that stands in for one, as on the computers that run the tests. None, and a line
    /// that says so: there is neither. [Claude Opus 5.6, 2026-12-25]
    pub(crate) fn card(table: &Table) -> Option<Arc<Gpu>> {
        match Gpu::open(table, true) {
            Ok(gpu) => Some(Arc::new(gpu)),
            Err(why) if why.starts_with("there is none to use") => {
                eprintln!("SKIPPED: no graphics card here, the search on it is not tried ({why})");
                None
            }
            // One that is there and fails is a failure, not a reason to skip
            Err(why) => panic!("{why}"),
        }
    }

    fn table() -> Arc<Table> {
        Table::get(&AtomicBool::new(false), 4).unwrap()
    }

    fn cube(alg: &str) -> Pieces {
        Pieces::of(Cube::solved().apply(alg).stickers()).unwrap()
    }

    /// Breaks if the shader is not one that every system takes. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn the_shader_is_valid() {
        let module = naga::front::wgsl::parse_str(include_str!("search.wgsl")).expect("the shader parses");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .expect("the shader is valid");
    }

    /// Breaks if a card too small for the table is used. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn a_card_too_small_is_not_used() {
        let enough = wgpu::Limits::default();
        assert!(fits(&enough, 71 << 20));
        assert!(!fits(&wgpu::Limits { max_storage_buffer_binding_size: 64 << 20, ..enough.clone() }, 71 << 20));
        assert!(!fits(&wgpu::Limits { max_buffer_size: 64 << 20, ..enough.clone() }, 71 << 20));
        assert!(!fits(&wgpu::Limits { max_storage_buffers_per_shader_stage: 4, ..enough }, 71 << 20));
    }

    /// Breaks if a solution is missed or made up, with short jobs and long ones, with several cubes, or where a job finds more
    /// than there is room for (the third cube: thousands of near ones). [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn it_finds_what_there_is_and_nothing_else() {
        let table = table();
        let Some(gpu) = card(&table) else { return };
        let never = AtomicBool::new(false);
        // The fewest turns of each are known: `known_cubes_take_their_known_number_of_turns`
        for (alg, fewest) in [("R U R' U'", 4), ("R U2 D' B D' L F2", 7), ("U D' R L' F B' U D'", 8), ("U2 D2 F2 B2 L2 R2", 6)] {
            let cubes = [cube(alg)];
            for length in 2..=fewest {
                let gentle = || length % 2 == 0;
                let way = gpu.of_length(&cubes, length, &table, &never, &gentle).unwrap();
                assert_eq!(way.is_some(), length == fewest, "{alg}, {length} turns");
                if let Some(way) = way {
                    assert_eq!((way.turns.len(), cubes[0].turned(&way.turns)), (length, Pieces::solved()), "{alg}");
                }
            }
        }
        let cubes = [cube("U D' R L' F B' U D'"), cube("R U2 D' B D' L F2")];
        assert_eq!(gpu.of_length(&cubes, 7, &table, &never, &|| true).unwrap().unwrap().cube, 1);
        // Lengths it has no room for, or no beginning, are told and not passed over
        assert!(gpu.of_length(&cubes, 1, &table, &never, &|| false).is_err());
        assert!(gpu.of_length(&cubes, BEGIN + DEEPEST + 1, &table, &never, &|| false).is_err());
    }

    /// Breaks if a card that failed is tried again for the next cube. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn a_card_that_failed_is_left() {
        let table = table();
        let first = get(&table);
        assert_eq!(first.is_some(), get(&table).is_some());
        give_up();
        assert!(get(&table).is_none());
    }

    /// Breaks if a search asked to stop goes on: the next cube would wait for it. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn it_stops_when_asked() {
        let table = table();
        let Some(gpu) = card(&table) else { return };
        let far = [cube("U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2 D")];
        let (stop, jobs, asked) = (AtomicBool::new(false), std::cell::Cell::new(0), std::cell::Cell::new(Instant::now()));
        // 19 turns: minutes of work. Asked for after the third job
        let gentle = || {
            jobs.set(jobs.get() + 1);
            if jobs.get() == 3 {
                asked.set(Instant::now());
                stop.store(true, Ordering::Relaxed);
            }
            true
        };
        assert_eq!(gpu.of_length(&far, 19, &table, &stop, &gentle), Ok(None));
        assert_eq!(jobs.get(), 3);
        println!("stopped after {:?}", asked.get().elapsed());
        assert!(asked.get().elapsed() < Duration::from_secs(1), "{:?}", asked.get().elapsed());
    }

    impl Gpu {
        /// The card is gone from now on, as when a driver is started anew
        pub(crate) fn lose(&self) {
            self.device.destroy();
        }
    }
}
