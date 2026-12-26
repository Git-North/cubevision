//! The candidates of a reading gone through on the graphics card (`pass.wgsl`): hashed, looked up and scored, some hundred
//! thousand at a time.
//!
//! Why the result is that of the processors to the last bit though a graphics card has no 64-bit numbers: it only leaves out
//! what surely cannot enter the beam. What comes near is scored again by a processor, in the candidates' order. Measured on an
//! M2 Max: 144 searches in 28 s against 79 s, a video's with 4 to 7 J against 10 to 20. [Claude Opus 5.6, 2026-12-25]

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cube_gpu::wgpu::{self, BufferUsages as Use};
use cube_gpu::{Card, Kept};

use super::DecodeOptions;
use super::pass::{Beam, Judge, Judged, Piece};
use super::sequences::{Sequences, zobrist_table};

/// Candidates of one workgroup, as in the shader: some sequences of one state
const GROUP: usize = 64;
/// The most faces of a reading, as in the shader
const FACES: usize = 6;
/// Of three sets of sizes tried, those that took the least time on an M2 Max
const ROUNDS: [usize; 3] = [4096, 131_072, 524_288];
/// The most candidates of one piece past the end of a round
const PAST: usize = 1024 + GROUP;
/// How often a job is asked whether it is done. Most take less than a millisecond
const NAP: Duration = Duration::from_micros(20);
/// The bytes of a number, of a sequence's sources, of what comes before the candidates handed back, and of one of those
const WORD: usize = 4;
const SOURCES: usize = 56;
const HEAD: usize = 16;
const ONE: usize = 16;

/// The graphics card with the shader on it
pub struct Gpu {
    card: Card,
    /// One after the other: hashes, which were met before, scores
    pipelines: [wgpu::ComputePipeline; 3],
    layout: wgpu::BindGroupLayout,
    terms: wgpu::Buffer,
}

static KEPT: Mutex<Kept<Gpu>> = Mutex::new(Kept::NotTried);

/// The graphics card, opened at the first call and kept. None: the processors have to do it. [Claude Opus 5.6, 2026-12-25]
pub fn get() -> Option<Arc<Gpu>> {
    Kept::get(&KEPT, "a video's moves are looked for", Gpu::open)
}

/// It failed: the processors do it for the rest of this run. [Claude Opus 5.6, 2026-12-25]
pub fn give_up() {
    Kept::give_up(&KEPT);
}

impl Gpu {
    fn open() -> Result<Gpu, String> {
        let options = DecodeOptions::default();
        let card =
            Card::open(sizes(&options, |len| super::sequences::sequences(len, options.slices).moves.len()).largest(), cube_gpu::SWAPPING)?;
        let shader = card.device.create_shader_module(wgpu::include_wgsl!("pass.wgsl"));
        let entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if binding == 0 {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage { read_only: binding < 6 }
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        // Written out, as the three share it and none uses all of it
        let entries: Vec<_> = (0..9).map(entry).collect();
        let layout = card.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries });
        let whole = wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&layout], push_constant_ranges: &[] };
        let whole = card.device.create_pipeline_layout(&whole);
        let pipelines = ["hash", "meet", "score"].map(|name| {
            card.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&whole),
                module: &shader,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        // The two halves of a term added up apart: neither sum of 54 passes 32 bits
        let terms: Vec<[u32; 2]> = zobrist_table().iter().map(|&z| [(z & 0xff_ffff) as u32, (z >> 24) as u32]).collect();
        let terms = card.filled(bytemuck::cast_slice(&terms));
        card.sound()?;
        Ok(Gpu { card, pipelines, layout, terms })
    }
}

/// How many candidates there is room for: in a reading, and in a round
struct Sizes {
    reading: usize,
    round: usize,
}

impl Sizes {
    /// The slots of the table of hashes met: a power of two, at most two thirds full
    fn slots(&self) -> usize {
        (self.reading * 3 / 2).next_power_of_two()
    }

    /// The bytes of the largest buffer
    fn largest(&self) -> u64 {
        (self.reading * 2 * WORD).max(self.slots() * WORD).max(HEAD + self.round * ONE) as u64
    }
}

/// `count`: how many sequences there are of each length
fn sizes(o: &DecodeOptions, count: impl Fn(usize) -> usize) -> Sizes {
    let of = |len: usize| count(len).next_multiple_of(GROUP);
    let reading = o.beam * (of(0) + of(1) + of(2)) + o.deep * of(3) + o.deeper * of(4);
    // A round counts candidates, and the last ones of a state take a whole group however few they are
    Sizes { reading, round: (ROUNDS[2] + PAST + o.beam * 4 * GROUP).min(reading) }
}

/// `Ask` of the shader
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Ask {
    groups: u32,
    base: u32,
    first: u32,
    limit: u32,
    faces: u32,
    slice_cost: f32,
    weight: f32,
    keep: f32,
    most: f32,
    slack: f32,
    none: [u32; 2],
}

/// `Face` of the shader
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Face {
    cells: u32,
    garbage: f32,
    none: [u32; 2],
    turns: [f32; 4],
    stickers: [u32; 8],
    logs: [f32; 48],
}

/// `Group` of the shader
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Group {
    state: u32,
    sequence: u32,
    count: u32,
    over: f32,
}

/// One pass on the graphics card: its buffers
pub struct Rounds<'a> {
    gpu: &'a Gpu,
    /// The first sequence of each length among all
    offsets: Vec<u32>,
    ask: wgpu::Buffer,
    states: wgpu::Buffer,
    groups: wgpu::Buffer,
    faces: wgpu::Buffer,
    table: wgpu::Buffer,
    out: wgpu::Buffer,
    back: wgpu::Buffer,
    bind: wgpu::BindGroup,
    room: Sizes,
    /// Candidates are numbered through all readings, so that the table need not be emptied: a lower number than `first` is of a
    /// reading before. `base`: the next one's
    first: u32,
    base: u32,
}

impl<'a> Rounds<'a> {
    pub fn new(gpu: &'a Gpu, seqs: &[&'static Sequences], backwards: bool, o: &DecodeOptions) -> Result<Rounds<'a>, String> {
        let (mut offsets, mut gather) = (Vec::new(), Vec::new());
        for q in seqs {
            offsets.push((gather.len() / SOURCES) as u32);
            let sources = if backwards { &q.inverse } else { &q.perms };
            for (one, &slices) in sources.chunks(54).zip(&q.slices) {
                gather.extend_from_slice(one);
                gather.extend([0, slices]);
            }
        }
        let room = sizes(o, |len| seqs[len].moves.len());
        let card = &gpu.card;
        // A lost card panics where a buffer is filled
        card.sound()?;
        let empty = |size: usize, usage| card.empty(size as u64, usage);
        let input = Use::STORAGE | Use::COPY_DST;
        let gather = card.filled(&gather);
        let ask = empty(size_of::<Ask>(), Use::UNIFORM | Use::COPY_DST);
        let states = empty(o.beam * SOURCES, input);
        let groups = empty(room.round / GROUP * size_of::<Group>(), input);
        let faces = empty(FACES * size_of::<Face>(), input);
        let hashes = empty(room.reading * 2 * WORD, Use::STORAGE);
        let table = empty(room.slots() * WORD, input);
        let out = empty(HEAD + room.round * ONE, input | Use::COPY_SRC);
        let back = empty(HEAD + room.round * ONE, Use::MAP_READ | Use::COPY_DST);
        let buffers = [&ask, &gather, &gpu.terms, &states, &groups, &faces, &hashes, &table, &out];
        let entries: Vec<_> =
            buffers.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        let bind = card.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &gpu.layout, entries: &entries });
        // From 1 on: the table is full of zeros
        Ok(Rounds { gpu, offsets, ask, states, groups, faces, table, out, back, bind, room, first: 1, base: 1 })
    }

    /// The groups of a round, and what comes back of it: number, hash in two halves, nothing. [Claude Opus 5.6, 2026-12-25]
    fn ask(&mut self, judged: &Judged, round: &[Piece], last: Option<f64>) -> Result<Vec<[u32; 4]>, String> {
        let mut groups = Vec::new();
        for piece in round {
            groups.extend((0..piece.count).step_by(GROUP).map(|at| Group {
                state: piece.from as u32,
                sequence: self.offsets[piece.len] + (piece.first + at) as u32,
                count: GROUP.min(piece.count - at) as u32,
                // The difference in 64 bits: small, so that 32 are enough for it
                over: last.map_or(0.0, |last| (piece.so - last) as f32),
            }));
        }
        if groups.len() * GROUP > self.room.round {
            return Err(format!("no room for {} groups", groups.len()));
        }
        let ask = Ask {
            groups: groups.len() as u32,
            base: self.base,
            first: self.first,
            limit: u32::from(last.is_some()),
            faces: judged.reading.faces.len() as u32,
            slice_cost: judged.slice_cost as f32,
            weight: judged.weight as f32,
            keep: judged.keep as f32,
            most: judged.most as f32,
            // Sums of 32-bit numbers are off by less than a ten-thousandth here
            slack: judged.margin as f32 + 1e-3,
            none: [0; 2],
        };
        let card = &self.gpu.card;
        card.queue.write_buffer(&self.ask, 0, bytemuck::bytes_of(&ask));
        card.queue.write_buffer(&self.groups, 0, bytemuck::cast_slice(&groups));
        let mut encoder = card.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.out, 0, Some(WORD as u64));
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &self.bind, &[]);
            for pipeline in &self.gpu.pipelines {
                pass.set_pipeline(pipeline);
                pass.dispatch_workgroups(groups.len() as u32, 1, 1);
            }
        }
        let size = (HEAD + groups.len() * GROUP * ONE) as u64;
        encoder.copy_buffer_to_buffer(&self.out, 0, &self.back, 0, size);
        let never = AtomicBool::new(false);
        let left = card.job(encoder, (&self.back, size), NAP, &never, |mapped| {
            let count = u32::from_le_bytes(mapped[..WORD].try_into().expect("four bytes")) as usize;
            mapped.get(HEAD..HEAD + count * ONE).map(|left| bytemuck::cast_slice::<u8, [u32; 4]>(left).to_vec())
        })?;
        self.base += (groups.len() * GROUP) as u32;
        left.flatten().ok_or_else(|| "more came back than was asked".into())
    }
}

impl Judge for Rounds<'_> {
    fn rounds(&self) -> [usize; 3] {
        ROUNDS
    }

    fn begin(&mut self, judged: &Judged) -> Result<(), String> {
        let faces = &judged.reading.faces;
        if faces.len() > FACES {
            return Err(format!("a reading of {} faces", faces.len()));
        }
        let queue = &self.gpu.card.queue;
        if u32::MAX - self.base < self.room.reading as u32 {
            // Out of numbers: from 1 again, with a table of zeros
            queue.write_buffer(&self.table, 0, &vec![0; self.room.slots() * WORD]);
            self.base = 1;
        }
        self.first = self.base;
        let states: Vec<u8> = judged.states.chunks(54).flat_map(|state| state.iter().copied().chain([0, 0])).collect();
        queue.write_buffer(&self.states, 0, &states);
        let faces: Vec<Face> = faces
            .iter()
            .map(|face| {
                let mut one = Face {
                    cells: face.cells as u32,
                    garbage: face.garbage as f32,
                    none: [0; 2],
                    turns: face.turns,
                    stickers: [0; 8],
                    logs: [0.0; 48],
                };
                one.logs[..face.logs.len()].copy_from_slice(&face.logs);
                for (c, stickers) in one.stickers[..face.cells].iter_mut().enumerate() {
                    *stickers = u32::from_le_bytes(std::array::from_fn(|turn| face.stickers[turn * face.cells + c]));
                }
                one
            })
            .collect();
        queue.write_buffer(&self.faces, 0, bytemuck::cast_slice(&faces));
        Ok(())
    }

    fn round(&mut self, judged: &Judged, round: &[Piece], beam: &mut Beam) -> Result<bool, String> {
        let mut left = self.ask(judged, round, beam.last().filter(|_| judged.exact))?;
        left.sort_unstable_by_key(|one| one[0]);
        let mut left = left.into_iter().peekable();
        let mut number = 0;
        for piece in round {
            if piece.first == 0 && judged.ends(piece, beam) {
                return Ok(false);
            }
            let (state, end) = (judged.state(piece), number + piece.count.next_multiple_of(GROUP));
            while let Some([n, low, high, _]) = left.next_if(|one| (one[0] as usize) < end) {
                let i = n as usize - number;
                if let Some((total, emitted)) = judged.total(piece, state, piece.first + i, beam.last()) {
                    beam.enter(piece, i, i64::from(high) * (1 << 24) + i64::from(low), total, emitted);
                }
            }
            number = end;
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::super::pass::{Processors, Step, through};
    use super::super::prepare::{Prepared, prepare};
    use super::super::sequences;
    use super::*;
    use crate::reading::{FaceReading, Reading};
    use crate::state::{apply_move, solved_state};

    /// The graphics card, or a program that stands in for one; None, and a line that says so: there is neither
    fn gpu() -> Option<Gpu> {
        cube_gpu::take_a_stand_in();
        match Gpu::open() {
            Ok(gpu) => Some(gpu),
            Err(why) if why.starts_with(cube_gpu::NONE) => {
                eprintln!("SKIPPED: no graphics card here, a video's moves are not looked for on it ({why})");
                None
            }
            Err(why) => panic!("{why}"),
        }
    }

    /// What: readings of a cube turned `turns` times, three faces each, not all of their cells and with doubts. Why made up: the
    /// films' own are compared in tests/decode.rs. [Claude Opus 5.6, 2026-12-25]
    fn readings(turns: usize) -> Vec<Prepared> {
        let (mut state, mut seed) = (solved_state(), 7u32);
        let mut dice = |sides: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) % sides
        };
        let mut all = Vec::new();
        for k in 0..turns {
            state = apply_move(&state, dice(18) as usize);
            let faces = [0u8, 1, 2].map(|center| FaceReading {
                center,
                rotation: None,
                stickers: std::array::from_fn(|i| {
                    let seen = state[center as usize * 9 + i] as usize;
                    let sure = 0.4 + 0.05 * dice(10) as f32;
                    (dice(6) > 0).then(|| std::array::from_fn(|c| if c == seen { sure } else { (1.0 - sure) / 5.0 }))
                }),
            });
            let from = k as f64 * 100.0;
            let reading = Reading { from, to: from + 60.0, faces: faces.to_vec(), moved: None };
            all.push(prepare(&reading, 0.5).expect("cells are seen"));
        }
        all
    }

    fn compare(gpu: &Gpu, turns: usize, weigh: impl Fn(usize) -> f64, o: &DecodeOptions) -> Result<(), String> {
        let readings = readings(turns);
        let (readings, weights): (Vec<&Prepared>, Vec<f64>) = readings.iter().enumerate().map(|(k, r)| (r, weigh(k))).unzip();
        let fits: Vec<Option<usize>> = (0..turns).map(|k| [Some(2), Some(0), None, Some(4)][k % 4]).collect();
        let seqs: Vec<&'static Sequences> = (0..=4).map(|len| sequences::sequences(len, o.slices)).collect();
        for backwards in [false, true] {
            let with = |judge: &mut dyn Judge| through(&solved_state(), (&readings, &fits, &weights), o, (&seqs, backwards), judge);
            let ours = with(&mut Processors::default()).unwrap();
            let theirs = with(&mut Rounds::new(gpu, &seqs, backwards, o)?)?;
            let bits = |numbers: &[f64]| numbers.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            for (k, (x, y)) in ours.iter().zip(&theirs).enumerate() {
                let all = |step: &Step| (step.hashes.clone(), step.parent.clone(), step.length.clone(), step.sequence.clone());
                assert_eq!(all(x), all(y), "reading {k}");
                assert_eq!((bits(&x.scores), bits(&x.emitted)), (bits(&y.scores), bits(&y.emitted)), "reading {k}");
            }
            assert_eq!(ours.len(), theirs.len());
        }
        Ok(())
    }

    /// Breaks if the shader is not one that every system takes. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn the_shader_is_valid() {
        let module = naga::front::wgsl::parse_str(include_str!("pass.wgsl")).expect("the shader parses");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .expect("the shader is valid");
    }

    /// Breaks if the graphics card's beam differs from the processors' in one state, its place or one bit of its score, with
    /// readings that weigh less than nothing as well; or if a lost card gives an answer. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn the_beam_is_that_of_the_processors_to_the_last_bit() {
        let Some(gpu) = gpu() else { return };
        // A small beam, so that a program that stands in for a card is done in seconds
        let small = DecodeOptions { beam: 100, deep: 6, deeper: 1, ..DecodeOptions::default() };
        compare(&gpu, 8, |_| 0.7, &small).unwrap();
        compare(&gpu, 4, |k| if k % 2 == 0 { 0.5 } else { -0.2 }, &small).unwrap();
        compare(&gpu, 6, |_| 1.0, &DecodeOptions { slices: false, ..small.clone() }).unwrap();
        gpu.card.device.destroy();
        assert!(cube_gpu::guarded(|| compare(&gpu, 3, |_| 0.7, &small)).is_err());
    }
}
