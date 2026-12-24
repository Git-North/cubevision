//! A trial: the search for the fewest turns on the graphics card against all processor cores, on the same cube and length.
//!
//!   cargo run --release -- [scramble] [up to this length] [lanes] [steps a job]
//!
//! Why wgpu: the app has it already, and it is one code path on every system. Both searches go through the same beginnings and
//! count every turn tried, so their numbers of turns must agree. [Claude Opus 5.6, 2026-12-24]

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result};
use cube_solve::pieces::{FLIPS, ORDERS, Pieces, SLICES, TWISTS, follows, rank, turns, turns_seen, unrank, ways};
use cube_solve::quick::Turned;
use wgpu::util::DeviceExt;

#[allow(dead_code)]
mod table {
    include!(concat!(env!("OUT_DIR"), "/table.rs"));
}
use table::Table;

/// Twist, flip and slice in 12, 11 and 9 bits, along each axis
type Along = [u32; 3];

/// Room for the solutions of one job that are still to be checked
const FOUND: usize = 1 << 16;
/// `Lane` of search.wgsl
const LANE: u64 = 4 * (2 + 4 + 16 * 3);

fn along(cube: &Pieces) -> Along {
    [0, 16, 32].map(|way| {
        let seen = cube.seen(&ways()[way]);
        (seen.twist() | seen.flip() << 12 | seen.slice() << 23) as u32
    })
}

fn short(table: &Table, at: &Along, most: u8) -> u8 {
    let mut far = [0; 3];
    for (far, at) in far.iter_mut().zip(at) {
        *far = table.far((at & 4095) as usize, (at >> 12 & 2047) as usize, (at >> 23) as usize);
        if *far > most {
            return *far - most;
        }
    }
    u8::from(far == [most; 3] && most != 0)
}

/// Every beginning of `turns` turns that may still lead to a solution of `length`
fn beginnings(table: &Table, cube: &Pieces, turns: usize, length: usize) -> Vec<Vec<u8>> {
    let mut all = vec![Vec::new()];
    for made in 1..=turns {
        all = all
            .iter()
            .flat_map(|so_far: &Vec<u8>| {
                (0..18u8).filter(|m| follows(so_far.last().copied(), *m)).map(|m| [&so_far[..], &[m]].concat()).collect::<Vec<_>>()
            })
            .filter(|turns| short(table, &along(&cube.turned(turns)), (length - made) as u8) == 0)
            .collect();
    }
    all
}

/// The processor's search, as in `fewest.rs`, counting
struct Search<'a> {
    table: &'a Table,
    turned: &'static Turned,
    cube: &'a Pieces,
    turns: Vec<u8>,
    nodes: u64,
    found: Vec<Vec<u8>>,
}

impl Search<'_> {
    fn deeper(&mut self, at: &Along, left: u8) {
        if left == 0 {
            // Whole, as `fewest.rs` does it
            if self.cube.turned(&self.turns) == Pieces::solved() {
                self.found.push(self.turns.clone());
            }
            return;
        }
        let last = self.turns.last().copied();
        for face in (0..6u8).filter(|face| follows(last, face * 3)) {
            for m in face * 3..face * 3 + 3 {
                self.nodes += 1;
                let next: Along = std::array::from_fn(|axis| {
                    let (turn, at) = (turns_seen()[axis * 16][m as usize] as usize, at[axis]);
                    u32::from(self.turned.twist[(at & 4095) as usize][turn])
                        | u32::from(self.turned.flip[(at >> 12 & 2047) as usize][turn]) << 12
                        | u32::from(self.turned.slice[(at >> 23) as usize][turn]) << 23
                });
                match short(self.table, &next, left - 1) {
                    0 => {}
                    1 => continue,
                    _ => break,
                }
                self.turns.push(m);
                self.deeper(&next, left - 1);
                self.turns.pop();
            }
        }
    }
}

/// Turns tried, and the solutions, each still to be checked on the cube
fn processor(table: &Table, cube: &Pieces, length: usize, threads: usize) -> (u64, Vec<Vec<u8>>) {
    let begin = beginnings(table, cube, 4, length);
    let (next, nodes, found) = (AtomicUsize::new(0), AtomicU64::new(0), Mutex::new(Vec::new()));
    let work = || {
        while let Some(turns) = begin.get(next.fetch_add(1, Ordering::Relaxed)) {
            let mut search = Search { table, turned: Turned::get(), cube, turns: turns.clone(), nodes: 0, found: Vec::new() };
            search.deeper(&along(&cube.turned(turns)), (length - turns.len()) as u8);
            nodes.fetch_add(search.nodes, Ordering::Relaxed);
            found.lock().unwrap().extend(search.found);
        }
    };
    std::thread::scope(|scope| (0..threads).for_each(|_| drop(scope.spawn(work))));
    (nodes.into_inner(), found.into_inner().unwrap())
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    tables: Vec<wgpu::Buffer>,
}

impl Gpu {
    fn new(table: &Table) -> Result<Gpu> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let wish = wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() };
        let adapter = pollster::block_on(instance.request_adapter(&wish)).context("no graphics card")?;
        println!("graphics: {} ({:?})", adapter.get_info().name, adapter.get_info().backend);
        let limits = adapter.limits();
        let asked = wgpu::DeviceDescriptor { required_limits: limits, ..Default::default() };
        let (device, queue) = pollster::block_on(adapter.request_device(&asked))?;
        // No checks of indices in the shader: they cost time, and the tables are ours
        let source = wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(include_str!("search.wgsl").into()) };
        // SAFETY: every index is made of numbers the solver's own tables hold, and loops end by `steps`
        let shader = unsafe { device.create_shader_module_trusted(source, wgpu::ShaderRuntimeChecks::unchecked()) };
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let mut far: Vec<u8> = table.far.iter().map(|byte| byte.load(Ordering::Relaxed)).collect();
        far.resize(far.len().next_multiple_of(4), 255);
        let twist: Vec<u32> = table.twist.iter().flatten().map(|&t| u32::from(t)).collect();
        let turned = Turned::get();
        assert_eq!((turned.twist.len(), turned.flip.len(), turned.slice.len()), (TWISTS, FLIPS, SLICES));
        let each = turned.twist.iter().chain(&turned.flip).chain(&turned.slice).flatten().map(|&t| u32::from(t));
        let each = each.chain([0, 16, 32].iter().flat_map(|&way: &usize| turns_seen()[way].map(u32::from)));
        let corners = (0..ORDERS).flat_map(|n| {
            let cube = Pieces { corners: unrank(n), ..Pieces::solved() };
            turns().map(|turn| rank(&cube.then(&turn).corners) as u32)
        });
        let turns: Vec<u32> = each.chain(corners).collect();
        let buffer = |contents: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage: wgpu::BufferUsages::STORAGE })
        };
        let words = |words: &[u32]| buffer(bytemuck::cast_slice(words));
        let tables = vec![buffer(&far), words(&table.class), words(&twist), words(&turns)];
        Ok(Gpu { device, queue, pipeline, tables })
    }

    /// Turns tried, solutions, jobs started, and the longest job in ms
    fn search(&self, table: &Table, cube: &Pieces, length: usize, lanes: u32, steps: u32) -> Result<(u64, Vec<Vec<u8>>, u32, f64)> {
        use wgpu::BufferUsages as Use;
        // As many beginnings as keep the lanes busy to the end; at most sixteen turns are left to a lane
        let turns = if length > 15 { 5 } else { 4 };
        let begin = beginnings(table, cube, turns, length);
        if begin.is_empty() {
            return Ok((0, Vec::new(), 0, 0.0));
        }
        let packed: Vec<[u32; 4]> = begin
            .iter()
            .map(|turns| {
                let cube = cube.turned(turns);
                let [x, y, z] = along(&cube);
                [x, y, z, u32::from(*turns.last().unwrap()) | (rank(&cube.corners) as u32) << 8]
            })
            .collect();
        let made =
            |contents: &[u8], usage| self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage });
        let empty =
            |size, usage| self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        let ask = made(bytemuck::cast_slice(&[begin.len() as u32, (length - turns) as u32, steps, lanes]), Use::UNIFORM);
        let begins = made(bytemuck::cast_slice(&packed), Use::STORAGE);
        let lane = empty(LANE * u64::from(lanes), Use::STORAGE);
        let shared = empty(16, Use::STORAGE | Use::COPY_SRC | Use::COPY_DST);
        let found = empty(FOUND as u64 * 20, Use::STORAGE | Use::COPY_SRC);
        let back = empty(16 + FOUND as u64 * 20, Use::MAP_READ | Use::COPY_DST);
        let all = std::iter::once(&ask).chain(&self.tables).chain([&begins, &lane, &shared, &found]);
        let entries: Vec<_> =
            all.enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        let layout = self.pipeline.get_bind_group_layout(0);
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &entries });
        let (mut nodes, mut jobs, mut longest, mut ways) = (0u64, 0, 0f64, Vec::new());
        loop {
            let start = Instant::now();
            let mut encoder = self.device.create_command_encoder(&Default::default());
            // All but the next beginning is counted for each job
            encoder.clear_buffer(&shared, 4, Some(12));
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(lanes.div_ceil(64), 1, 1);
            }
            encoder.copy_buffer_to_buffer(&shared, 0, &back, 0, 16);
            encoder.copy_buffer_to_buffer(&found, 0, &back, 16, FOUND as u64 * 20);
            self.queue.submit([encoder.finish()]);
            back.slice(..).map_async(wgpu::MapMode::Read, |_| ());
            self.device.poll(wgpu::PollType::Wait)?;
            let mut words = [0u32; 4];
            {
                let mapped = back.slice(..).get_mapped_range();
                let all: &[u32] = bytemuck::cast_slice(&mapped);
                words.copy_from_slice(&all[..4]);
                assert!(words[2] as usize <= FOUND, "more solutions than there is room for");
                // The corners and the places along each axis are right: the edges are looked at here
                for way in all[4..].chunks(5).take(words[2] as usize) {
                    let after = bytemuck::cast_slice::<u32, u8>(&way[1..]);
                    let way = [&begin[way[0] as usize][..], &after[..length - turns]].concat();
                    if cube.turned(&way) == Pieces::solved() {
                        ways.push(way);
                    }
                }
            }
            back.unmap();
            (jobs, longest) = (jobs + 1, longest.max(start.elapsed().as_secs_f64() * 1000.0));
            nodes += u64::from(words[3]);
            if words[1] == 0 && words[0] as usize >= begin.len() {
                return Ok((nodes, ways, jobs, longest));
            }
        }
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize, otherwise: usize| args.get(i).map_or(Ok(otherwise), |n| n.parse());
    let scramble = args.first().map_or("U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2 D", String::as_str);
    let (most, lanes, steps) = (number(1, 17)?, number(2, 32768)?, number(3, 4000)?);
    let cube = Pieces::of(cube_core::Cube::solved().apply(scramble).stickers()).context("not a cube")?;
    let threads = std::thread::available_parallelism()?.get();
    let table = Table::get(&AtomicBool::new(false), threads).context("no table")?;
    let start = Instant::now();
    let gpu = Gpu::new(&table)?;
    println!("graphics ready after {:.2} s; {threads} threads against {lanes} lanes, {steps} steps a job", start.elapsed().as_secs_f64());
    for length in most.saturating_sub(2)..=most {
        let start = Instant::now();
        let (nodes, ways) = processor(&table, &cube, length, threads);
        let slow = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let (tried, others, jobs, longest) = gpu.search(&table, &cube, length, lanes as u32, steps as u32)?;
        let quick = start.elapsed().as_secs_f64();
        let solve = |ways: &[Vec<u8>]| {
            let mut ways: Vec<_> = ways.iter().filter(|way| cube.turned(way) == Pieces::solved()).cloned().collect();
            ways.sort();
            ways
        };
        println!(
            "{length} turns: processor {slow:.2} s ({:.0} million a second), graphics {quick:.2} s ({:.0}), {:.1} times; {jobs} jobs, {longest:.0} ms at most",
            nodes as f64 / slow / 1e6,
            tried as f64 / quick / 1e6,
            slow / quick
        );
        println!(
            "  tried {nodes} and {tried}; solutions {} and {}, the same: {}",
            solve(&ways).len(),
            solve(&others).len(),
            solve(&ways) == solve(&others)
        );
        if !solve(&ways).is_empty() {
            break;
        }
    }
    Ok(())
}
