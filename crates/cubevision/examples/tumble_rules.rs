//! What `fast_tumble` read, run through the rules of `Watch` again.
//!
//! Of a film without turns: how long until each cube is worked out, how many wrongly, and what is written afterwards though nobody
//! turned a layer. Of one with turns (CUBE_TURNS), where the cube is told at the start: how many turns are written, how late, and
//! how many that nobody made. Why apart: reading takes minutes and these rules milliseconds, so a change of them is tried on the
//! very same readings. Arguments: the files written with CUBE_DUMP. CUBE_TELL=1 names each cube with a mistake.
//! [Claude Opus 5.6, 2026-12-26]

use anyhow::Context;
use cube_decode::naming;
use cube_decode::orientation::{Mat3, angle_between, mul, nearest_rotation, transpose};
use cube_decode::reading::{FaceReading, State};
use cube_decode::spin::Spin;
use cube_decode::state::{MOVES, apply_move, solved_state};
use cube_decode::watch::Watch;

struct Cube {
    fps: f64,
    state: State,
    frames: Vec<Vec<FaceReading>>,
    /// How the reader told the cube to be held, where it did
    holds: Vec<Option<Mat3>>,
    /// The turns made, each with the frame it was done in
    turns: Vec<(usize, usize)>,
}

fn numbers(part: &str) -> anyhow::Result<Vec<f32>> {
    Ok(part.split_whitespace().map(str::parse).collect::<Result<_, _>>()?)
}

/// A line "side 3 | six numbers | ... | four numbers": the nine stickers and how the side lies, empty where not told
fn side(line: &str) -> anyhow::Result<FaceReading> {
    let mut parts = line.split('|');
    let center = parts.next().context("no side")?.trim().parse()?;
    let parts = parts.map(numbers).collect::<anyhow::Result<Vec<_>>>()?;
    anyhow::ensure!(parts.len() == 10, "a side of {} parts", parts.len());
    Ok(FaceReading {
        center,
        stickers: std::array::from_fn(|i| parts[i].clone().try_into().ok()),
        rotation: parts[9].clone().try_into().ok(),
    })
}

fn cubes(text: &str) -> anyhow::Result<Vec<Cube>> {
    let mut found: Vec<Cube> = Vec::new();
    for line in text.lines() {
        if let Some(told) = line.strip_prefix("cube ") {
            let told = numbers(told)?;
            anyhow::ensure!(told.len() == 55, "a cube of {} numbers", told.len());
            let state = std::array::from_fn(|i| told[i + 1] as u8);
            found.push(Cube { fps: f64::from(told[0]), state, frames: Vec::new(), holds: Vec::new(), turns: Vec::new() });
            continue;
        }
        let cube = found.last_mut().context("no cube before the first frame")?;
        if let Some(line) = line.strip_prefix("side ") {
            cube.frames.last_mut().context("no frame before the first side")?.push(side(line)?);
        } else if let Some(mv) = line.strip_prefix("turn ") {
            // Told before the frame that shows it done
            cube.turns.push((mv.parse()?, cube.frames.len()));
        } else {
            cube.holds.push(numbers(line.trim_start_matches("frame"))?.try_into().ok().map(|hold: [f32; 9]| hold.map(f64::from)));
            cube.frames.push(Vec::new());
        }
    }
    Ok(found)
}

/// The time by which such a share of them was over
fn within(times: &mut [f64], share: f64) -> f64 {
    times.sort_by(f64::total_cmp);
    times.get((times.len() as f64 * share) as usize).copied().unwrap_or(f64::NAN)
}

/// What: which of the turns made were written, as pairs of places in the two lists, in order (the longest such row). Two turns of
/// opposite sides may be written the other way round: that is the same. [Claude Opus 5.6, 2026-12-26]
fn matched(made: &[usize], written: &[usize]) -> Vec<(usize, usize)> {
    let mut most = vec![vec![0; written.len() + 1]; made.len() + 1];
    for i in (0..made.len()).rev() {
        for j in (0..written.len()).rev() {
            let both = usize::from(made[i] == written[j]) * (1 + most[i + 1][j + 1]);
            most[i][j] = both.max(most[i + 1][j]).max(most[i][j + 1]);
        }
    }
    let (mut i, mut j, mut pairs) = (0, 0, Vec::new());
    while i < made.len() && j < written.len() {
        if made[i] == written[j] && most[i][j] == 1 + most[i + 1][j + 1] {
            pairs.push((i, j));
            (i, j) = (i + 1, j + 1);
        } else if most[i + 1][j] >= most[i][j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    pairs
}

/// Neighbours of opposite sides in one order, so that U D and D U are the same
fn in_order(mut turns: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    for i in 1..turns.len() {
        if turns[i - 1].0 / 3 == turns[i].0 / 3 + 3 {
            turns.swap(i - 1, i);
        }
    }
    turns
}

fn names(turns: &[(usize, usize)]) -> String {
    turns.iter().map(|&(mv, _)| MOVES[mv]).collect::<Vec<_>>().join(" ")
}

fn without_turns(cubes: &[Cube], tell: bool) {
    let (mut took, mut wrong, mut sides) = (Vec::new(), 0, [0; 7]);
    let (mut false_turns, mut lost, mut replaced, mut off, mut after) = (0, 0, 0, 0, 0);
    for (n, Cube { fps, state, frames, holds, .. }) in cubes.iter().enumerate() {
        let (mut watch, mut found, mut other) = (Watch::new(solved_state()), None, false);
        for (i, faces) in frames.iter().enumerate() {
            let new = watch.update_held(faces, holds[i].as_ref(), i as f64 / fps);
            if found.is_some() {
                after += 1;
                off += usize::from(!watch.known() || watch.state() != state);
                other |= new && watch.start() != state;
            } else if new {
                found = Some(i as f64 / fps);
                wrong += usize::from(watch.start() != state);
            }
        }
        let Some(t) = found else {
            sides[watch.sides()] += 1;
            continue;
        };
        took.push(t);
        let written = !watch.written().is_empty();
        let gone = !watch.known() || watch.state() != state;
        (false_turns, lost, replaced) = (false_turns + usize::from(written), lost + usize::from(gone), replaced + usize::from(other));
        if tell && (written || gone) {
            println!("  cube {n}: {:?}", watch.written().iter().map(|&m| MOVES[m]).collect::<Vec<_>>());
        }
    }
    println!(
        "  worked out {} of {}, {wrong} wrongly, half within {:.2} s, 9 of 10 within {:.2} s; open by sides seen {sides:?}",
        took.len(),
        cubes.len(),
        within(&mut took, 0.5),
        within(&mut took, 0.9)
    );
    println!(
        "  then: turns written that nobody made {false_turns}, another cube taken {replaced}, not so at the end {lost}, not so {:.1} % of the time",
        f64::from(off as u32) / f64::from(after.max(1)) * 100.0
    );
}

/// What: a `Watch` that knows this cube, as after it was worked out: shown its sides read well for a second.
/// [Claude Opus 5.6, 2026-12-26]
fn knowing(state: &State) -> Watch {
    let mut watch = Watch::new(*state);
    let side = |f: usize| FaceReading {
        center: f as u8,
        stickers: std::array::from_fn(|i| Some(std::array::from_fn(|c| if c as u8 == state[f * 9 + i] { 0.9 } else { 0.02 }))),
        rotation: Some([0.97, 0.01, 0.01, 0.01]),
    };
    for i in 0..60 {
        let sides = [[0, 1, 2], [0, 4, 5], [3, 4, 2], [3, 1, 5]][i / 15];
        watch.update(&sides.map(side), i as f64 / 30.0 - 2.0);
    }
    watch
}

/// What: how often the cube on the screen is held otherwise than the stickers tell, and how often it turns over so: by the rule
/// before (`false`) and by `Spin::follow`. The measure is the hold the tracker tells within a third of a second where it has the
/// true cube, so it is a comparison and no proof. [Claude Opus 5.6, 2026-12-26]
#[derive(Default)]
struct Screen {
    spins: [Spin; 2],
    shown: [Vec<Option<Mat3>>; 2],
    sure: Vec<Option<Mat3>>,
}

impl Screen {
    fn show(&mut self, watch: &Watch, told: Option<&Mat3>, read: bool, right: bool, t: f64) {
        let way = (watch.known() && read).then(|| watch.way());
        let as_way = |told: &Mat3, way: usize| mul(&nearest_rotation(told), &transpose(&naming::names()[way].0));
        if let Some(told) = told {
            self.spins[0].update(&as_way(told, way.unwrap_or(0)), t);
            self.spins[1].follow(told, way, t);
        }
        (0..2).for_each(|i| self.shown[i].push(self.spins[i].held()));
        self.sure.push(told.zip(way).filter(|_| right).map(|(told, way)| as_way(told, way)));
    }

    /// Frames shown wrongly, and times it began, of each rule
    fn wrong(&self) -> [(usize, usize); 2] {
        std::array::from_fn(|rule| {
            let (mut frames, mut times, mut was) = (0, 0, false);
            for (i, shown) in self.shown[rule].iter().enumerate() {
                let near = (0..=10).flat_map(|d| [i.checked_sub(d), Some(i + d)]).flatten().find_map(|j| *self.sure.get(j)?);
                let off = shown.zip(near).is_some_and(|(shown, near)| angle_between(&shown, &near) > 40.0);
                (frames, times) = (frames + usize::from(off), times + usize::from(off && !was));
                was = off;
            }
            (frames, times)
        })
    }
}

fn with_turns(cubes: &[Cube], tell: bool) {
    let (mut made, mut right, mut extra, mut late, mut end, mut anew, mut doubted) = (0, 0, 0, Vec::new(), 0, 0, 0);
    let (mut shown, mut flips) = (0, [(0, 0); 2]);
    for (n, Cube { fps, state, frames, holds, turns }) in cubes.iter().enumerate() {
        let (mut watch, mut written) = (knowing(state), Vec::new());
        let (mut before, mut known) = (0, true);
        let mut screen = Screen::default();
        for (i, faces) in frames.iter().enumerate() {
            if watch.update_held(faces, holds[i].as_ref(), i as f64 / fps) {
                (anew, before) = (anew + 1, 0);
            }
            doubted += usize::from(known && !watch.known());
            known = watch.known();
            let so = turns.iter().filter(|&&(_, at)| at <= i).fold(*state, |state, &(mv, _)| apply_move(&state, mv));
            screen.show(&watch, holds[i].as_ref(), !faces.is_empty(), *watch.state() == so, i as f64 / fps * 1000.0);
            let now = watch.written();
            written.extend(now[before.min(now.len())..].iter().map(|&mv| (mv, i)));
            before = now.len();
        }
        shown += frames.len();
        for (sum, one) in flips.iter_mut().zip(screen.wrong()) {
            *sum = (sum.0 + one.0, sum.1 + one.1);
        }
        let (turns, written) = (in_order(turns.clone()), in_order(written));
        let moves = |list: &[(usize, usize)]| list.iter().map(|&(mv, _)| mv).collect::<Vec<_>>();
        let pairs = matched(&moves(&turns), &moves(&written));
        made += turns.len();
        right += pairs.len();
        extra += written.len() - pairs.len();
        late.extend(pairs.iter().map(|&(i, j)| (written[j].1 as f64 - turns[i].1 as f64) / fps));
        let so = turns.iter().fold(*state, |state, &(mv, _)| apply_move(&state, mv));
        let good = watch.known() && *watch.state() == so;
        end += usize::from(good);
        if tell && (!good || pairs.len() != turns.len() || written.len() != turns.len()) {
            println!("  cube {n}{}: made {} | written {}", if good { "" } else { " LOST" }, names(&turns), names(&written));
        }
    }
    println!(
        "  turns made {made}, written {right}, missed {}, written that nobody made {extra}; written after {:.2} s, 9 of 10 within {:.2} s",
        made - right,
        within(&mut late, 0.5),
        within(&mut late, 0.9)
    );
    println!("  cubes right at the end {end} of {}, doubted {doubted} times, worked out anew {anew} times", cubes.len());
    println!("  on the screen, of {shown} pictures (held wrongly, turned over): before {:?}, now {:?}", flips[0], flips[1]);
}

fn main() -> anyhow::Result<()> {
    let tell = std::env::var("CUBE_TELL").is_ok_and(|on| on == "1");
    for path in std::env::args().skip(1) {
        println!("{path}");
        let cubes = cubes(&std::fs::read_to_string(&path)?)?;
        let turned = cubes.iter().any(|cube| !cube.turns.is_empty());
        if turned { with_turns(&cubes, tell) } else { without_turns(&cubes, tell) }
    }
    Ok(())
}
