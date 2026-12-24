//! What is remembered of a cube when it is not all in sight: a hand in the way, a side misread for a moment, layers turned
//! while the cube is still being read. [Claude Opus 5.6, 2026-12-24]
use cube_decode::state::{apply_move, solved_state};
use cube_decode::watch::Watch;
use cube_decode::{FaceReading, State};

struct Dice(u64);

impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as usize % n
    }
}

/// The sides in sight while the cube is turned about, half a second each
const VIEWS: [[usize; 3]; 4] = [[0, 1, 2], [0, 2, 4], [3, 4, 5], [3, 5, 1]];

fn faces(state: &State, sides: [usize; 3], dice: &mut Dice) -> Vec<FaceReading> {
    let face = |f: usize| FaceReading {
        center: f as u8,
        stickers: std::array::from_fn(|i| {
            let told = if dice.below(20) == 0 { dice.below(6) as u8 } else { state[f * 9 + i] };
            (dice.below(12) > 0).then(|| std::array::from_fn(|c| if c as u8 == told { 0.88 } else { 0.024 }))
        }),
        rotation: Some([0.97, 0.01, 0.01, 0.01]),
    };
    sides.into_iter().map(face).collect()
}

/// What happens while the cube is being read
#[derive(Clone, Copy, Debug, PartialEq)]
enum Trouble {
    /// One side in sight reads as another picture for a quarter of a second, in every view: a hand, a glare
    Misread,
    /// Nothing is read for a second between the views
    Hidden,
    /// A layer is turned in every view
    Turned,
}

/// Of `n` mixed cubes turned about `rounds` times: those known and right, known and wrong, and still wrong once shown all
/// round again; and the frames it took on average
fn tally(n: usize, rounds: usize, trouble: Trouble, seed: u64) -> ([usize; 3], f64) {
    let mut dice = Dice(0x9E37_79B9_7F4A_7C15 ^ seed);
    let (mut right, mut wrong, mut stuck, mut frames) = (0, 0, 0, 0);
    for _ in 0..n {
        let mut state = (0..25).fold(solved_state(), |s, _| apply_move(&s, dice.below(18)));
        let (mut watch, mut frame, mut done) = (Watch::new(solved_state()), 0, false);
        for view in 0..rounds * VIEWS.len() {
            let sides = VIEWS[view % VIEWS.len()];
            let other: State = std::array::from_fn(|i| if i % 9 == 4 { (i / 9) as u8 } else { dice.below(6) as u8 });
            let odd = sides[dice.below(3)];
            for k in 0..15 {
                if k == 8 && trouble == Trouble::Turned {
                    state = apply_move(&state, dice.below(18));
                }
                let mut seen = faces(&state, sides, &mut dice);
                if trouble == Trouble::Misread && (4..12).contains(&k) {
                    seen.retain(|face| face.center as usize != odd);
                    seen.extend(faces(&other, sides, &mut dice).into_iter().filter(|face| face.center as usize == odd));
                }
                watch.update(&seen, frame as f64 / 30.0);
                frame += 1;
            }
            if trouble == Trouble::Hidden {
                (0..30).for_each(|k| assert!(!watch.update(&[], (frame + k) as f64 / 30.0)));
                frame += 30;
            }
            if watch.known() {
                // Held still for a second: a turn made a moment ago is written by then
                for _ in 0..30 {
                    watch.update(&faces(&state, sides, &mut dice), frame as f64 / 30.0);
                    frame += 1;
                }
                done = watch.known() && *watch.state() == state;
                wrong += usize::from(!done);
                if !done {
                    // A turn that changed next to nothing in sight: shown its other sides, it must find out
                    for k in 0..240 {
                        watch.update(&faces(&state, VIEWS[(view + k / 15) % 4], &mut dice), frame as f64 / 30.0);
                        frame += 1;
                    }
                    stuck += usize::from(!watch.known() || *watch.state() != state);
                }
                break;
            }
        }
        (right, frames) = (right + usize::from(done), frames + frame);
    }
    ([right, wrong, stuck], f64::from(frames as u32) / f64::from(n as u32))
}

/// Of 200 cubes: four threads of 50, each with cubes of its own
fn told(trouble: Trouble) -> [usize; 3] {
    let parts: Vec<([usize; 3], f64)> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..4).map(|k| scope.spawn(move || tally(50, 4, trouble, k * 7919))).collect();
        threads.into_iter().map(|thread| thread.join().unwrap()).collect()
    });
    let sum: [usize; 3] = std::array::from_fn(|i| parts.iter().map(|part| part.0[i]).sum());
    let frames = parts.iter().map(|part| part.1).sum::<f64>() / 4.0;
    println!("{trouble:?}: {} of 200 known, {} wrong, {} of them for good, {frames:.0} frames on average", sum[0], sum[1], sum[2]);
    sum
}

/// Breaks if a hand or a glare on one side makes the app forget the others: of 100 cubes one was worked out then.
#[test]
fn a_side_misread_for_a_moment_does_not_undo_the_others() {
    let [right, wrong, _] = told(Trouble::Misread);
    assert!(right >= 195 && wrong == 0);
}

/// Breaks if a cube out of sight for a moment has to be shown all round again.
#[test]
fn a_cube_out_of_sight_for_a_second_is_remembered() {
    let [right, wrong, _] = told(Trouble::Hidden);
    assert!(right >= 195 && wrong == 0);
}

/// Breaks if a layer turned while the cube is read loses the sides seen before, or gives a wrong cube that stays.
#[test]
fn a_cube_turned_while_it_is_read_is_still_worked_out() {
    let [right, wrong, stuck] = told(Trouble::Turned);
    assert!(right >= 190 && wrong <= 4 && stuck == 0);
}
