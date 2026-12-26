//! A solve read, decoded and played back

use cube_core::Cube;
use cube_decode::pipeline::{AnalyzeOptions, analyze_readings};
use cube_decode::state::state_of;
use cube_decode::{FaceReading, FrameReadings, Motion};
use cubevision::replay::Replay;
use cubevision::replay_window::{ReplayScreen, Shown};
use cubevision::window::{Next, Screen, Snapshot};
use eframe::egui;

const SCRAMBLE: &str = "R U2 F' L D2 B R' U F2 L'";
const SOLUTION: &str = "L F2 U' R B' D2 L' F U2 R'";

/// Every face of a cube, surely read
fn sure(cube: &Cube) -> Vec<FaceReading> {
    let state = state_of(cube);
    (0..6)
        .map(|face| FaceReading {
            center: state[face * 9 + 4],
            stickers: std::array::from_fn(|cell| {
                let mut p = [0.02f32; 6];
                p[state[face * 9 + cell] as usize] = 0.9;
                Some(p)
            }),
            rotation: Some([0.97, 0.01, 0.01, 0.01]),
        })
        .collect()
}

/// A video of the solve: each state shown for six frames
fn frames() -> Vec<FrameReadings> {
    let mut cube = Cube::solved().apply(SCRAMBLE);
    let mut frames = Vec::new();
    for token in std::iter::once("").chain(SOLUTION.split(' ')) {
        cube = cube.apply(token);
        for _ in 0..6 {
            frames.push(FrameReadings {
                t: frames.len() as f64 * 33.0,
                faces: sure(&cube),
                orientation: None,
                turning: Some(0.1),
                motion: Motion::Change(0.05),
            });
        }
    }
    frames
}

fn uniform(cube: &Cube) -> bool {
    cube.colors().chunks(9).all(|face| face.iter().all(|c| *c == face[0]))
}

#[test]
fn the_replay_ends_on_a_solved_cube() {
    for cross in [None, Some(0), Some(3), Some(5)] {
        let result = analyze_readings(&frames(), SCRAMBLE, &AnalyzeOptions { cross, ..AnalyzeOptions::default() }).unwrap();
        assert!(result.solved, "cross {cross:?}");
        let replay = Replay::new(SCRAMBLE, &result);
        assert_eq!(replay.len(), result.timed.len());
        assert!(replay.len() >= 8 && !replay.is_empty());
        // Scrambled at the start, solved at the end, whatever way it is written
        assert_eq!(replay.cube_at(0).colors(), Cube::solved().apply(SCRAMBLE).colors());
        assert!(!uniform(&replay.cube_at(replay.len() - 1)));
        assert!(uniform(&replay.cube_at(replay.len())), "cross {cross:?}: {:?}", replay.written);
        assert!(uniform(&replay.cube_at(replay.len() + 5)), "past the end is the end");
        // The clock: before the first turn nothing is made, after the last all are
        let (from, to) = replay.span();
        assert!(from < replay.times[0] && to > *replay.times.last().unwrap());
        assert_eq!((replay.moves_at(from), replay.moves_at(to)), (0, replay.len()));
        assert_eq!(replay.moves_at(replay.times[2]), 3);
        assert_eq!((replay.time_of(0), replay.time_of(3), replay.time_of(99)), (from, replay.times[2], *replay.times.last().unwrap()));
    }
}

fn rotation(m: &[[f32; 3]; 3]) -> bool {
    let dot = |a: usize, b: usize| (0..3).map(|k| m[a][k] * m[b][k]).sum::<f32>();
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    (0..3).all(|a| (0..3).all(|b| (dot(a, b) - (a == b) as u8 as f32).abs() < 0.02)) && (det - 1.0).abs() < 0.02
}

#[test]
fn without_an_orientation_read_the_cube_is_held_as_the_solve_is_written() {
    // The cross asked yellow: the solve is written the cube turned over, and so it is shown, all along
    let result = analyze_readings(&frames(), SCRAMBLE, &AnalyzeOptions { cross: Some(0), ..AnalyzeOptions::default() }).unwrap();
    let replay = Replay::new(SCRAMBLE, &result);
    assert!(!replay.follows());
    let lead = cube_decode::present::leading_rotation(&result.reconstruction.solution).0;
    let want = cube_decode::orientation::rotation_of(&lead);
    let (from, to) = replay.span();
    for clock in [from, (from + to) / 2.0, to] {
        let held = replay.orientation(clock);
        assert!(rotation(&held));
        for (i, row) in held.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                assert!((*v as f64 - want[i * 3 + j]).abs() < 1e-5, "lead {lead:?}: {held:?} want {want:?}");
            }
        }
    }
    // The turns played are plain face turns: each one is shown turning
    assert!(
        replay.turns.iter().all(|t| cube_view::widget::sliding(t).is_some_and(|turn| turn.1 == [true, false, false])),
        "{:?}",
        replay.turns
    );
}

/// The frames of a video of the decoder's fixtures
fn fixture_frames(name: &str) -> (String, Vec<FrameReadings>) {
    let path = format!("{}/../cube-decode/tests/fixtures/videos/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let video: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let floats = |v: &serde_json::Value| -> Vec<f32> { v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect() };
    let frames = video["frames"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| FrameReadings {
            t: f["t"].as_f64().unwrap(),
            faces: f["faces"]
                .as_array()
                .unwrap()
                .iter()
                .map(|face| FaceReading {
                    center: face["center"].as_u64().unwrap() as u8,
                    stickers: std::array::from_fn(|i| {
                        (!face["stickers"][i].is_null()).then(|| floats(&face["stickers"][i]).try_into().unwrap())
                    }),
                    rotation: (!face["rotation"].is_null()).then(|| floats(&face["rotation"]).try_into().unwrap()),
                })
                .collect(),
            orientation: f["orientation"].as_array().map(|o| std::array::from_fn(|i| o[i].as_f64().unwrap())),
            turning: f["turning"].as_f64(),
            motion: f["motion"].as_f64().map_or(Motion::Unknown, Motion::Change),
        })
        .collect();
    (video["scramble"].as_str().unwrap().to_owned(), frames)
}

#[test]
fn with_the_orientation_read_the_cube_turns_as_in_the_hands() {
    let (scramble, frames) = fixture_frames("synth-23-022");
    let result = analyze_readings(&frames, &scramble, &AnalyzeOptions::default()).unwrap();
    let replay = Replay::new(&scramble, &result);
    assert!(result.solved && replay.follows());
    assert!(uniform(&replay.cube_at(replay.len())));
    let (from, to) = replay.span();
    // Just before the first turn: held as the solve is written
    let lead = cube_decode::present::leading_rotation(&result.reconstruction.solution).0;
    let want = cube_decode::orientation::rotation_of(&lead);
    let start = replay.orientation(replay.times[0] - 50.0);
    for (i, row) in start.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            assert!((*v as f64 - want[i * 3 + j]).abs() < 0.03, "lead {lead:?}: {start:?} want {want:?}");
        }
    }
    // Through the solve: always a rotation, and it does turn (the cuber's rotations)
    let mut moved = 0.0f32;
    let mut clock = from;
    while clock <= to {
        let now = replay.orientation(clock);
        assert!(rotation(&now), "at {clock}: {now:?}");
        moved = moved.max((0..3).map(|i| (now[i][i] - start[i][i]).abs()).sum());
        clock += 100.0;
    }
    assert!(moved > 0.5, "the cube never turns: {moved}");
}

#[test]
fn stepping_goes_turn_by_turn_even_when_two_end_together() {
    use cubevision::replay::{Change, Playback};
    // Two pairs of turns end at the same time, as the decoder gives for turns it cannot tell apart in time
    let turns: Vec<String> = "R U R' U' F D".split(' ').map(String::from).collect();
    let replay = Replay::of(Cube::solved(), turns, vec![1000.0, 1000.0, 1500.0, 2000.0, 2000.0, 2600.0]);
    let mut play = Playback::new(&replay);
    assert_eq!((play.made, play.playing), (0, true));
    // Forward to the end, one turn a step
    for made in 1..=6 {
        assert_eq!(play.step(&replay, true), Change::Play(made - 1..made));
        assert_eq!((play.made, play.playing), (made, false));
    }
    assert_eq!(play.step(&replay, true), Change::Nothing);
    // And back to the start, one turn a step
    for made in (0..6).rev() {
        assert_eq!(play.step(&replay, false), Change::Set(made), "back to {made}");
        assert_eq!(play.made, made);
    }
    assert_eq!(play.step(&replay, false), Change::Nothing);
    assert_eq!(play.clock, replay.span().0);
}

#[test]
fn playing_hands_over_the_turns_as_their_time_comes() {
    use cubevision::replay::{Change, Playback};
    let turns: Vec<String> = "R U R' U'".split(' ').map(String::from).collect();
    let replay = Replay::of(Cube::solved(), turns, vec![1000.0, 1000.0, 1500.0, 2000.0]);
    let (from, to) = replay.span();
    let mut play = Playback::new(&replay);
    let mut handed = Vec::new();
    let mut frames = 0;
    while play.playing {
        // A window hidden for ten seconds: the clock moves by a tenth of a second at most
        if let Change::Play(turns) = play.tick(&replay, if frames == 3 { 10.0 } else { 0.016 }) {
            handed.extend(turns);
        }
        frames += 1;
        assert!(frames < 10_000, "the replay never ends");
    }
    assert_eq!(handed, [0, 1, 2, 3]);
    assert_eq!((play.clock, play.made), (to, 4));
    assert!(frames > 100, "ten seconds were taken at once: {frames} frames");
    // Paused, nothing moves; at half speed, half as far
    assert_eq!(play.tick(&replay, 0.05), Change::Nothing);
    assert_eq!(play.seek(&replay, from - 500.0), Change::Set(0));
    assert_eq!(play.clock, from);
    play.playing = true;
    play.speed = 0.5;
    play.tick(&replay, 0.05);
    assert!((play.clock - from - 25.0).abs() < 1e-9);
    assert_eq!(play.seek(&replay, 1200.0), Change::Set(2));
    assert_eq!(play.seek(&replay, 1e9), Change::Set(4));
}

/// Breaks if the cube on screen is another one than the replay's own, however it got there: played through, stepped back in the
/// middle of a turn, or sent elsewhere by a click on the bar. With slices and wide moves, which slide. [Claude Opus 5.6, 2026-12-23]
#[test]
fn the_cube_shown_is_the_replays_wherever_it_is_sent() {
    use cubevision::replay::{Change, Playback};
    let turns: Vec<String> = "M U' r2 E' Rw' S f D2 M2 y Lw' B".split(' ').map(str::to_owned).collect();
    let times: Vec<f64> = (1..=turns.len()).map(|i| i as f64 * 300.0).collect();
    let replay = Replay::of(Cube::solved().apply(SCRAMBLE), turns, times);
    let mut play = Playback::new(&replay);
    let mut cube = cube_view::CubeView::new(replay.cube_at(0));
    let follow = |cube: &mut cube_view::CubeView, change: Change| match change {
        Change::Nothing => {}
        Change::Play(turns) => replay.turns[turns].iter().for_each(|turn| cube.play(turn)),
        Change::Set(made) => cube.set(replay.cube_at(made)),
    };
    let (mut now, mut slid) = (0.0, 0);
    let mut frame = |play: &mut Playback, cube: &mut cube_view::CubeView, change: Option<Change>| {
        now += 1.0 / 60.0;
        let change = change.unwrap_or_else(|| play.tick(&replay, 1.0 / 60.0));
        follow(cube, change);
        slid += usize::from(cube.advance(now).is_some_and(|turning| turning.layers[1]));
        // Once what it was handed is played, and at once for the cube it will be
        assert_eq!(cube.cube().stickers(), replay.cube_at(play.made).stickers(), "after {} turns", play.made);
    };
    for i in 0..400 {
        let change = match i {
            // In the middle of a turn: back, on, back twice, then to a place far ahead and one behind
            60 | 90 | 91 => Some(play.step(&replay, false)),
            62 | 63 => Some(play.step(&replay, true)),
            100 => Some(play.seek(&replay, 2500.0)),
            120 => Some(play.seek(&replay, 700.0)),
            _ => None,
        };
        play.playing |= matches!(i, 75 | 95 | 121);
        frame(&mut play, &mut cube, change);
    }
    assert!(play.made == replay.len() && !cube.busy(), "{} turns made", play.made);
    assert!(slid > 40, "slices and wide moves turned on {slid} frames only");
}

#[test]
fn a_result_for_another_scramble_is_not_given_as_a_solve() {
    let result = analyze_readings(&frames(), SCRAMBLE, &AnalyzeOptions::default()).unwrap();
    let given = cubevision::json::result(&result, false);
    assert_eq!(given["scrambleMismatch"], false);
    assert!(given["moves"].as_array().unwrap().len() >= 8 && given["solution"].is_string() && given["reconstruction"]["steps"].is_array());
    let withheld = cubevision::json::result(&result, true);
    assert_eq!(withheld["scrambleMismatch"], true);
    for invented in ["solution", "moves", "reconstruction", "rotations", "gaps"] {
        assert!(withheld[invented].is_null(), "{invented} is given: {}", withheld[invented]);
    }
    // What was measured stays
    assert!(withheld["agreement"].is_number() && withheld["frames"].is_number() && withheld["solved"].is_boolean());
}

#[test]
fn another_scramble_is_told_from_a_solve_hard_to_follow() {
    // The video's own scramble: solved, no mismatch
    let own = analyze_readings(&frames(), SCRAMBLE, &AnalyzeOptions::default()).unwrap();
    assert!(own.solved && !cubevision::json::mismatch(&own));
    assert!(cubevision::json::start_agreement(&own).unwrap() > 0.9);
    // Another scramble: the cube it gives is not the one the first frames show
    let other = analyze_readings(&frames(), "F R U B2 D' L F2", &AnalyzeOptions::default()).unwrap();
    assert!(!other.solved);
    assert!(cubevision::json::mismatch(&other), "start {:?}, whole {}", cubevision::json::start_agreement(&other), other.agreement);
}

fn solve() -> cube_decode::reconstruct::Reconstruction {
    use cube_decode::reconstruct::{Phase, Reconstruction, Split};
    let split = |phase, end: f64, duration: f64, moves, alg: &str| Split { phase, end, duration, recognition: 0.0, moves, alg: alg.into() };
    Reconstruction {
        moves: 9,
        tps: 3.0,
        time: 3000.0,
        splits: vec![
            split(Phase::Cross, 1000.0, 1000.0, 4, "x2 R U R' F"),
            split(Phase::Oll, 2200.0, 1200.0, 3, "R U R'"),
            split(Phase::Pll, 3000.0, 800.0, 2, "U2 R2 "),
        ],
        solution: String::new(),
        pause: 0.0,
        start: 5000.0,
    }
}

#[test]
fn the_stages_follow_each_other_on_the_videos_clock() {
    let stages = cubevision::replay::stages(&solve());
    let spans: Vec<(&str, f64, f64, u32)> = stages.iter().map(|s| (s.name(), s.from, s.to, s.moves)).collect();
    assert_eq!(spans, [("Cross", 5000.0, 6000.0, 4), ("OLL", 6000.0, 7200.0, 3), ("PLL", 7200.0, 8000.0, 2)]);
}

#[test]
fn a_solve_is_written_with_its_scramble_and_its_stages() {
    let text = cubevision::replay::written(" R U F ", &solve());
    assert_eq!(
        text,
        "Scramble: R U F\n\nx2 R U R' F // Cross (1.00 s)\nR U R' // OLL (1.20 s)\nU2 R2 // PLL (0.80 s)\n\n9 moves in 3.00 s, 3.00 turns a second\nNo pauses of 0.5 s or more (read by cubevision)\n"
    );
}

/// Breaks if a stage made along with an earlier one is shown as one of its own, with no moves and no time; if a stage with
/// moves loses its line; or if the pauses drawn are not those added up. The example has two pairs made with its cross.
/// [Claude Opus 5.6, 2026-12-23]
#[test]
fn the_time_spent_still_and_the_stages_made_together_are_told() {
    use cubevision::replay::{finished_with, pauses, stages, stillness, written};
    let example = cubevision::example::shown().result;
    let solve = &example.reconstruction;
    let stages = stages(solve);
    let with: Vec<Option<&str>> = (0..stages.len()).map(|i| finished_with(&stages, i).map(|stage| stage.name())).collect();
    assert_eq!(with, [None, Some("Cross"), Some("Cross"), None, None, None, None]);
    let text = written(cubevision::example::SCRAMBLE, solve);
    assert!(text.contains("// Cross + Pair 1 + Pair 2 (0.67 s)\n") && text.contains("// Pair 3 (4.20 s)\n"), "{text}");
    assert!(!text.contains("(0.00 s)"), "{text}");
    let times: Vec<f64> = example.timed.iter().map(|turn| turn.t).collect();
    let pauses = pauses(&times);
    assert_eq!(pauses.first(), Some(&(2867.0, 4100.0)));
    assert!((pauses.iter().map(|(from, to)| to - from).sum::<f64>() - solve.pause).abs() < 1e-6);
    assert_eq!(stages[3].still, 4100.0 - 2867.0);
    assert_eq!(stillness(solve), format!("Paused for {:.2} s ({:.0} %)", solve.pause / 1000.0, solve.pause / 106.0));
    assert!(text.contains(&stillness(solve)));
    // On the screen too
    let mut rig = Rig::of(cubevision::example::shown());
    rig.frame(0.0, None);
    let words = rig.frame(0.01, None).1;
    for said in [stillness(solve).as_str(), "with", "1.23 s pause"] {
        assert!(words.lines().any(|line| line == said), "{said} is not shown:\n{words}");
    }
    assert!(!words.lines().any(|line| line == "0 moves"), "{words}");
}

/// Breaks if the link does not hold the whole solve: its scramble, then its moves, must end on a solved cube once read back,
/// held as it was scrambled. That Twizzle opens it is not tried here. [Claude Opus 5.6, 2026-12-23]
#[test]
fn a_link_holds_the_whole_solve() {
    use cubevision::replay::link;
    let example = cubevision::example::shown().result.reconstruction;
    let decoded = |part: &str| {
        let mut bytes = Vec::new();
        let mut rest = part.bytes();
        while let Some(byte) = rest.next() {
            bytes.push(match byte {
                b'+' => b' ',
                b'%' => u8::from_str_radix(&String::from_utf8(rest.by_ref().take(2).collect()).unwrap(), 16).unwrap(),
                other => other,
            });
        }
        String::from_utf8(bytes).unwrap()
    };
    let whole = link("", cubevision::example::SCRAMBLE, &example);
    let (setup, alg) = whole.strip_prefix("https://alpha.twizzle.net/edit/?setup-alg=").unwrap().split_once("&alg=").unwrap();
    let plain = |text: &str| text.bytes().all(|b| b.is_ascii_alphanumeric() || b"+%-._".contains(&b));
    assert!(plain(setup) && plain(alg), "a sign that would cut the link: {whole}");
    assert_eq!(decoded(setup), cubevision::example::SCRAMBLE);
    let alg = decoded(alg);
    assert!(alg.starts_with("z2 D2 L R2 F' L' F' // Cross + Pair 1 + Pair 2\n"), "{alg}");
    let moves: Vec<&str> = alg.lines().map(|line| line.split("//").next().unwrap()).collect();
    let end = cube_core::Cube::solved().apply(&decoded(setup)).apply(&moves.join(" "));
    assert!(end.colors().chunks(9).all(|face| face.iter().all(|colour| *colour == face[0])), "it does not end solved: {alg}");
    // Held otherwise to scramble: turned that way first
    assert!(link("x2", "R U'", &solve()).contains("?setup-alg=x2+R+U%27&alg=x2+R+U+R%27+F+%2F%2F+Cross%0A"));
}

/// The replay's screen of the solve above, drawn without a window
struct Rig {
    ctx: egui::Context,
    screen: ReplayScreen,
    time: f64,
    size: egui::Vec2,
    /// What the last frame drew
    drawn: Vec<egui::epaint::ClippedShape>,
}

impl Rig {
    fn new() -> Self {
        let result = analyze_readings(&frames(), SCRAMBLE, &AnalyzeOptions::default()).unwrap();
        let shown = Shown {
            // Not there: the screen says so in the picture's place and shows the rest
            video: Some(std::env::temp_dir().join(format!("cubevision-{}-no-such-video.mp4", std::process::id()))),
            title: "solve.mp4".into(),
            scramble: SCRAMBLE.into(),
            device: "CPU".into(),
            ms_per_frame: Some(29.4),
            mirrored: false,
            warning: None,
            result,
            about: String::new(),
            snapshot: Snapshot::default(),
        };
        Rig::of(shown)
    }

    fn of(shown: Shown) -> Self {
        let ctx = egui::Context::default();
        cubevision::theme::install(&ctx);
        let screen = ReplayScreen::new(shown, Default::default(), &ctx);
        Rig { ctx, screen, time: 0.0, size: egui::vec2(1240.0, 900.0), drawn: Vec::new() }
    }

    /// A frame `after` seconds later in which `key` is pressed: what the screen asks for, and its words
    fn frame(&mut self, after: f64, key: Option<egui::Key>) -> (Next, String) {
        self.time += after;
        let press = |key| egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() };
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, self.size)),
            time: Some(self.time),
            events: key.map(press).into_iter().collect(),
            ..Default::default()
        };
        let mut next = Next::Stay;
        let drawn = self.ctx.run(input, |ctx| next = self.screen.show(ctx));
        let mut words = String::new();
        drawn.shapes.iter().for_each(|clipped| text(&clipped.shape, &mut words));
        self.drawn = drawn.shapes;
        (next, words)
    }
}

/// The text of a shape and of those it holds
fn text(shape: &egui::Shape, out: &mut String) {
    match shape {
        egui::Shape::Text(text) => {
            out.push_str(text.galley.text());
            out.push('\n');
        }
        egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| text(shape, out)),
        _ => {}
    }
}

/// Breaks if the replay does not tell which engine read the video and how long a frame took, or a video that cannot be
/// opened takes the rest of the screen with it. [Claude Opus 5.6, 2026-12-22]
#[test]
fn the_replay_tells_the_engine_and_the_time_per_frame() {
    let mut rig = Rig::new();
    rig.frame(0.0, None);
    // The video is opened in a thread of its own: its failure comes a moment later
    let since = std::time::Instant::now();
    let words = loop {
        let (_, words) = rig.frame(0.01, None);
        if words.contains("Can't show the video") {
            break words;
        }
        assert!(since.elapsed().as_secs() < 20, "the video's failure is not said:\n{words}");
        std::thread::sleep(std::time::Duration::from_millis(10));
    };
    for said in ["Models on CPU: 29 ms a frame read", "solve.mp4", SCRAMBLE, "Copy the solve"] {
        assert!(words.contains(said), "{said} is not shown:\n{words}");
    }
}

/// Breaks if Space does not start and stop the replay, or Escape does not lead home. [Claude Opus 5.6, 2026-12-22]
#[test]
fn the_replay_obeys_its_keys() {
    let mut rig = Rig::new();
    let button = |words: &str| words.lines().find(|line| ["Play", "Pause", "Play again"].contains(line)).map(str::to_owned);
    let before = button(&rig.frame(0.0, None).1).expect("a button to play");
    rig.frame(0.01, Some(egui::Key::Space));
    let after = button(&rig.frame(0.01, None).1).expect("a button to play");
    assert_ne!(before, after);
    rig.frame(0.01, Some(egui::Key::Space));
    assert_eq!(button(&rig.frame(0.01, None).1), Some(before), "Space again stops it");
    assert_eq!(rig.frame(0.01, None).0, Next::Stay);
    assert_eq!(rig.frame(0.01, Some(egui::Key::Escape)).0, Next::Home);
}

/// The solve's time shown under the replay ("0.42", next to "of 0.33 s")
fn shown_time(words: &str) -> f64 {
    let lines: Vec<&str> = words.lines().collect();
    let of = lines.iter().position(|line| line.starts_with("of ") && line.ends_with(" s")).expect("the solve's time");
    let near = [of.checked_sub(1), Some(of + 1)].into_iter().flatten();
    near.filter_map(|i| lines.get(i)?.parse().ok()).next().unwrap_or_else(|| panic!("no time shown:\n{words}"))
}

/// Breaks if End and Home do not lead to the solve's end and start, or the keys are not told on the screen. [Claude Opus 5.6, 2026-12-22]
#[test]
fn the_replay_goes_to_its_ends_and_tells_its_keys() {
    let mut rig = Rig::new();
    rig.frame(0.0, None);
    rig.frame(0.01, Some(egui::Key::End));
    let end = rig.frame(0.001, None).1;
    let whole = format!("of {:.2} s", shown_time(&end));
    assert!(shown_time(&end) > 0.2 && end.lines().any(|line| line == whole), "{whole} is not the solve's time:\n{end}");
    rig.frame(0.01, Some(egui::Key::Home));
    let start = rig.frame(0.001, None).1;
    assert_eq!(shown_time(&start), 0.0, "{start}");
    for told in ["Space", "play", "Left Right", "Up Down", "speed", "the ends", "leave"] {
        assert!(start.contains(told), "{told} is not told:\n{start}");
    }
}

/// Breaks if the example needs a video, tells of frames nobody read, or does not show its stages. [Claude Opus 5.6, 2026-12-22]
#[test]
fn the_example_plays_without_a_video() {
    let mut rig = Rig::of(cubevision::example::shown());
    rig.frame(0.0, None);
    std::thread::sleep(std::time::Duration::from_millis(100));
    let words = rig.frame(0.01, None).1;
    for said in [cubevision::example::ABOUT, "10.60", "40 moves", "OLL", "PLL", "Example"] {
        assert!(words.contains(said), "{said} is not shown:\n{words}");
    }
    for said in ["show the video", "Frames read", "Models on", "Stickers that match"] {
        assert!(!words.contains(said), "{said} is said of the example:\n{words}");
    }
}

/// Breaks if the list of moves does not follow the replay in the smallest window, where it does not fit: the move being
/// made was out of view. [Claude Opus 5.6, 2026-12-23]
#[test]
fn the_list_follows_the_move_being_made() {
    let shown = |shape: &egui::epaint::ClippedShape, words: &str| matches!(&shape.shape, egui::Shape::Text(t) if t.galley.text() == words);
    // At its size from the start, then made that small once the replay is at its end
    for before in [egui::vec2(900.0, 600.0), egui::vec2(1240.0, 900.0)] {
        let mut rig = Rig::of(cubevision::example::shown());
        rig.size = before;
        rig.frame(0.0, None);
        rig.frame(0.01, Some(egui::Key::End));
        rig.frame(0.1, None);
        rig.size = egui::vec2(900.0, 600.0);
        // The list slides there
        (0..20).for_each(|_| drop(rig.frame(0.1, None)));
        // The solve's last move, the last "U2" drawn: whole, inside the part of the list that shows
        let last = rig.drawn.iter().rfind(|shape| shown(shape, "U2")).expect("the last move is drawn");
        let at = last.shape.visual_bounding_rect();
        assert!(last.clip_rect.contains_rect(at), "the last move, {at:?}, is out of what shows, {:?}", last.clip_rect);
        // On one line: a column too narrow broke the word
        let moves = rig.drawn.iter().find(|shape| shown(shape, "10 moves")).expect("a stage's moves");
        assert!(moves.shape.visual_bounding_rect().height() < 20.0, "{:?}", moves.shape.visual_bounding_rect());
    }
}
