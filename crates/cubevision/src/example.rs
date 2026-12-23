//! What: a solve that comes with the program, to see the replay without a camera, a video or the models. Why: on a first
//! start there was nothing to look at before 70 MB of models and a filmed solve were at hand. [Claude Opus 5.6, 2026-12-22]

use cube_core::Cube;
use cube_decode::pipeline::VisionResult;
use cube_decode::present::present_solve;
use cube_decode::reading::TimedMove;
use cube_decode::reconstruct::reconstruct;

use crate::replay_window::Shown;
use crate::window::Snapshot;

pub const SCRAMBLE: &str = "D2 F2 D F D F' D' F' D' F' D F' R F' R' Fw D F D' Fw' F D2 F' D2 R' D' R R D R' D' R D R' D' F R F L2 R' U2";

/// Each turn and when it ends, ms: what the decoder found in one of its rendered test videos (synth-23-022)
const TURNS: [(&str, f64); 40] = [
    ("U2", 2200.0),
    ("R", 2300.0),
    ("L2", 2467.0),
    ("F'", 2567.0),
    ("R'", 2700.0),
    ("F'", 2867.0),
    ("D", 4100.0),
    ("R", 4300.0),
    ("D'", 4667.0),
    ("R'", 4800.0),
    ("D", 4967.0),
    ("R", 5200.0),
    ("D'", 5750.0),
    ("R2", 6733.0),
    ("D", 6933.0),
    ("R", 7067.0),
    ("D2", 7367.0),
    ("F", 7434.0),
    ("D2", 8033.0),
    ("F'", 8067.0),
    ("B", 8567.0),
    ("R", 8700.0),
    ("F'", 8867.0),
    ("R'", 9033.0),
    ("B'", 9200.0),
    ("R", 9367.0),
    ("F", 9567.0),
    ("R'", 9600.0),
    ("F", 10333.0),
    ("D'", 10533.0),
    ("F", 10633.0),
    ("D", 10867.0),
    ("F", 11000.0),
    ("D", 11167.0),
    ("F", 11367.0),
    ("D'", 11467.0),
    ("F'", 11600.0),
    ("D'", 12267.0),
    ("F2", 12567.0),
    ("D2", 12800.0),
];

/// Said at the foot of the replay, in place of what was measured while reading
pub const ABOUT: &str = "This example comes with cubevision. It was read from a computer-made video of a solve";

/// The example as its replay shows it. What a video alone gives (its frames, the cube's orientation) is left empty.
pub fn shown() -> Shown {
    let start = Cube::solved().apply(SCRAMBLE);
    let timed: Vec<TimedMove> = TURNS.iter().map(|&(token, t)| TimedMove { token: token.to_owned(), t }).collect();
    let tokens: Vec<String> = timed.iter().map(|turn| turn.token.clone()).collect();
    let notation = present_solve(&start, &tokens, None);
    let result = VisionResult {
        reconstruction: reconstruct(&start, &timed, Some(&notation)),
        timed,
        agreement: 1.0,
        solved: true,
        read_frames: 0,
        frames: 0,
        hold: String::new(),
        orientation: None,
        notation,
        gaps: Vec::new(),
        frame_agreement: Vec::new(),
    };
    Shown {
        video: None,
        title: "Example".to_owned(),
        scramble: SCRAMBLE.to_owned(),
        device: String::new(),
        ms_per_frame: None,
        mirrored: false,
        warning: None,
        result,
        snapshot: Snapshot::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::replay::Replay;

    /// Breaks if the example no longer ends on a solved cube, or its stages, times and moves are not those the decoder
    /// gives for the video it comes from. [Claude Opus 5.6, 2026-12-22]
    #[test]
    fn the_example_is_the_solve_found_in_its_video() {
        let example = shown();
        let replay = Replay::new(SCRAMBLE, &example.result);
        assert!(replay.cube_at(replay.len()).colors().chunks(9).all(|face| face.iter().all(|c| *c == face[0])));
        let fixture = include_str!("../../cube-decode/tests/fixtures/videos/synth-23-022.json");
        let fixture: serde_json::Value = serde_json::from_str(fixture).unwrap();
        let (found, made) = (&fixture["result"]["reconstruction"], &example.result.reconstruction);
        assert_eq!(fixture["scramble"].as_str(), Some(SCRAMBLE));
        let turns = fixture["result"]["timed"].as_array().unwrap().iter();
        assert!(turns.map(|turn| (turn["move"].as_str().unwrap(), turn["t"].as_f64().unwrap())).eq(TURNS), "the turns and their times");
        assert_eq!((found["moves"].as_u64(), found["time"].as_f64()), (Some(u64::from(made.moves)), Some(made.time)));
        assert_eq!(found["solution"].as_str(), Some(made.solution.as_str()));
        let stages = |i: usize| (made.splits[i].duration, made.splits[i].alg.as_str());
        for (i, split) in found["splits"].as_array().unwrap().iter().enumerate() {
            assert_eq!((split["duration"].as_f64().unwrap(), split["alg"].as_str().unwrap()), stages(i));
        }
    }
}
