mod common;

use common::*;

#[test]
fn fixtures_load() {
    let videos = video_fixtures();
    assert_eq!(videos.len(), 4);
    for (name, v) in &videos {
        assert!(v["scramble"].as_str().is_some_and(|s| !s.is_empty()), "{name}");
        let frames = frames(&v["frames"]);
        assert!(frames.len() >= 100, "{name}: {} frames", frames.len());
        assert!(frames.iter().any(|f| !f.faces.is_empty()), "{name}");
    }
    let solves = fixture("random.json");
    assert_eq!(solves["solves"].as_array().unwrap().len(), 20);
    for s in solves["solves"].as_array().unwrap() {
        assert!(!readings(&s["readings"]).is_empty());
    }
}

use cube_decode::decode::{DecodeOptions, decode_solve};
use cube_decode::state::solved_state;

#[test]
fn random_decodes_match_typescript() {
    for (k, solve) in fixture("random.json")["solves"].as_array().unwrap().iter().enumerate() {
        let got = decode_solve(&state(&solve["start"]), &readings(&solve["readings"]), &DecodeOptions::default());
        same_decode(&format!("solve {k}"), &got, &solve["decode"]);
    }
}

#[test]
fn video_decodes_match_typescript() {
    for (name, v) in video_fixtures() {
        let start = cube_decode::state::state_of(&cube_core::Cube::solved().apply(v["scramble"].as_str().unwrap()));
        let got = decode_solve(&start, &readings(&v["readings"]), &DecodeOptions::default());
        same_decode(&name, &got, &v["decode"]);
    }
}

#[test]
fn no_reading_gives_no_move() {
    let solved = solved_state();
    let scrambled = cube_decode::state::state_of(&cube_core::Cube::solved().apply("R U F"));
    let blind = cube_decode::Reading {
        from: 0.0,
        to: 30.0,
        faces: vec![cube_decode::FaceReading { center: 0, stickers: [None; 9], rotation: None }],
        moved: None,
    };
    for start in [solved, scrambled] {
        for readings in [vec![], vec![blind.clone()]] {
            let got = decode_solve(&start, &readings, &DecodeOptions::default());
            assert!(got.search.moves.is_empty());
            assert!(got.gaps.is_empty());
            // explain() of nothing kept: never "solved", as decodeSolve
            assert!(!got.search.solved);
        }
    }
}

#[test]
fn a_long_video_decodes() {
    let (_, v) = video_fixtures().remove(0);
    let one = readings(&v["readings"]);
    let span = one.last().unwrap().to + 100.0;
    let mut long = Vec::new();
    for round in 0.. {
        for r in &one {
            if long.len() == 3000 {
                break;
            }
            long.push(cube_decode::Reading { from: r.from + round as f64 * span, to: r.to + round as f64 * span, ..r.clone() });
        }
        if long.len() == 3000 {
            break;
        }
    }
    let start = cube_decode::state::state_of(&cube_core::Cube::solved().apply(v["scramble"].as_str().unwrap()));
    let begun = std::time::Instant::now();
    let got = decode_solve(&start, &long, &DecodeOptions::default());
    assert_eq!(got.search.path.len(), 3000);
    // The time limit is a guard against a blowup, so it is checked in release builds off CI only.
    // Why: the whole video still decodes on CI (the coverage stays), but shared CI runners are not steady: macOS took
    // 190 s and 200 s against 180 s on two PRs that did not touch cube-decode. [Claude Sonnet 5.5, 2026-12-22]
    if !cfg!(debug_assertions) && std::env::var_os("CI").is_none() {
        // A guard against a blowup: 84 s alone on an i5-12400F, the video repeated (each round back to the scramble)
        assert!(begun.elapsed().as_secs() < 180, "{:?}", begun.elapsed());
    }
}

#[test]
fn readings_back_in_time_do_not_panic() {
    let solves = fixture("random.json");
    let mut rs = readings(&solves["solves"][0]["readings"]);
    // Every other reading moved before the one before it
    for k in (1..rs.len()).step_by(2) {
        rs[k].from -= 500.0;
        rs[k].to -= 500.0;
    }
    let got = decode_solve(&state(&solves["solves"][0]["start"]), &rs, &DecodeOptions::default());
    assert_eq!(got.search.path.len(), rs.len());
}

#[test]
fn readings_ending_before_the_last_decode_as_typescript() {
    // Such a reading weighs less than nothing: nothing may be left out on the strength of how well it could be read. The ninth
    // breaks when the search ends in the middle of a state's sequences. [Claude Opus 5.6, 2026-12-25]
    for (k, solve) in fixture("backwards.json")["solves"].as_array().unwrap().iter().enumerate().take(9) {
        let got = decode_solve(&state(&solve["start"]), &readings(&solve["readings"]), &DecodeOptions::default());
        same_decode(&format!("solve {k}"), &got, &solve["decode"]);
    }
}

/// Breaks if the moves depend on how many processors share the work, or on whether a graphics card does it (where there is one):
/// a video would be read otherwise on another computer. With a stretch left out as well, which is joined across the gap.
/// [Claude Opus 5.6, 2026-12-25]
#[test]
fn any_number_of_processors_and_the_graphics_card_find_the_same() {
    let (_, video) = video_fixtures().remove(3);
    let start = cube_decode::state::state_of(&cube_core::Cube::solved().apply(video["scramble"].as_str().unwrap()));
    let whole = readings(&video["readings"]);
    let half = whole.len() / 2;
    let holed = [&whole[..half - 6], &whole[half + 6..]].concat();
    for (name, readings) in [("whole", whole), ("holed", holed)] {
        let with = |threads| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| decode_solve(&start, &readings, &DecodeOptions { gpu: false, ..DecodeOptions::default() }))
        };
        let alone = with(1);
        assert!(!alone.search.moves.is_empty(), "{name}");
        [2, 5].into_iter().for_each(|threads| assert_eq!(with(threads), alone, "{name}, {threads} processors"));
        assert_eq!(decode_solve(&start, &readings, &DecodeOptions::default()), alone, "{name}, the graphics card");
    }
}
