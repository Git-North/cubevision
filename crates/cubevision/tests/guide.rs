//! The guide without a window: a cube solved, followed turn by turn as a camera would tell it, led back after a wrong turn,
//! and gone through by hand; and what its panel says and where a click leads. [Claude Opus 5.6, 2026-12-24]

use std::time::{Duration, Instant};

use cube_core::Cube;
use cube_decode::reading::State;
use cube_solve::follow::Place;
use cube_teach::map::TURNS;
use cube_view::CubeView;
use cubevision::choices::Method;
use cubevision::guide::{Guide, in_words};
use cubevision::window::{Next, Screen};
use eframe::egui;

#[path = "common/rig.rs"]
mod rig;
use rig::Rig;

const MIX: &str = "R U2 F' L D B2 R' F U L2 D' B";

/// Waits for the search, a minute at most. [Claude Opus 5.6, 2026-12-24]
fn wait(guide: &mut Guide, enough: impl Fn(&Guide) -> bool) {
    let since = Instant::now();
    while !enough(guide) {
        guide.heed();
        // Only a hang takes so long: the tables take a minute where the tests are measured. [Claude Opus 5.6, 2026-12-26]
        assert!(since.elapsed() < Duration::from_secs(300), "no answer: {}", guide.standing());
        std::thread::sleep(Duration::from_millis(3));
    }
}

/// A guide with the algorithms a beginner has, and its solution of a cube. [Claude Opus 5.6, 2026-12-24]
fn with_algorithms(camera: bool, cube: &Cube, ctx: &egui::Context) -> Guide {
    let mut guide = Guide::new(None, camera);
    guide.choices.method = Method::Algorithms;
    if camera {
        guide.follow(&cube.colors(), 0.0, ctx);
    } else {
        guide.solve(&cube.colors(), ctx);
    }
    wait(&mut guide, |guide| guide.plan().is_some());
    guide
}

/// Breaks if the first solution is not there at once, is not replaced by a shorter one, or the shortest is not told as that.
/// [Claude Opus 5.6, 2026-12-24]
#[test]
fn the_shortest_solution_is_found_and_told() {
    let ctx = egui::Context::default();
    let mut guide = Guide::new(None, false);
    let cube = Cube::solved().apply("R U2 F' L D B2");
    guide.solve(&cube.colors(), &ctx);
    wait(&mut guide, |guide| !guide.searching());
    assert_eq!(guide.plan().map(|plan| plan.turns()), Some(6));
    assert_eq!(guide.standing(), "6 moves. There is no shorter solution");
    guide.solve(&Cube::solved().colors(), &ctx);
    wait(&mut guide, |guide| !guide.searching());
    assert_eq!((guide.standing().as_str(), guide.is_empty()), ("Your cube is solved", true));
    // A cube no turns lead to: why
    let mut twisted = Cube::solved().colors();
    [(8, 1), (9, 2), (20, 0)].iter().for_each(|&(sticker, colour)| twisted[sticker] = colour);
    guide.solve(&twisted, &ctx);
    assert!(guide.told.as_ref().is_some_and(|told| told.contains("twisted")) && guide.plan().is_none());
}

/// Breaks if a cube turned as the plan says is not followed to its end, or the turn shown on the cube is not the one the plan
/// has next. [Claude Opus 5.6, 2026-12-24]
#[test]
fn a_cube_is_led_to_its_end() {
    let ctx = egui::Context::default();
    let mut cube = Cube::solved().apply(MIX);
    let mut guide = with_algorithms(true, &cube, &ctx);
    let faces: Vec<u8> = guide.plan().unwrap().steps.iter().flat_map(|step| step.faces()).collect();
    let mut time = 0.0;
    for (i, &face) in faces.iter().enumerate() {
        assert!(!guide.finished(), "{i}");
        let (side, layers, quarters) = guide.hint().expect("a turn to show");
        if layers == [true, false, false] {
            let amount = ["", "2", "'"][if quarters < 0.0 { 2 } else { quarters as usize - 1 }];
            // Its colour's side as it is: with the next turn of a face made, the plan goes on
            let shown = format!("{}{amount}", cube_core::FACES[side]);
            assert_eq!(shown, TURNS[face as usize], "{i}");
        }
        time += 0.5;
        cube = cube.apply(TURNS[face as usize]);
        guide.follow(&cube.colors(), time, &ctx);
        assert!(matches!(guide.place(), Place::At(_) | Place::Within(..)), "{i}: {:?}", guide.place());
    }
    assert_eq!(cube, Cube::solved());
    assert!(guide.finished() && guide.hint().is_none());
    // Mixed again, it is another cube, and that is no fault of its cuber's
    cube = cube.apply("R");
    guide.follow(&cube.colors(), time + 0.5, &ctx);
    assert_eq!(guide.place(), &Place::Lost);
    guide.follow(&cube.colors(), time + 2.0, &ctx);
    wait(&mut guide, |guide| guide.plan().is_some_and(|plan| plan.turns() == 1));
    assert!(!guide.anew);
}

/// Breaks if a wrong turn is not noticed or its way back does not lead back, or if a cube far off keeps its old plan.
/// [Claude Opus 5.6, 2026-12-24]
#[test]
fn a_wrong_turn_is_led_back_and_a_lost_cube_gets_a_new_plan() {
    let ctx = egui::Context::default();
    let cube = Cube::solved().apply(MIX);
    let mut guide = with_algorithms(true, &cube, &ctx);
    let first = guide.plan().unwrap().steps[0].faces().next().unwrap();
    // A face that is neither the next nor opposite to it
    let wrong = (0..18u8).find(|m| m / 3 % 3 != first / 3 % 3).unwrap();
    let off = cube.apply(TURNS[wrong as usize]);
    guide.follow(&off.colors(), 1.0, &ctx);
    let Place::Off(0, back) = guide.place().clone() else { panic!("{:?}", guide.place()) };
    assert_eq!(off.apply(TURNS[back[0] as usize]), cube);
    assert_eq!((guide.mend().len(), guide.hint().map(|hint| hint.0)), (1, Some(wrong as usize / 3)));
    // Put right, the plan goes on
    guide.follow(&cube.colors(), 1.5, &ctx);
    assert_eq!((guide.place(), guide.mend().len()), (&Place::At(0), 0));
    let far = cube.apply("B D2 B R2 F L2 U B' D");
    guide.follow(&far.colors(), 2.0, &ctx);
    let old = guide.plan().cloned();
    assert_eq!((guide.place(), guide.hint()), (&Place::Lost, None));
    guide.follow(&far.colors(), 2.5, &ctx);
    assert_eq!(guide.plan().cloned(), old, "not while it is still being turned");
    guide.follow(&far.colors(), 4.0, &ctx);
    wait(&mut guide, |guide| guide.plan().is_some());
    assert!(guide.anew && guide.plan().cloned() != old);
}

/// Breaks if, without a camera, a turn made or taken back is not the one the cube on screen makes, if that cube does not lie as
/// the step says, or if it does not end solved. [Claude Opus 5.6, 2026-12-24]
#[test]
fn a_solution_is_gone_through_by_hand() {
    let ctx = egui::Context::default();
    let mut guide = with_algorithms(false, &Cube::solved().apply(MIX), &ctx);
    let mut view = CubeView::new(Cube::solved());
    guide.dress(&mut view);
    let start = view.cube();
    assert!(!view.busy() && view.hint.is_some());
    // White is the cross, so it lies at the bottom from the first turn
    assert_eq!(start.color(3, 1, 1), 0);
    assert!(guide.holding().unwrap().starts_with("Hold the cube with yellow on top"));
    let mut time = 0.0;
    let mut settle = |view: &mut CubeView| {
        while view.busy() {
            time += 0.05;
            view.advance(time);
        }
    };
    guide.next();
    guide.dress(&mut view);
    assert!(view.busy());
    guide.back();
    guide.dress(&mut view);
    settle(&mut view);
    guide.dress(&mut view);
    assert_eq!(view.cube(), start, "a turn and back");
    for _ in 0..guide.len() {
        guide.next();
        guide.dress(&mut view);
        settle(&mut view);
        guide.dress(&mut view);
    }
    assert!(guide.finished() && view.hint.is_none());
    assert!(view.cube().colors().chunks(9).all(|side| side.iter().all(|c| *c == side[0])));
    guide.next();
    assert_eq!(guide.made(), guide.len());
}

/// The guide's panel as a screen of its own. [Claude Opus 5.6, 2026-12-24]
struct Alone(Guide);

impl Screen for Alone {
    /// The panel, as wide as the live mode has it in the smallest window. [Claude Opus 5.6, 2026-12-24]
    fn show(&mut self, ctx: &egui::Context) -> Next {
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.set_max_width(350.0);
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| self.0.panel(ui));
        });
        Next::Stay
    }
}

/// Breaks if the panel does not say what step it is, how to hold the cube or which turn comes next, if a switch does not work,
/// or if its texts do not fit or cannot be read. [Claude Opus 5.6, 2026-12-24]
#[test]
fn the_panel_teaches_and_its_switches_work() {
    let ctx = egui::Context::default();
    let mut rig = Rig::new(Alone(with_algorithms(false, &Cube::solved().apply(MIX), &ctx)));
    let steps = rig.screen.0.plan().unwrap().steps.len();
    for said in ["free", &format!("Step 1 of {steps}: Cross"), "Puts the four white edges on the bottom", "yellow on top", "Turn the "] {
        assert!(rig.says(said), "{said} is not said: {:?}", rig.all());
    }
    rig.fits("the panel");
    // A click on a move goes there
    let last = rig.screen.0.len() - 1;
    rig.screen.0.go(last);
    rig.frame(Vec::new());
    assert!(rig.says(&format!("Step {steps} of {steps}")), "{:?}", rig.all());
    rig.screen.0.next();
    rig.frame(Vec::new());
    assert!(rig.says("Your cube is solved"));
    rig.click("Teacher");
    assert!(!rig.says("Your cube is solved") && !rig.screen.0.choices.teach);
    // Too few free moves: said, with a way out
    rig.screen.0.go(0);
    rig.screen.0.choices.allowed.free = 0;
    rig.screen.0.changed(&ctx);
    wait(&mut rig.screen.0, |guide| guide.needs_free().is_some());
    rig.frame(Vec::new());
    rig.frame(Vec::new());
    assert!(rig.says("No solution without free moves was found"), "{:?}", rig.all());
    rig.fits("no solution");
    // The cube asked about is still the one drawn
    let mut view = CubeView::new(Cube::solved());
    rig.screen.0.dress(&mut view);
    assert_eq!((view.cube().colors(), view.hint), (Cube::solved().apply(MIX).colors(), None));
    let needed = rig.screen.0.needs_free().unwrap();
    rig.click(&format!("Allow {needed}"));
    wait(&mut rig.screen.0, |guide| guide.plan().is_some());
    assert_eq!(rig.screen.0.plan().unwrap().free(), needed);
    rig.click("Fewest moves");
    wait(&mut rig.screen.0, |guide| guide.plan().is_some());
    assert_eq!(rig.screen.0.choices.method, Method::Fewest);
}

/// Breaks if a set or a case cannot be switched off from the panel, or its solution goes on using it.
/// [Claude Opus 5.6, 2026-12-24]
#[test]
fn sets_and_cases_are_switched_from_the_panel() {
    let ctx = egui::Context::default();
    let mut rig = Rig::new(Alone(with_algorithms(false, &Cube::solved().apply(MIX), &ctx)));
    rig.click("Choose algorithms");
    for _ in 0..12 {
        rig.frame(Vec::new());
    }
    rig.fits("the sets");
    assert!(rig.says("F2L") && rig.says("PLL"), "{:?}", rig.all());
    rig.click("2 of 2 cases");
    for _ in 0..4 {
        rig.frame(Vec::new());
    }
    rig.click("None");
    assert!(rig.says("0 of 2 cases"), "{:?}", rig.all());
    assert_eq!(rig.screen.0.choices.allowed.without.len(), 2);
    rig.click("All");
    assert!(rig.screen.0.choices.allowed.without.is_empty());
    rig.click("PLL");
    assert!(rig.screen.0.choices.allowed.sets.contains("pll"));
    rig.click("PLL");
    assert!(!rig.screen.0.choices.allowed.sets.contains("pll"));
}

/// Breaks if a turn is told in words that mean another one. [Claude Opus 5.6, 2026-12-24]
#[test]
fn turns_are_told_in_words() {
    for (written, words) in [
        ("R", "Turn the right side clockwise."),
        ("U'", "Turn the top anticlockwise."),
        ("F2", "Turn the front side twice."),
        ("r", "Turn the right side and the layer next to it clockwise."),
        ("M", "Turn the middle layer the way the left side turns clockwise."),
        ("M2", "Turn the middle layer twice, the way the left side turns."),
        ("x'", "Turn the whole cube the way the right side turns anticlockwise."),
        ("y2", "Turn the whole cube twice, the way the top turns."),
        ("banana", ""),
    ] {
        assert_eq!(in_words(written), words, "{written}");
    }
}

/// The colours of a solved cube with two more red stickers. [Claude Opus 5.6, 2026-12-24]
fn eleven_reds() -> State {
    let mut look = Cube::solved().colors();
    (look[8], look[46]) = (1, 1);
    look
}

/// Breaks if a cube with other stickers is solved or drawn as the usual one. [Claude Opus 5.6, 2026-12-24]
#[test]
fn a_cube_with_other_stickers_is_solved_as_what_it_is() {
    let ctx = egui::Context::default();
    let kind = std::sync::Arc::new(cube_decode::kind::Kind::painted(&eleven_reds()));
    let mut guide = Guide::new(None, false);
    guide.set_kind(kind.clone());
    let mixed: State = Cube::solved().apply("R U2 F'").stickers().map(|s| kind.look[s as usize]);
    guide.solve(&mixed, &ctx);
    wait(&mut guide, |guide| !guide.searching());
    assert_eq!(guide.plan().map(|plan| plan.turns()), Some(3));
    let mut view = CubeView::new(Cube::solved());
    guide.dress(&mut view);
    assert_eq!(view.look, eleven_reds());
}
