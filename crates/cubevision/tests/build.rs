//! The cube builder used without a window, by its clicks and keys: a cube painted, told why it cannot be, solved and gone
//! through. [Claude Opus 5.6, 2026-12-24]

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use cube_core::Cube;
use cubevision::build_window::BuildScreen;
use cubevision::choices::Choices;
use cubevision::window::{Next, Screen};
use eframe::egui::{self, Event, Key, Pos2};

#[path = "common/rig.rs"]
mod rig;
use rig::Rig;

/// A choices file of a test's own. [Claude Opus 5.6, 2026-12-24]
fn file(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("cubevision-build-{name}-{}", std::process::id())).join("solving.json")
}

/// Where a text is drawn. [Claude Opus 5.6, 2026-12-24]
fn at(rig: &Rig<BuildScreen>, words: &str) -> Pos2 {
    rig.drawn.iter().find(|(text, _, _)| text == words).unwrap_or_else(|| panic!("{words}: {:?}", rig.all())).1.center()
}

/// What: a side's sticker clicked on the unfolded cube: so many to the right of its middle and so many down. The cells are as
/// far apart as a third of two neighbouring middles, the gap between sides left out. [Claude Opus 5.6, 2026-12-24]
fn paint(rig: &mut Rig<BuildScreen>, side: &str, right: f32, down: f32) {
    let cell = (at(rig, "Right").x - at(rig, "Front").x) / 3.2;
    let pos = at(rig, side) + egui::vec2(right, down) * cell;
    let button = |pressed| Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
    rig.frame(vec![Event::PointerMoved(pos), button(true)]);
    rig.frame(vec![button(false)]);
    rig.frame(Vec::new());
}

/// Frames drawn until these words are there. [Claude Opus 5.6, 2026-12-24]
fn wait(rig: &mut Rig<BuildScreen>, words: &str) {
    let since = Instant::now();
    while !rig.says(words) {
        // Only a hang takes so long: the tables take a minute where the tests are measured. [Claude Opus 5.6, 2026-12-26]
        assert!(since.elapsed() < Duration::from_secs(300), "{words} never came: {:?}", rig.all());
        std::thread::sleep(Duration::from_millis(5));
        rig.frame(Vec::new());
    }
}

/// Breaks if a sticker painted is not counted, if what is wrong is not told, or if such a cube can be solved all the same.
/// [Claude Opus 5.6, 2026-12-24]
#[test]
fn a_cube_is_painted_and_told_what_is_wrong() {
    let mut rig = Rig::new(BuildScreen::new(None));
    assert!(rig.says("48 stickers to go.") && rig.says("1 of 9 red"), "{:?}", rig.all());
    rig.fits("a bare cube");
    // The second key is red; then green on the right, which makes the corner's third sticker follow
    rig.key(Key::Num2);
    paint(&mut rig, "Front", 1.0, -1.0);
    assert!(rig.says("2 of 9 red"), "{:?}", rig.all());
    rig.key(Key::Num3);
    paint(&mut rig, "Right", -1.0, -1.0);
    assert_eq!(rig.screen.painting.filled()[8], 3, "red and green this way round are on the yellow corner, not the white one");
    assert!(rig.says("45 stickers to go.") && rig.says("2 of 9 yellow"), "{:?}", rig.all());
    // White opposite yellow on one edge: no cube has it
    rig.key(Key::Num1);
    paint(&mut rig, "Front", 0.0, -1.0);
    rig.key(Key::Num4);
    paint(&mut rig, "Top", 0.0, 1.0);
    assert!(rig.says("No turns lead to this cube") && rig.says("no edge like this one"), "{:?}", rig.all());
    rig.click("Solve it");
    assert!(!rig.says("Fewest moves"));
    rig.key(Key::Num0);
    paint(&mut rig, "Top", 0.0, 1.0);
    assert!(!rig.says("No turns lead to this cube"), "{:?}", rig.all());
    rig.click("Clear");
    assert!(rig.says("48 stickers to go."));
}

/// Breaks if moves typed do not mix the cube, the solution does not come, or the keys and buttons do not go through it.
/// [Claude Opus 5.6, 2026-12-24]
#[test]
fn a_cube_is_solved_and_gone_through() {
    let mut rig = Rig::new(BuildScreen::new(None));
    let field = at(&rig, "Or type the moves that mixed it: R U2 F' …");
    let button =
        |pressed| Event::PointerButton { pos: field, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
    rig.frame(vec![Event::PointerMoved(field), button(true)]);
    rig.frame(vec![button(false)]);
    rig.frame(vec![Event::Text("R U2 F'".into())]);
    // A figure typed there chooses no colour
    rig.key(Key::Enter);
    assert!(rig.says("This cube can be solved."), "{:?}", rig.all());
    assert_eq!(rig.screen.painting.filled(), &Cube::solved().apply("R U2 F'").colors());
    rig.click("3. Solve it");
    wait(&mut rig, "3 moves. There is no shorter solution");
    assert!(rig.says("0 of 3") && rig.says("Turn the front side clockwise."), "{:?}", rig.all());
    rig.fits("the solution");
    rig.key(Key::ArrowRight);
    assert!(rig.says("1 of 3") && rig.says("Turn the top twice."), "{:?}", rig.all());
    rig.click("Next");
    rig.key(Key::ArrowRight);
    assert!(rig.says("3 of 3") && rig.says("Your cube is solved"), "a button clicked must not make the keys dead: {:?}", rig.all());
    rig.click("Back");
    rig.key(Key::ArrowLeft);
    rig.key(Key::Home);
    assert!(rig.says("0 of 3"));
    assert_eq!(rig.key(Key::Escape), Next::Home);
    rig.screen.leave();
}

/// Breaks if a cube with stickers of its own is not kept for the next time and the live mode, or is not solved as what it is.
/// [Claude Opus 5.6, 2026-12-24]
#[test]
fn a_cube_with_other_stickers_is_kept_and_solved() {
    let file = file("kept");
    let kept = |file: &Path| Choices::load(file).look;
    let mut rig = Rig::new(BuildScreen::new(Some(file.clone())));
    rig.click("1. Your cube solved");
    rig.fits("what it looks like solved");
    rig.key(Key::Num2);
    paint(&mut rig, "Top", 1.0, 1.0);
    paint(&mut rig, "Back", 1.0, -1.0);
    assert!(rig.says("11 red") && rig.says("8 white") && rig.says("Live mode will follow this cube too"), "{:?}", rig.all());
    // Erased, it is no cube yet
    rig.key(Key::Num0);
    paint(&mut rig, "Left", 0.0, 1.0);
    assert!(rig.says("Paint every sticker to go on."));
    rig.key(Key::Num5);
    paint(&mut rig, "Left", 0.0, 1.0);
    rig.click("2. Your cube now");
    let look = kept(&file).expect("kept on leaving the page");
    assert_eq!((look[8], look[45 + 2]), (1, 1));
    assert!(rig.says("1 of 11 red"));
    rig.screen.painting.mix("R U");
    rig.frame(Vec::new());
    rig.click("Solve it");
    wait(&mut rig, "2 moves. There is no shorter solution");
    // Two middles alike: no camera can tell the sides apart
    rig.click("1. Your cube solved");
    rig.key(Key::Num1);
    paint(&mut rig, "Bottom", 0.0, 0.0);
    assert!(rig.says("the camera can't follow this cube"), "{:?}", rig.all());
    rig.click("Usual cube");
    rig.screen.leave();
    assert_eq!(kept(&file), None, "the usual cube needs no keeping");
    assert!(Rig::new(BuildScreen::mixed("R", Some(file.clone()))).says("This cube can be solved."));
    std::fs::remove_dir_all(file.parent().unwrap()).unwrap();
}
