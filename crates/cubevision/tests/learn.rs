//! The learning and the map screens, drawn without a window: every page of each, at the smallest size, and a round of
//! practice by its keys. [Claude Opus 5.6, 2026-12-23]

use cubevision::learn_window::{LearnScreen, drawn, in_hand, set_up, ways_to_set_up, yellow_up};
use cubevision::map_window::MapScreen;
use cubevision::progress::{Known, Progress};
use cubevision::window::{Next, Screen};
use eframe::egui;

#[path = "common/legible.rs"]
mod legible;

struct Rig<S> {
    ctx: egui::Context,
    screen: S,
    time: f64,
    drawn: Vec<(String, egui::Rect, egui::Rect)>,
    /// A place of the window nothing was painted on
    bare: Option<egui::Pos2>,
    /// The texts in sight that are cut short
    cut: Vec<String>,
}

fn texts(shape: &egui::Shape, clip: egui::Rect, out: &mut Vec<(String, egui::Rect, egui::Rect)>) {
    match shape {
        egui::Shape::Text(text) => out.push((text.galley.text().to_owned(), text.visual_bounding_rect(), clip)),
        egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| texts(shape, clip, out)),
        _ => {}
    }
}

/// Where something that cannot be seen through is painted
fn painted(shape: &egui::Shape, clip: egui::Rect, out: &mut Vec<egui::Rect>) {
    match shape {
        egui::Shape::Rect(rect) if rect.fill.is_opaque() => out.push(rect.rect.intersect(clip)),
        egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| painted(shape, clip, out)),
        _ => {}
    }
}

/// The texts in sight that end in dots for want of room
fn cut_short(shape: &egui::Shape, clip: egui::Rect, out: &mut Vec<String>) {
    match shape {
        egui::Shape::Text(text) if text.galley.elided && clip.contains(text.visual_bounding_rect().center()) => {
            out.push(text.galley.text().to_owned());
        }
        egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| cut_short(shape, clip, out)),
        _ => {}
    }
}

impl<S: Screen> Rig<S> {
    fn new(screen: S) -> Self {
        let ctx = egui::Context::default();
        cubevision::theme::install(&ctx);
        let mut rig = Rig { ctx, screen, time: 0.0, drawn: Vec::new(), bare: None, cut: Vec::new() };
        rig.frame(Vec::new());
        rig.frame(Vec::new());
        rig
    }

    fn frame(&mut self, events: Vec<egui::Event>) -> Next {
        self.time += 0.1;
        let size = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(900.0, 600.0));
        let input = egui::RawInput { screen_rect: Some(size), time: Some(self.time), events, ..Default::default() };
        let mut next = Next::Stay;
        let shapes = self.ctx.run(input, |ctx| next = self.screen.show(ctx)).shapes;
        self.drawn.clear();
        shapes.iter().for_each(|clipped| texts(&clipped.shape, clipped.clip_rect, &mut self.drawn));
        assert_eq!(legible::hard_to_read(&shapes), [""; 0]);
        self.cut.clear();
        shapes.iter().for_each(|clipped| cut_short(&clipped.shape, clipped.clip_rect, &mut self.cut));
        let mut covers = Vec::new();
        shapes.iter().for_each(|clipped| painted(&clipped.shape, clipped.clip_rect, &mut covers));
        let places = (0..150 * 100).map(|i| egui::pos2((i % 150) as f32 * 6.0 + 3.0, (i / 150) as f32 * 6.0 + 3.0));
        self.bare = places.into_iter().find(|&at| !covers.iter().any(|cover| cover.contains(at)));
        next
    }

    fn key(&mut self, key: egui::Key) -> Next {
        let press = |pressed| egui::Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: Default::default() };
        let next = self.frame(vec![press(true), press(false)]);
        self.frame(Vec::new());
        next
    }

    fn says(&self, words: &str) -> bool {
        self.drawn.iter().any(|(text, _, _)| text.contains(words))
    }

    /// A click on the first text that is exactly this
    fn click(&mut self, words: &str) {
        let at = self.drawn.iter().find(|(text, at, clip)| text == words && clip.contains(at.center()));
        let pos = at.unwrap_or_else(|| panic!("{words} is not shown: {:?}", self.all())).1.center();
        let button =
            |pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        self.frame(vec![egui::Event::PointerMoved(pos), button(true)]);
        self.frame(vec![button(false)]);
        self.frame(Vec::new());
    }

    fn all(&self) -> Vec<&str> {
        self.drawn.iter().map(|(text, _, _)| text.as_str()).collect()
    }

    /// No text past the edge of the smallest window
    fn fits(&self, page: &str) {
        for (words, at, _) in self.drawn.iter().filter(|(words, _, _)| !words.is_empty()) {
            assert!(at.right() <= 900.5 && at.left() >= -0.5, "{page}: {words:?} is past the edge: {at:?}");
        }
        // And none runs into another. [Claude Opus 5.6, 2026-12-23]
        let seen: Vec<_> = self.drawn.iter().map(|(words, at, clip)| (words, at.intersect(*clip).shrink(1.0))).collect();
        let seen: Vec<_> = seen.into_iter().filter(|(words, at)| !words.trim().is_empty() && at.is_positive()).collect();
        for (i, (one, at)) in seen.iter().enumerate() {
            for (other, there) in &seen[i + 1..] {
                assert!(!at.intersects(*there), "{page}: {one:?} at {at:?} and {other:?} at {there:?} lie on each other");
            }
        }
    }
}

/// Breaks if a lesson or a set cannot be opened, says nothing, or does not fit the smallest window.
#[test]
fn every_lesson_and_set_opens_and_fits() {
    let mut rig = Rig::new(LearnScreen::new(None));
    for lesson in cube_teach::lessons().iter().take(8) {
        rig.click(&lesson.title);
        assert_eq!(rig.drawn.iter().filter(|(text, _, _)| *text == lesson.title).count(), 2, "{}: its title over it", lesson.id);
        rig.fits(&lesson.id);
    }
    // The sets lie further down the list: opened from a lesson that leads to them
    for (set, link) in [("pll", "See the 21 cases of PLL"), ("oll", "See the 57 cases of OLL")] {
        let rig = Rig::new(LearnScreen::at(set, None));
        assert!(rig.says("Practise") && rig.says("Choose a case"), "{link}: {:?}", rig.all());
        rig.fits(set);
    }
    for set in cube_teach::sets() {
        let mut rig = Rig::new(LearnScreen::at(&set.id, None));
        rig.screen.open_case(0);
        rig.frame(Vec::new());
        rig.frame(Vec::new());
        assert!(rig.says(&set.cases[0].name) && rig.says("Learning") && rig.says("Copy"), "{}: {:?}", set.id, rig.all());
        rig.fits(&set.id);
    }
}

/// Breaks if the circles beside a case push the buttons that turn it out of the smallest window, or do not lie next to the
/// cube. [Claude Opus 5.6, 2026-12-23]
#[test]
fn a_case_can_be_turned_with_its_circles_in_sight() {
    let mut rig = Rig::new(LearnScreen::at("pll", None));
    rig.screen.open_case(4);
    rig.frame(Vec::new());
    let play = |rig: &Rig<LearnScreen>| rig.drawn.iter().find(|(text, _, _)| text == "Play").unwrap().1;
    let without = play(&rig).top();
    rig.click("Circles");
    rig.fits("circles");
    assert!(play(&rig).top() <= without, "{} was {without}", play(&rig).top());
    rig.click("One turn");
    rig.fits("one turn");
    let scroll = rig.ctx.style().spacing.scroll;
    assert!(scroll.allocated_width() >= scroll.bar_width, "the bar lies over the page");
}

/// Breaks if practice does not time a case, does not keep the time, or leaves the screen on Escape instead of the practice.
#[test]
fn a_round_of_practice_is_timed_and_kept() {
    let file = std::env::temp_dir().join(format!("cubevision-practice-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&file);
    let mut rig = Rig::new(LearnScreen::at("pll", Some(file.clone())));
    rig.click("Practise");
    assert!(rig.says("Hold a solved cube") && rig.says("Start the clock (Space)"), "{:?}", rig.all());
    rig.key(egui::Key::Space);
    assert!(rig.says("Solved: stop (Space)"));
    for _ in 0..5 {
        rig.frame(Vec::new());
    }
    rig.key(egui::Key::Space);
    assert!(rig.says("I know it (K)") && rig.says("Next (Space)"), "{:?}", rig.all());
    let pll = cube_teach::set("pll").unwrap();
    let timed = |progress: &Progress| pll.cases.iter().filter(|case| !progress.of(pll, case).times.is_empty()).count();
    assert_eq!(timed(&Progress::load(&file).progress), 1);
    rig.key(egui::Key::K);
    assert!(rig.says("Start the clock (Space)"), "the next one");
    // Still being learnt: marked as beside the case, under the same word
    rig.key(egui::Key::Space);
    rig.key(egui::Key::Space);
    assert!(rig.says("Learning (L)") && !rig.says("Not yet (N)"), "{:?}", rig.all());
    let learning = |progress: &Progress| pll.cases.iter().filter(|case| progress.of(pll, case).known == Known::Learning).count();
    rig.key(egui::Key::L);
    assert_eq!((Progress::load(&file).progress.known(pll), learning(&Progress::load(&file).progress)), (1, 1));
    assert_eq!(Progress::load(&file).progress.known(pll), 1);
    assert_eq!(rig.key(egui::Key::Escape), Next::Stay);
    assert!(rig.says("Choose a case"));
    assert_eq!(rig.key(egui::Key::Escape), Next::Home);
    std::fs::remove_file(&file).unwrap();
}

/// Breaks if practice shows another cube than the one in the hand, or sets up another case: every way of every case, with
/// each turn of the top. The cube in the hand is turned here by itself, from yellow on top and green in front. [Claude Opus 5.6, 2026-12-23]
#[test]
fn practice_shows_the_cube_in_the_hand_for_every_case() {
    let begun = cube_core::Cube::solved().apply("z2");
    let combinations: Vec<_> = cube_teach::sets()
        .iter()
        .flat_map(|set| set.cases.iter().flat_map(move |case| case.algs.iter().map(move |alg| (set, case, alg))))
        .collect();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let tried: usize = std::thread::scope(|scope| {
        let parts: Vec<_> = combinations
            .chunks(combinations.len().div_ceil(threads))
            .map(|part| {
                let begun = &begun;
                scope.spawn(move || {
                    for (set, case, alg) in part {
                        for turn in cube_teach::TOP_TURNS {
                            let setup = set_up(alg, turn);
                            let hand = begun.apply(&setup).colors();
                            assert_eq!(in_hand(&setup).colors(), hand, "{} {}: {setup}", set.id, case.id);
                            assert_eq!((hand[4], hand[22]), (3, 2), "{} {}: turned whole by {setup}", set.id, case.id);
                            let cube = cube_core::Cube::solved().apply(&setup);
                            assert!(set.goal.solved_by(&cube, &case.algs[0]).is_some(), "{} {}: {setup} is another case", set.id, case.id);
                        }
                    }
                    part.len() * 4
                })
            })
            .collect();
        parts.into_iter().map(|part| part.join().unwrap()).sum()
    });
    assert!(tried > 11_000, "{tried}");
}

/// Breaks if a damaged file is written over by only looking at the screen, or its loss is not told on it. [Claude Opus 5.6, 2026-12-23]
#[test]
fn a_damaged_file_is_told_on_the_screen_and_left_whole() {
    let dir = std::env::temp_dir().join(format!("cubevision-told-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("learning.json");
    std::fs::write(&file, "{\"cases\": {\"pll/t\": ").unwrap();
    let mut rig = Rig::new(LearnScreen::at("pll", Some(file.clone())));
    assert!(rig.says("is damaged") && rig.says("learning-damaged-1.json"), "{:?}", rig.all());
    rig.fits("damaged");
    rig.click("Understood");
    assert!(!rig.says("is damaged"));
    rig.screen.leave();
    assert_eq!(std::fs::read_to_string(dir.join("learning-damaged-1.json")).unwrap(), "{\"cases\": {\"pll/t\": ");
    assert!(!file.exists(), "nothing learnt since: nothing written");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Breaks if the README tells a set's chances that are not told, or the algorithms' licence cannot be read in the program.
/// [Claude Opus 5.6, 2026-12-23]
#[test]
fn what_the_readme_says_of_the_sets_is_true() {
    let without: Vec<&str> = cube_teach::sets()
        .iter()
        .filter(|set| set.cases.iter().any(|case| set.chance(case).is_none()))
        .map(|set| set.id.as_str())
        .collect();
    assert_eq!(without, ["wv", "sv", "zbls"]);
    let readme = include_str!("../../../README.md");
    assert!(readme.contains("not for WV, SV and ZBLS"));
    assert!(cube_teach::NOTICE.contains("Moshe Rosenberg") && cube_teach::NOTICE.contains("MIT License"));
}

/// Breaks if a chapter of the map does not open or fit, a map cannot be drawn from steps typed in, or a wrong step is not
/// told.
#[test]
fn every_chapter_opens_and_any_map_can_be_drawn() {
    let mut rig = Rig::new(MapScreen::default());
    for chapter in cube_teach::chapters() {
        rig.click(&chapter.title);
        assert!(rig.says(&chapter.title), "{}", chapter.id);
        rig.fits(&chapter.id);
    }
    rig.click("Draw your own map");
    assert!(rig.says("It comes back after 6 times.") && rig.says("6 positions"), "{:?}", rig.all());
    rig.click("R2, F2");
    assert!(rig.says("12 positions"), "{:?}", rig.all());
    rig.fits("own");
    rig.screen.draw("R, banana");
    rig.frame(Vec::new());
    assert!(rig.says("banana"), "{:?}", rig.all());
    assert_eq!(rig.key(egui::Key::Escape), Next::Home);
}

/// Breaks if the cases are shown with the wrong side up or the wrong stickers grey.
#[test]
fn cases_are_drawn_yellow_up_with_what_matters_in_colour() {
    let solved = yellow_up(&cube_core::Cube::solved());
    assert_eq!((solved.colors()[4], solved.colors()[22], solved.colors()[31]), (3, 2, 0), "yellow up, green in front, white down");
    let grey = |set: &str| {
        let set = cube_teach::set(set).unwrap();
        drawn(set, &set.cases[0].cube()).iter().filter(|&&colour| colour == cube_view::ANY).count()
    };
    // Of the last layer's 21 stickers: OLL looks at the 9 yellow ones, PLL at all; F2L at none of them
    assert_eq!([grey("oll"), grey("pll"), grey("f2l"), grey("coll")], [12, 0, 21, 4]);
    // Roux: the top's edges and centre, and what the middle slice carries
    assert_eq!(grey("cmll"), 8 + 1 + 7);
}

/// Breaks if a part of the smallest window is left unpainted: a heading too wide for the list pushed the page aside, and a
/// strip of what is behind the window showed between them. [Claude Opus 5.6, 2026-12-23]
#[test]
fn nothing_shows_through_the_window() {
    let mut lessons = Rig::new(LearnScreen::new(None));
    assert_eq!(lessons.bare, None);
    // The list to its end, where its last part opens
    let last = "About the algorithms";
    let to_the_end = |rig: &mut Rig<LearnScreen>| {
        for _ in 0..40 {
            let delta = egui::vec2(0.0, -400.0);
            let scroll = egui::Event::MouseWheel { unit: egui::MouseWheelUnit::Point, delta, modifiers: Default::default() };
            rig.frame(vec![egui::Event::PointerMoved(egui::pos2(100.0, 300.0)), scroll]);
        }
    };
    to_the_end(&mut lessons);
    lessons.click(last);
    to_the_end(&mut lessons);
    assert!(lessons.says("MIT"), "{:?}", lessons.all());
    assert_eq!(lessons.bare, None);
    let mut set = LearnScreen::at("pll", None);
    set.open_case(4);
    assert_eq!(Rig::new(set).bare, None);
    assert_eq!(Rig::new(MapScreen::default()).bare, None);
}

/// Breaks if a title is cut short in the smallest window: two lessons read "Your first solve: ..." and two sets "2-look OLL:
/// ...", and only what was cut told them apart. [Claude Opus 5.6, 2026-12-23]
#[test]
fn no_title_is_cut_short() {
    let mut lessons = Rig::new(LearnScreen::new(None));
    for _ in 0..12 {
        assert_eq!(lessons.cut, [""; 0]);
        let delta = egui::vec2(0.0, -120.0);
        let scroll = egui::Event::MouseWheel { unit: egui::MouseWheelUnit::Point, delta, modifiers: Default::default() };
        // The pointer also passes over the list: each title is lit up, and still has to be legible
        (0..6).for_each(|i| {
            lessons.frame(vec![egui::Event::PointerMoved(egui::pos2(100.0, 100.0 + 70.0 * i as f32))]);
        });
        lessons.frame(vec![scroll]);
    }
    assert_eq!(Rig::new(LearnScreen::at("pll", None)).cut, [""; 0]);
    assert_eq!(Rig::new(MapScreen::default()).cut, [""; 0]);
}

/// Breaks if practice sets a case up with the very turns that solve it, though another way would not tell, or uses the one
/// learnt though there is another. [Claude Opus 5.6, 2026-12-23]
#[test]
fn a_set_up_does_not_tell_the_answer() {
    // Without the turns of the top at its ends
    let bare = |alg: &str| {
        let mut turns: std::collections::VecDeque<_> = alg.split_whitespace().map(str::to_owned).collect();
        while turns.front().is_some_and(|turn| turn.starts_with('U')) {
            turns.pop_front();
        }
        while turns.back().is_some_and(|turn| turn.starts_with('U')) {
            turns.pop_back();
        }
        turns
    };
    let (mut left_out, mut telling) = (0, 0);
    for set in cube_teach::sets() {
        for case in &set.cases {
            let ways = ways_to_set_up(case);
            let tells = |way: usize| bare(&set_up(&case.algs[way], "")) == bare(&cube_teach::plain(&case.algs[0]));
            assert!(!ways.is_empty() && ways.iter().all(|&way| way < case.algs.len()), "{} {}", set.id, case.id);
            if ways.iter().any(|&way| tells(way)) {
                assert!((0..case.algs.len()).all(tells), "{} {}: another way would not tell", set.id, case.id);
                telling += 1;
            }
            let others = (1..case.algs.len()).filter(|&way| !tells(way)).count();
            assert!(others == 0 || !ways.contains(&0), "{} {}: by the way learnt", set.id, case.id);
            left_out += usize::from((1..case.algs.len()).any(tells));
        }
    }
    println!("{left_out} cases had a way that tells, {telling} still have");
    let jb = &cube_teach::set("pll").unwrap().cases.iter().find(|case| case.name.starts_with("Jb")).unwrap();
    assert!(ways_to_set_up(jb).len() < jb.algs.len() - 1, "one of its ways undone is the way learnt");
}
