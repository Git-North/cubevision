//! That what the program says reads as if a person wrote it, as far as a test can tell: the signs of Wikipedia's page "Signs of
//! AI writing" that can be searched for. Most of them (short closing morals, lists of three for their own sake) need a reader.
//! [Claude Opus 5.6, 2026-12-23]

use std::path::Path;

/// Words that page lists, and the ways of saying "not this, but that"
const SIGNS: [&str; 34] = [
    "additionally",
    "align with",
    "at its core",
    "boasts",
    "bolster",
    "crucial",
    "deep dive",
    "delve",
    "enduring",
    "enhance",
    "fostering",
    "garner",
    "highlighting",
    "in essence",
    "interplay",
    "intricate",
    "it's worth noting",
    "landscape",
    "leverage",
    "meticulous",
    "more than just",
    "not just",
    "not merely",
    "not only",
    "pivotal",
    "robust",
    "seamless",
    "serves as",
    "showcas",
    "stands as",
    "tapestry",
    "testament",
    "underscore",
    "vibrant",
];

/// The signs in a text; dashes between words and curly quotes too
fn signs(text: &str) -> Vec<String> {
    let low = text.to_lowercase();
    let mut found: Vec<String> = SIGNS.iter().filter(|sign| low.contains(**sign)).map(|sign| (*sign).to_owned()).collect();
    found.extend(text.chars().filter(|c| "\u{2014}\u{2013}\u{201c}\u{201d}\u{2018}\u{2019}".contains(*c)).map(String::from));
    found
}

/// The strings of a source file, without its comments and its tests
fn strings(source: &str) -> Vec<String> {
    // Line endings made the same first: Git gives a Windows computer others, and the tests were then read too. [Claude Opus 5.6, 2026-12-23]
    let source = source.replace("\r\n", "\n");
    let source = source.split("#[cfg(test)]\nmod tests").next().unwrap_or_default();
    let lines = source.lines().filter(|line| !line.trim_start().starts_with("//"));
    lines.flat_map(|line| line.split('"').skip(1).step_by(2).map(str::to_owned).collect::<Vec<_>>()).collect()
}

/// Breaks if a file with Windows' line endings is read otherwise than the same one without. [Claude Opus 5.6, 2026-12-23]
#[test]
fn line_endings_make_no_difference() {
    let source = "// \"no\"\nlet a = \"yes\";\n\n#[cfg(test)]\nmod tests {\n    let b = \"no\";\n}\n";
    assert_eq!(strings(source), ["yes"]);
    assert_eq!(strings(&source.replace('\n', "\r\n")), ["yes"]);
}

/// Breaks if a lesson, a chapter, a set or a string of the program has one of the signs.
#[test]
fn no_text_has_the_signs_of_a_machine() {
    let parts = cube_teach::lessons().iter().chain(cube_teach::chapters()).flat_map(|lesson| {
        let words = lesson.parts.iter().filter_map(|part| match part {
            cube_teach::Part::Text(words)
            | cube_teach::Part::Show { words, .. }
            | cube_teach::Part::Map { words, .. }
            | cube_teach::Part::Circles { words, .. } => Some(words.clone()),
            cube_teach::Part::Set(_) => None,
        });
        words.chain([lesson.title.clone()])
    });
    let mut texts: Vec<String> = parts.chain(cube_teach::sets().iter().map(|set| set.about.clone())).collect();
    // What the camera, the videos and the models say when they fail is read in the window too. [Claude Opus 5.6, 2026-12-23]
    for folder in ["src", "../cube-capture/src", "../cube-infer/src"] {
        for file in std::fs::read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join(folder)).unwrap() {
            texts.extend(strings(&std::fs::read_to_string(file.unwrap().path()).unwrap()));
        }
    }
    assert!(texts.len() > 1000, "only {} texts were found", texts.len());
    for text in &texts {
        assert!(signs(text).is_empty(), "{:?} in {text:?}", signs(text));
    }
    assert_eq!(signs("It\u{2019}s not just a cube \u{2014} it is a testament"), ["not just", "testament", "\u{2019}", "\u{2014}"]);
}
