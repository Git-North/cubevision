//! Which texts of a drawn screen are hard to read: too close in colour to what is really painted behind them. Why worked out
//! from the shapes and not from a list of colours: a new background is then tested as soon as a test draws it. In a file of
//! its own, as the tests inside the crate and those beside it both use it. [Claude Opus 5.6, 2026-12-23]

use eframe::egui::{self, Color32};

/// The least contrast of a text with what is behind it: WCAG 2's level AA for text of a normal size
const LEAST: f32 = 4.5;

/// How far two colours are apart, as WCAG 2 counts it: from 1 (the same) to 21 (black on white)
pub fn contrast(one: Color32, other: Color32) -> f32 {
    let light = |colour: Color32| {
        let [red, green, blue, _] = egui::Rgba::from(colour).to_array();
        0.2126 * red + 0.7152 * green + 0.0722 * blue + 0.05
    };
    let (one, other) = (light(one), light(other));
    one.max(other) / one.min(other)
}

/// `over` painted on `under`, which nothing shines through
fn painted_on(under: Color32, over: Color32) -> Color32 {
    let [red, green, blue, _] = under.to_array();
    let left = |part: u8| (f32::from(part) * (1.0 - f32::from(over.a()) / 255.0)).round() as u8;
    Color32::from_rgb(left(red).saturating_add(over.r()), left(green).saturating_add(over.g()), left(blue).saturating_add(over.b()))
}

/// Something filled that a text may stand on
enum Behind {
    Rect(egui::Rect),
    Circle(egui::Pos2, f32),
}

impl Behind {
    fn contains(&self, at: egui::Pos2) -> bool {
        match self {
            Behind::Rect(rect) => rect.contains(at),
            Behind::Circle(centre, radius) => centre.distance(at) < *radius,
        }
    }
}

fn walk(shape: &egui::Shape, clip: egui::Rect, fills: &mut Vec<(Behind, Color32)>, hard: &mut Vec<String>) {
    match shape {
        egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| walk(shape, clip, fills, hard)),
        egui::Shape::Rect(rect) => fills.push((Behind::Rect(rect.rect.intersect(clip)), rect.fill)),
        egui::Shape::Circle(round) => fills.push((Behind::Circle(round.center, round.radius), round.fill)),
        egui::Shape::Text(text) => {
            let at = text.visual_bounding_rect().center();
            // Out of sight, or a control that cannot be used now, which is faded on purpose: WCAG leaves those out
            if !clip.contains(at) || text.opacity_factor < 1.0 {
                return;
            }
            let behind =
                fills.iter().filter(|(behind, _)| behind.contains(at)).fold(Color32::BLACK, |under, (_, fill)| painted_on(under, *fill));
            for section in &text.galley.job.sections {
                let own = if section.format.color == Color32::PLACEHOLDER { text.fallback_color } else { section.format.color };
                let colour = text.override_text_color.unwrap_or(own);
                let found = contrast(colour, behind);
                if colour.a() == 255 && found < LEAST {
                    hard.push(format!("{found:.2} to 1: {:?}, {colour:?} on {behind:?}", text.galley.text()));
                }
            }
        }
        _ => {}
    }
}

/// The texts of a drawn frame that are hard to read, each with its contrast and colours
pub fn hard_to_read(shapes: &[egui::epaint::ClippedShape]) -> Vec<String> {
    let (mut fills, mut hard) = (Vec::new(), Vec::new());
    shapes.iter().for_each(|clipped| walk(&clipped.shape, clipped.clip_rect, &mut fills, &mut hard));
    hard.sort();
    hard.dedup();
    hard
}
