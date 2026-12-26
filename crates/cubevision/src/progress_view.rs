//! How solves got on: the times one after the other with their average of five, how long each step takes, and the cases of the
//! last layer that take longest. [Claude Opus 5.6, 2026-12-26]

use cube_solves::Solve;
use eframe::egui::{self, Align2, Color32, Pos2, Rect, Sense, Stroke, pos2, vec2};

use crate::app::Job;
use crate::saving::time;
use crate::stats::{Insight, STEPS, average, insight};
use crate::theme;

/// The two colours of the chart: told apart by people who see no red or green too, and clear on the window's black. Checked with a
/// program, not by eye. [Claude Opus 5.6, 2026-12-26]
const EACH: Color32 = Color32::from_rgb(0xC9, 0x85, 0x00);
const FIVE: Color32 = theme::BLUE;
/// Standing still, in the bars of the steps: the same blue, darker
const STILL: Color32 = Color32::from_rgb(0x22, 0x4A, 0x82);
/// Solves the chart goes back
const SHOWN: usize = 200;
/// Cases listed
const SLOWEST: usize = 6;

#[derive(Default)]
pub struct ProgressView {
    /// The solves looked into: how many, and the newest
    of: Option<(usize, u64)>,
    job: Option<Job<Insight>>,
    found: Option<Insight>,
}

impl ProgressView {
    /// `solves`: the newest first, one at least. [Claude Opus 5.6, 2026-12-26]
    pub fn show(&mut self, ui: &mut egui::Ui, solves: &[Solve]) {
        let of = solves.first().map(|solve| (solves.len(), solve.id));
        if of != self.of {
            let newest: Vec<Solve> = solves.iter().take(100).cloned().collect();
            (self.of, self.found) = (of, None);
            self.job = Some(Job::start(ui.ctx(), move || Ok(insight(&newest))));
        }
        if let Some(Ok(found)) = self.job.as_mut().and_then(Job::take) {
            self.found = Some(found);
        }
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            chart(ui, solves);
            ui.add_space(10.0);
            match &self.found {
                Some(found) => told(ui, found),
                None => drop(ui.spinner()),
            }
        });
    }

    #[cfg(test)]
    pub fn waits(&self) -> bool {
        self.job.as_ref().is_some_and(Job::running) && self.found.is_none()
    }
}

/// Round numbers of seconds for the lines behind the chart: three to six of them. [Claude Opus 5.6, 2026-12-26]
fn lines(low: f64, high: f64) -> Vec<f64> {
    let step = [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0].into_iter().find(|step| (high - low) / step <= 5.0);
    let step = step.unwrap_or((high - low) / 4.0).max(0.1);
    let first = (low / step).ceil() as i64;
    (first..).map(|n| n as f64 * step).take_while(|at| *at <= high).collect()
}

/// Seconds without hundredths, for the chart's edge
fn round(seconds: f64) -> String {
    if seconds < 60.0 { format!("{seconds} s") } else { format!("{}:{:02}", seconds as u64 / 60, seconds as u64 % 60) }
}

/// What: each solve as a dot, their average of five as a line, the newest on the right; the one under the pointer in numbers.
/// Why dots: one slow solve says little, and a line through all of them would only be a zigzag. [Claude Opus 5.6, 2026-12-26]
fn chart(ui: &mut egui::Ui, solves: &[Solve]) {
    let newest = &solves[..solves.len().min(SHOWN)];
    let times: Vec<f64> = newest.iter().rev().map(Solve::seconds).collect();
    let fives: Vec<Option<f64>> = (0..times.len()).map(|i| (i >= 4).then(|| average(&times[i - 4..=i])).flatten()).collect();
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        let mark = |ui: &mut egui::Ui, draw: &dyn Fn(&egui::Painter, Pos2), words: &str| {
            let (at, _) = ui.allocate_exact_size(vec2(18.0, 14.0), Sense::hover());
            draw(ui.painter(), at.center());
            ui.label(theme::muted(words));
            ui.add_space(8.0);
        };
        mark(ui, &|painter, at| _ = painter.circle_filled(at, 4.0, EACH), "One solve");
        mark(
            ui,
            &|painter, at| _ = painter.line_segment([at - vec2(9.0, 0.0), at + vec2(9.0, 0.0)], Stroke::new(2.0_f32, FIVE)),
            "Average of 5",
        );
    });
    let (whole, chart) = ui.allocate_exact_size(vec2(ui.available_width() - 14.0, 210.0), Sense::hover());
    let plot = Rect::from_min_max(whole.min + vec2(52.0, 8.0), whole.max - vec2(8.0, 22.0));
    let (low, high) = times.iter().fold((f64::MAX, 0f64), |(low, high), &t| (low.min(t), high.max(t)));
    let room = ((high - low) * 0.08).max(0.5);
    let (low, high) = ((low - room).max(0.0), high + room);
    let x = |i: usize| plot.left() + plot.width() * if times.len() > 1 { i as f32 / (times.len() - 1) as f32 } else { 0.5 };
    let y = |t: f64| plot.bottom() - plot.height() * ((t - low) / (high - low)) as f32;
    let painter = ui.painter();
    let font = |size| egui::FontId::new(size, theme::medium());
    for at in lines(low, high) {
        painter.hline(plot.x_range(), y(at), Stroke::new(1.0_f32, theme::RAISED));
        painter.text(pos2(plot.left() - 8.0, y(at)), Align2::RIGHT_CENTER, round(at), font(12.0), theme::MUTED);
    }
    let foot = whole.bottom() - 8.0;
    let oldest = if solves.len() > SHOWN { format!("{SHOWN} solves ago") } else { "First solve".to_owned() };
    painter.text(pos2(plot.left(), foot), Align2::LEFT_CENTER, oldest, font(12.0), theme::MUTED);
    painter.text(pos2(plot.right(), foot), Align2::RIGHT_CENTER, "Newest", font(12.0), theme::MUTED);
    let size = if times.len() > 80 { 2.5 } else { 4.0 };
    for (i, &t) in times.iter().enumerate() {
        painter.circle(pos2(x(i), y(t)), size, EACH, Stroke::new(1.0_f32, theme::PLASTIC));
    }
    let line: Vec<Pos2> = fives.iter().enumerate().filter_map(|(i, five)| Some(pos2(x(i), y((*five)?)))).collect();
    if line.len() > 1 {
        painter.line(line, Stroke::new(2.0_f32, FIVE));
    }
    let Some(pointer) = chart.hover_pos().filter(|at| plot.expand(8.0).contains(*at)) else { return };
    let share = ((pointer.x - plot.left()) / plot.width()).clamp(0.0, 1.0);
    let i = (share * (times.len() - 1) as f32).round() as usize;
    painter.vline(x(i), plot.y_range(), Stroke::new(1.0_f32, theme::LINE));
    painter.circle(pos2(x(i), y(times[i])), size + 2.0, EACH, Stroke::new(2.0_f32, theme::TEXT));
    chart.on_hover_ui_at_pointer(|ui| {
        ui.label(theme::strong(time(times[i]), 18.0));
        ui.label(theme::muted(crate::solves_window::moment(newest[newest.len() - 1 - i].at)));
        if let Some(five) = fives[i] {
            ui.label(theme::muted(format!("Average of 5: {}", time(five))));
        }
    });
}

/// The steps as bars, and the slowest cases. [Claude Opus 5.6, 2026-12-26]
fn told(ui: &mut egui::Ui, found: &Insight) {
    if found.solves == 0 {
        let words = "Solve with cross, pairs, OLL and PLL, and this shows how long each step takes you.";
        ui.add(egui::Label::new(theme::muted(words)).wrap());
        return;
    }
    let solves = if found.solves == 1 { "one solve".to_owned() } else { format!("{} solves", found.solves) };
    ui.label(theme::strong("Time for each step", 17.0));
    ui.label(theme::muted(format!("On average over your newest {solves}. The darker part is standing still before the first turn.")));
    let most = found.steps.iter().map(|step| step.whole).fold(0.1, f64::max);
    for (name, step) in STEPS.iter().zip(&found.steps) {
        let (line, _) = ui.allocate_exact_size(vec2(ui.available_width() - 14.0, 24.0), Sense::hover());
        let font = egui::FontId::new(14.0, theme::medium());
        let painter = ui.painter();
        painter.text(line.left_center(), Align2::LEFT_CENTER, name, font.clone(), theme::TEXT);
        let from = line.left() + 62.0;
        let room = line.width() - 62.0 - 200.0;
        let wide = |seconds: f64| (room * (seconds / most) as f32).max(1.0);
        let bar = |from: f32, wide: f32| Rect::from_min_size(pos2(from, line.center().y - 6.0), vec2(wide, 12.0));
        painter.rect_filled(bar(from, wide(step.whole)), 4.0, FIVE);
        painter.rect_filled(bar(from, wide(step.still)), 4.0, STILL);
        let words = format!("{}, {} still", time(step.whole), time(step.still));
        painter.text(pos2(from + wide(step.whole) + 10.0, line.center().y), Align2::LEFT_CENTER, words, font, theme::MUTED);
    }
    if found.cases.is_empty() {
        return;
    }
    ui.add_space(10.0);
    ui.label(theme::strong("Your slowest cases", 17.0));
    ui.label(theme::muted("They come up more often when you practise their set under Learn."));
    for met in found.cases.iter().take(SLOWEST) {
        ui.horizontal(|ui| {
            ui.label(theme::strong(&met.case.name, 14.0));
            let times = if met.times.len() == 1 { "once".to_owned() } else { format!("{} times", met.times.len()) };
            ui.label(theme::muted(format!("{} on average, met {times}", time(f64::from(met.mean())))));
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Breaks if the chart has no lines behind it, a crowd of them, or ones that are no round numbers.
    #[test]
    fn the_lines_are_round_numbers() {
        assert_eq!(lines(9.2, 13.9), [10.0, 11.0, 12.0, 13.0]);
        assert_eq!(lines(20.0, 130.0), [30.0, 60.0, 90.0, 120.0]);
        for (low, high) in [(0.0, 1.0), (4.8, 5.8), (10.0, 4000.0), (59.0, 61.0), (0.0, 90_000.0)] {
            let lines = lines(low, high);
            assert!((1..=6).contains(&lines.len()), "{low} {high}: {lines:?}");
        }
        assert_eq!((round(12.0), round(0.5), round(90.0)), ("12 s".to_owned(), "0.5 s".to_owned(), "1:30".to_owned()));
    }
}
