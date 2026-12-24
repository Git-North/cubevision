//! The cube in an egui window: it plays the moves handed to it one after the other, and turns under the mouse

use std::collections::VecDeque;

use cube_core::{Cube, Family, layers, parse_move};
use egui::{Color32, Pos2, Response, Sense, Shape, Stroke, Ui, Vec2};

use crate::arrows::{Arrow, Hint, arrows};
use crate::circles::{circle, circles_of, places, turning_circles};
use crate::geometry::{IDENTITY, Mat3, Quad, Turning, mul, quads, view};
use crate::gpu::{self, CubeCallback};
use crate::mesh;

/// A move being played
struct Playing {
    token: String,
    /// The face its layers are counted from, and which turn
    face: usize,
    layers: [bool; 3],
    /// Quarter turns, clockwise: 1, 2 or -1
    quarters: f32,
    /// When it started, in egui's clock (seconds)
    started: f64,
}

pub struct CubeView {
    cube: Cube,
    waiting: VecDeque<String>,
    playing: Option<Playing>,
    /// How the cube is turned for the eye, degrees; the mouse changes them
    pub yaw: f32,
    pub pitch: f32,
    /// Seconds a quarter turn takes on screen; moves waiting make it shorter
    pub quarter_seconds: f32,
    /// How the whole cube is turned in the hands, before the eye's own view: a replay sets it as the solve goes
    pub held: Mat3,
    /// Draw on the GPU (once `gpu::init` has run); false draws with egui's painter, as before
    pub gpu: bool,
    /// What: `held` is how a camera sees the cube, so the eye looks from the camera's place; true when its picture is flipped
    /// as a mirror, and the cube with it. None: `held` is as in the hands, seen from a little above. Why: the cube beside the
    /// camera's picture must show the same sides the same way round. [Claude Opus 5.6, 2026-12-24]
    pub camera: Option<bool>,
    /// Colour numbers drawn in place of the cube's own (`ANY`: not known), for a cube not worked out yet. [Claude Opus 5.6, 2026-12-24]
    pub read: Option<[u8; 54]>,
    /// The colour number of each sticker of the solved cube: a cube may have other stickers than the usual ones.
    /// [Claude Opus 5.6, 2026-12-24]
    pub look: [u8; 54],
    /// A turn to be made, shown as arrows while nothing moves. [Claude Opus 5.6, 2026-12-24]
    pub hint: Option<Hint>,
    /// The layers turning as last drawn, for a second view of the same moment
    turning: Option<Turning>,
}

/// The eye's yaw and pitch (degrees) after a drag of `moved` points: yaw wraps round, pitch stops at straight
/// up or down (±89°, as the cube would flip over the pole). [Claude Sonnet 5.5, 2026-12-18]
pub fn dragged(yaw: f32, pitch: f32, moved: Vec2) -> (f32, f32) {
    ((yaw + moved.x * 0.5) % 360.0, (pitch + moved.y * 0.5).clamp(-89.0, 89.0))
}

/// What: the layers a move turns and its quarter turns, clockwise seen from the face they are counted from: a face turn, a
/// slice, a wide move. None for a turn of the whole cube, and for what is no move. Why read by cube-core: the picture then
/// turns the very layers the move changes. [Claude Opus 5.6, 2026-12-23]
pub fn sliding(token: &str) -> Option<(usize, [bool; 3], f32)> {
    let turn = parse_move(token)?;
    let (face, layers) = layers(&turn);
    if matches!(turn.family, Family::X | Family::Y | Family::Z) || layers == [false; 3] {
        return None;
    }
    Some((face, layers, if turn.turns == 3 { -1.0 } else { f32::from(turn.turns) }))
}

/// The usual cube's stickers: each side of its own colour. [Claude Opus 5.6, 2026-12-24]
pub const USUAL: [u8; 54] = {
    let mut look = [0; 54];
    let mut i = 0;
    while i < 54 {
        look[i] = (i / 9) as u8;
        i += 1;
    }
    look
};

/// The eye's yaw and pitch (degrees) a new view starts at, and `reset_view` returns to.
/// What: one pair of numbers. Why: `new` and `reset_view` must agree, so both read these. [Claude Sonnet 5.5, 2026-12-22]
const START_YAW: f32 = -30.0;
const START_PITCH: f32 = 25.0;

impl CubeView {
    /// Turns the eye back to where a new view starts, after a drag has moved it.
    /// Why: the drag has no way back otherwise; `show` calls this on a double click. [Claude Sonnet 5.5, 2026-12-22]
    pub fn reset_view(&mut self) {
        (self.yaw, self.pitch) = (START_YAW, START_PITCH);
    }

    pub fn new(cube: Cube) -> Self {
        CubeView {
            cube,
            waiting: VecDeque::new(),
            playing: None,
            yaw: START_YAW,
            pitch: START_PITCH,
            quarter_seconds: 0.18,
            held: IDENTITY,
            gpu: true,
            camera: None,
            read: None,
            look: USUAL,
            hint: None,
            turning: None,
        }
    }

    /// The cube as it is once every move handed over is played
    pub fn cube(&self) -> Cube {
        let mut cube = self.cube.clone();
        for token in self.playing.iter().map(|p| &p.token).chain(&self.waiting) {
            cube = cube.apply(token);
        }
        cube
    }

    /// This cube, at once: the moves waiting are dropped
    pub fn set(&mut self, cube: Cube) {
        self.cube = cube;
        self.waiting.clear();
        self.playing = None;
    }

    /// One more move to play: a face turn, a slice and a wide move are shown turning, a turn of the whole cube
    /// changes the cube at once when its turn comes. [Claude Opus 5.6, 2026-12-23]
    pub fn play(&mut self, token: &str) {
        self.waiting.push_back(token.to_owned());
    }

    /// Whether a move is still being played or waiting
    pub fn busy(&self) -> bool {
        self.playing.is_some() || !self.waiting.is_empty()
    }

    /// The moves move on to time `now` (seconds); the layers turning, if any
    pub fn advance(&mut self, now: f64) -> Option<Turning> {
        loop {
            if let Some(playing) = &self.playing {
                // The more moves wait, the faster each goes: the cube catches up
                let seconds = self.quarter_seconds * playing.quarters.abs().powf(0.7) / (1.0 + 0.6 * self.waiting.len() as f32);
                let progress = ((now - playing.started) as f32 / seconds.max(1e-3)).clamp(0.0, 1.0);
                if progress < 1.0 {
                    let eased = progress * progress * (3.0 - 2.0 * progress);
                    let angle = eased * playing.quarters * std::f32::consts::FRAC_PI_2;
                    return Some(Turning { face: playing.face, layers: playing.layers, angle });
                }
                self.cube = self.cube.apply(&playing.token);
                self.playing = None;
            }
            let token = self.waiting.pop_front()?;
            match sliding(&token) {
                Some((face, layers, quarters)) => self.playing = Some(Playing { token, face, layers, quarters, started: now }),
                None => self.cube = self.cube.apply(&token),
            }
        }
    }

    /// The cube drawn in a square of `side` points; dragging turns it. On the GPU when `gpu` is set and
    /// `gpu::init` has run, else with egui's painter. Both draw the same pieces, from `geometry::quads`.
    pub fn show(&mut self, ui: &mut Ui, side: f32) -> Response {
        let (rect, response) = ui.allocate_exact_size(Vec2::splat(side), Sense::click_and_drag());
        // Double click puts the eye back. Why: see `reset_view`. [Claude Sonnet 5.5, 2026-12-22]
        if response.double_clicked() {
            self.reset_view();
        }
        if response.dragged() {
            let mut moved = response.drag_delta();
            // Drawn flipped, it must still follow the mouse
            if self.camera == Some(true) {
                moved.x = -moved.x;
            }
            (self.yaw, self.pitch) = dragged(self.yaw, self.pitch, moved);
        }
        self.turning = self.advance(ui.input(|i| i.time));
        if self.busy() {
            ui.ctx().request_repaint();
        }
        self.draw(ui, rect, &mul(&self.eye(false), &self.held), self.camera == Some(true));
        response
    }

    /// Where the eye is, from the camera's place or the usual one, moved by the mouse. [Claude Opus 5.6, 2026-12-24]
    fn eye(&self, behind: bool) -> Mat3 {
        let (yaw, pitch) = if self.camera.is_some() { (self.yaw - START_YAW, self.pitch - START_PITCH) } else { (self.yaw, self.pitch) };
        if behind { view(yaw + 180.0, -pitch) } else { view(yaw, pitch) }
    }

    /// What: the same cube at the same moment, seen another way, in a square of `side` points: held as `held`, from the
    /// eye's place or, `behind`, from the one opposite, which shows the three faces the first does not. Why after `show`:
    /// that one moves the turns on; this only draws. [Claude Opus 5.6, 2026-12-23]
    pub fn show_too(&self, ui: &mut Ui, side: f32, held: &Mat3, behind: bool) -> Response {
        let (rect, response) = ui.allocate_exact_size(Vec2::splat(side), Sense::hover());
        // The one that stays still is no picture of the camera's
        let eye = if behind { self.eye(true) } else { view(self.yaw, self.pitch) };
        self.draw(ui, rect, &mul(&eye, held), behind && self.camera == Some(true));
        response
    }

    /// What: the same cube at the same moment as nine circles and 54 points (see `circles`), in a square of `side` points. The
    /// circles turning are lit up, and those of the sticker under the mouse. `letters`: the faces named on their middle points,
    /// for a cube held white on top and green in front. Why after `show`: as for `show_too`. [Claude Opus 5.6, 2026-12-23]
    pub fn show_circles(&self, ui: &mut Ui, side: f32, letters: bool) -> Response {
        let (rect, response) = ui.allocate_exact_size(Vec2::splat(side), Sense::hover());
        if !ui.is_rect_visible(rect) {
            return response;
        }
        // A little within the square: a dot at the edge of an outer circle, where a turn takes some, was cut in half. [Claude Opus 5.6, 2026-12-23]
        let half = side / 2.0 * 0.93;
        let on = |[x, y]: [f32; 2]| rect.center() + Vec2::new(x, y) * half;
        let points = places(self.turning);
        let size = (half * 0.055).max(2.5);
        let under = response.hover_pos().and_then(|mouse| {
            let near = |i: &usize| on(points[*i]).distance(mouse);
            (0..54).min_by(|a, b| near(a).total_cmp(&near(b))).filter(|i| near(i) < size * 1.8)
        });
        let mut lit: Vec<(usize, f32)> = under.map(|i| circles_of(i).to_vec()).unwrap_or_default();
        lit.extend(self.turning.iter().flat_map(turning_circles));
        let painter = ui.painter_at(rect);
        let line = |axis: usize, along: f32, stroke: Stroke| {
            let round = circle(axis, along);
            painter.circle_stroke(on(round.centre), round.radius * half, stroke);
        };
        for (axis, along) in (0..3).flat_map(|axis| [-1.0, 0.0, 1.0].map(|along| (axis, along))) {
            line(axis, along, Stroke::new((side / 220.0).max(1.0), Color32::from_gray(112)));
        }
        lit.iter().for_each(|&(axis, along)| line(axis, along, Stroke::new((side / 90.0).max(2.0), Color32::from_gray(225))));
        for (i, colour) in self.colours().into_iter().enumerate() {
            let [r, g, b] = crate::geometry::colour(colour);
            let middle = letters && i % 9 == 4;
            let (at, size) = (on(points[i]), if middle { size * 1.35 } else { size });
            painter.circle(at, size, Color32::from_rgb(r, g, b), Stroke::new((side / 200.0).max(1.0), Color32::BLACK));
            if middle {
                // On the middle point, the one that stays: beside the points a letter was in the way of others
                let light = 299 * u32::from(r) + 587 * u32::from(g) + 114 * u32::from(b) > 95_000;
                let ink = if light { Color32::BLACK } else { Color32::WHITE };
                painter.text(at, egui::Align2::CENTER_CENTER, &"URFDLB"[i / 9..=i / 9], egui::FontId::proportional(size * 1.45), ink);
            }
        }
        response
    }

    /// The colour numbers drawn
    fn colours(&self) -> [u8; 54] {
        self.read.unwrap_or_else(|| self.cube.stickers().map(|sticker| self.look[sticker as usize]))
    }

    /// The cube as it stands, turned by `placed`, in a square of the screen; `flipped`: left and right swapped, as in a mirror
    fn draw(&self, ui: &Ui, rect: egui::Rect, placed: &Mat3, flipped: bool) {
        let side = rect.width();
        let mut pieces = quads(&self.colours(), self.turning, placed);
        if flipped {
            pieces.iter_mut().flat_map(|piece| &mut piece.points).for_each(|point| point[0] = -point[0]);
        }
        // What: a cube partly scrolled out of sight goes to the painter. Why: the graphics card's drawing area is cut to the
        // window, and the whole cube was then squeezed into what is left of it. [Claude Opus 5.6, 2026-12-23]
        if self.gpu && gpu::ready(ui.ctx()) && ui.clip_rect().contains_rect(rect) {
            let mut vertices = Vec::new();
            let indices = mesh::build(&pieces, side * ui.ctx().pixels_per_point(), &mut vertices);
            let callback = CubeCallback { slot: gpu::next_slot(ui.ctx()), vertices, indices };
            ui.painter().add(egui_wgpu::Callback::new_paint_callback(rect, callback));
        } else {
            paint(&ui.painter_at(rect), rect, &pieces);
        }
        if let Some(hint) = self.hint.filter(|_| !self.busy()) {
            point(&ui.painter_at(rect), rect, &arrows(hint, placed), flipped);
        }
    }
}

/// What: arrows drawn on the cube, violet with a white edge. Why that colour: no sticker has it, and the edge keeps it apart
/// from all six. [Claude Opus 5.6, 2026-12-24]
fn point(painter: &egui::Painter, rect: egui::Rect, arrows: &[Arrow], flipped: bool) {
    let half = rect.width() / 2.0;
    let on = |[x, y]: [f32; 2]| rect.center() + Vec2::new(if flipped { -x } else { x }, y) * half;
    let width = (half * 0.05).max(2.5);
    let violet = Color32::from_rgb(0x7A, 0x2F, 0xF2);
    for (grown, colour) in [(width * 0.8, Color32::WHITE), (0.0, violet)] {
        for arrow in arrows {
            painter.add(Shape::line(arrow.points.iter().map(|&p| on(p)).collect(), Stroke::new(width + grown, colour)));
            painter.add(Shape::convex_polygon(arrow.head.map(on).to_vec(), colour, Stroke::new(grown, colour)));
        }
    }
    for at in arrows.iter().filter_map(|arrow| arrow.twice).map(on) {
        let radius = (half * 0.085).max(8.0);
        painter.circle(at, radius, violet, Stroke::new(width * 0.5, Color32::WHITE));
        painter.text(at, egui::Align2::CENTER_CENTER, "2", egui::FontId::proportional(radius * 1.5), Color32::WHITE);
    }
}

/// What: a cube that does not move, drawn small, from colour numbers (`ANY` for a sticker that does not matter). Why not a
/// `CubeView`: a set of algorithms shows hundreds, and only those in sight cost anything this way. [Claude Opus 5.6, 2026-12-23]
pub fn still(ui: &mut Ui, side: f32, colours: &[u8; 54], sense: Sense) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(side), sense);
    if ui.is_rect_visible(rect) {
        paint(&ui.painter_at(rect), rect, &quads(colours, None, &view(START_YAW, START_PITCH)));
    }
    response
}

/// What: the top layer seen from above, as cubers' sheets show a case: the top's nine stickers, and the row under each of
/// its four sides, laid flat round it. [Claude Opus 5.6, 2026-12-23]
pub fn top(ui: &mut Ui, side: f32, colours: &[u8; 54], sense: Sense) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(side), sense);
    if !ui.is_rect_visible(rect) {
        return response;
    }
    let painter = ui.painter_at(rect);
    // Three cells of the top and a thin one on each side
    let cell = side / 4.0;
    let thin = cell * 0.36;
    let origin = rect.min + Vec2::splat((side - 3.0 * cell) / 2.0);
    let paint = |rect: egui::Rect, sticker: usize| {
        let [r, g, b] = crate::geometry::colour(colours[sticker]);
        painter.rect_filled(rect.shrink(cell * 0.05), cell * 0.08, Color32::from_rgb(r, g, b));
    };
    painter.rect_filled(egui::Rect::from_min_size(origin, Vec2::splat(3.0 * cell)), cell * 0.1, Color32::BLACK);
    for i in 0..9 {
        let at = origin + Vec2::new((i % 3) as f32, (i / 3) as f32) * cell;
        paint(egui::Rect::from_min_size(at, Vec2::splat(cell)), i);
    }
    let end = origin + Vec2::splat(3.0 * cell);
    for i in 0..3 {
        let along = i as f32 * cell;
        let (wide, tall) = (Vec2::new(cell, thin), Vec2::new(thin, cell));
        // Front, back, right and left, each face's upper row as it lies against the top
        paint(egui::Rect::from_min_size(Pos2::new(origin.x + along, end.y), wide), 18 + i);
        paint(egui::Rect::from_min_size(Pos2::new(origin.x + along, origin.y - thin), wide), 45 + 2 - i);
        paint(egui::Rect::from_min_size(Pos2::new(end.x, origin.y + along), tall), 9 + 2 - i);
        paint(egui::Rect::from_min_size(Pos2::new(origin.x - thin, origin.y + along), tall), 36 + i);
    }
    response
}

/// The pieces with egui's painter: the fallback where there is no wgpu
fn paint(painter: &egui::Painter, rect: egui::Rect, pieces: &[Quad]) {
    let (centre, half) = (rect.center(), rect.width() / 2.0);
    for quad in pieces {
        let points: Vec<Pos2> = quad.points.iter().map(|p| Pos2::new(centre.x + p[0] * half, centre.y + p[1] * half)).collect();
        let [r, g, b] = quad.colour;
        painter.add(Shape::convex_polygon(points, Color32::from_rgb(r, g, b), Stroke::NONE));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::ANY;

    /// One frame of a `CubeView` in a headless egui, and the shapes it painted
    fn frame(view: &mut CubeView, ctx: &egui::Context) -> Vec<egui::epaint::ClippedShape> {
        ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                view.show(ui, 200.0);
            });
        })
        .shapes
    }

    fn callbacks(shapes: &[egui::epaint::ClippedShape]) -> usize {
        shapes.iter().filter(|s| matches!(s.shape, Shape::Callback(_))).count()
    }

    /// Breaks if the view from behind shows a face the first one shows already: together they must show all six. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn the_two_views_show_all_six_faces() {
        let colours = |placed: &Mat3| {
            let mut seen: Vec<[u8; 3]> = quads(&Cube::solved().colors(), None, placed).iter().map(|quad| quad.colour).collect();
            seen.retain(|colour| *colour != [0, 0, 0]);
            seen.sort_unstable();
            seen.dedup();
            seen
        };
        let (front, behind) = (colours(&view(START_YAW, START_PITCH)), colours(&view(START_YAW + 180.0, -START_PITCH)));
        assert_eq!((front.len(), behind.len()), (3, 3));
        assert!(front.iter().all(|colour| !behind.contains(colour)));
    }

    /// Breaks if a cube seen by a camera is drawn from elsewhere than the camera's place, is not flipped with a mirrored
    /// picture, or if stickers not known are drawn in a colour. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn a_cube_is_drawn_as_the_camera_sees_it() {
        let ctx = egui::Context::default();
        let mut shown = CubeView::new(Cube::solved());
        shown.gpu = false;
        // Turned a little to the right: the green side in front, the orange one beside it on the camera's left
        shown.held = view(30.0, 0.0);
        // Where the stickers of a colour are, left to right; None: not in sight
        let mut across = |camera: Option<bool>, read: Option<[u8; 54]>, colour: usize| {
            (shown.camera, shown.read) = (camera, read);
            let [r, g, b] = crate::geometry::colour(colour as u8);
            let middles: Vec<f32> = frame(&mut shown, &ctx)
                .iter()
                .filter_map(|clipped| match &clipped.shape {
                    Shape::Path(path) if path.fill == Color32::from_rgb(r, g, b) => {
                        Some(path.points.iter().map(|p| p.x).sum::<f32>() / path.points.len() as f32)
                    }
                    _ => None,
                })
                .collect();
            (!middles.is_empty()).then(|| middles.iter().sum::<f32>() / middles.len() as f32)
        };
        let (green, orange) = (across(Some(false), None, 2).unwrap(), across(Some(false), None, 4).unwrap());
        assert!(orange < green, "orange at {orange}, green at {green}");
        assert_eq!(across(Some(false), None, 0), None, "level with the camera, the white side is not in sight");
        assert!(across(None, None, 0).is_some(), "the usual view is from a little above");
        let (green, orange) = (across(Some(true), None, 2).unwrap(), across(Some(true), None, 4).unwrap());
        assert!(orange > green, "mirrored: orange at {orange}, green at {green}");
        assert_eq!(across(Some(false), Some([ANY; 54]), 2), None);
        assert!(across(Some(false), Some([ANY; 54]), ANY as usize).is_some());
    }

    /// Breaks if a cube with stickers of its own is drawn as the usual one, or the next turn is not shown, or is shown over a
    /// layer that moves. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn a_cube_shows_its_own_stickers_and_the_turn_to_make() {
        let ctx = egui::Context::default();
        let mut shown = CubeView::new(Cube::solved().apply("U"));
        shown.gpu = false;
        shown.look = std::array::from_fn(|i| [0, 1, 2, 5, 4, 3][i / 9]);
        assert_eq!(shown.colours()[27..36], [5; 9], "blue opposite white");
        shown.look[8] = 1;
        assert_eq!(shown.colours().iter().filter(|&&c| c == 1).count(), 10);
        let plain = frame(&mut shown, &ctx).len();
        shown.hint = sliding("R");
        assert!(frame(&mut shown, &ctx).len() > plain);
        shown.play("R");
        let moving = frame(&mut shown, &ctx).len();
        shown.hint = None;
        assert_eq!(frame(&mut shown, &ctx).len(), moving);
    }

    /// Breaks if a sticker of the flat top is drawn on the wrong side: each must lie next to the sticker of the top it
    /// shares a piece with, which the cube itself tells. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn the_flat_top_lies_as_the_cube_does() {
        let ctx = egui::Context::default();
        // A colour number for each place, one at a time
        let place_of = |sticker: usize| {
            let mut colours = [ANY; 54];
            colours[sticker] = 1;
            let shapes = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| drop(top(ui, 100.0, &colours, Sense::hover())));
            });
            let red = Color32::from_rgb(200, 36, 44);
            let found = shapes.shapes.iter().find_map(|clipped| match &clipped.shape {
                Shape::Rect(rect) if rect.fill == red => Some(rect.rect.center()),
                _ => None,
            });
            found.unwrap_or_else(|| panic!("sticker {sticker} is not drawn"))
        };
        for face in [1, 2, 4, 5] {
            for i in 0..3 {
                let side = crate::geometry::sticker(face * 9 + i).centre;
                let near = (0..9).min_by(|&a, &b| {
                    let far = |j: usize| {
                        let up = crate::geometry::sticker(j).centre;
                        (up[0] - side[0]).hypot(up[2] - side[2])
                    };
                    far(a).total_cmp(&far(b))
                });
                assert!((place_of(face * 9 + i) - place_of(near.unwrap())).length() < 100.0 / 4.0, "face {face}, {i}");
            }
        }
    }

    /// Breaks if the second view moves the turns on, or draws nothing. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn a_second_view_only_draws() {
        let ctx = egui::Context::default();
        let mut cube = CubeView::new(Cube::solved());
        cube.play("R");
        let pass = |cube: &mut CubeView, two: bool| {
            let drawn = ctx.run(egui::RawInput { time: Some(1.0), ..Default::default() }, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    cube.show(ui, 100.0);
                    if two {
                        cube.show_too(ui, 100.0, &IDENTITY, true);
                    }
                });
            });
            drawn.shapes.len()
        };
        let one = pass(&mut cube, false);
        assert!(pass(&mut cube, true) > one);
        assert!(cube.busy() && cube.cube().colors() == Cube::solved().apply("R").colors());
    }

    #[test]
    fn dragging_turns_the_eye_and_stops_at_the_poles() {
        assert_eq!(dragged(10.0, 20.0, Vec2::new(4.0, -6.0)), (12.0, 17.0));
        // The pitch stops at ±89° however far the mouse goes; the yaw wraps round
        assert_eq!(dragged(0.0, 80.0, Vec2::new(0.0, 1000.0)).1, 89.0);
        assert_eq!(dragged(0.0, -80.0, Vec2::new(0.0, -1000.0)).1, -89.0);
        assert_eq!(dragged(359.0, 0.0, Vec2::new(4.0, 0.0)).0, 1.0);
        assert_eq!(dragged(1.0, 0.0, Vec2::new(-4.0, 0.0)).0, -1.0);
    }

    /// Fails if `reset_view` leaves the eye anywhere but where `new` put it. [Claude Sonnet 5.5, 2026-12-22]
    #[test]
    fn reset_view_returns_to_the_start() {
        let mut view = CubeView::new(Cube::solved());
        let start = (view.yaw, view.pitch);
        (view.yaw, view.pitch) = dragged(view.yaw, view.pitch, Vec2::new(50.0, 70.0));
        assert_ne!((view.yaw, view.pitch), start);
        view.reset_view();
        assert_eq!((view.yaw, view.pitch), start);
    }

    /// Breaks if two quick clicks on the cube do not put the eye back, or one click does. The clicks are the events a
    /// window would send. [Claude Opus 5.6, 2026-12-22]
    #[test]
    fn a_double_click_puts_the_eye_back() {
        let ctx = egui::Context::default();
        let mut view = CubeView::new(Cube::solved());
        let start = (view.yaw, view.pitch);
        let turned = (start.0 + 40.0, start.1 - 25.0);
        (view.yaw, view.pitch) = turned;
        let at = egui::pos2(100.0, 100.0);
        let pass = |view: &mut CubeView, time: f64, events: Vec<egui::Event>| {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, Vec2::splat(300.0))),
                time: Some(time),
                events,
                ..Default::default()
            };
            let _ = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    view.show(ui, 200.0);
                });
            });
        };
        let button = |pressed| egui::Event::PointerButton {
            pos: at,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::default(),
        };
        pass(&mut view, 0.0, vec![egui::Event::PointerMoved(at)]);
        pass(&mut view, 0.02, vec![button(true)]);
        pass(&mut view, 0.04, vec![button(false)]);
        assert_eq!((view.yaw, view.pitch), turned, "one click turns nothing");
        pass(&mut view, 0.10, vec![button(true)]);
        pass(&mut view, 0.12, vec![button(false)]);
        assert_eq!((view.yaw, view.pitch), start);
    }

    #[test]
    fn the_cube_goes_to_the_gpu_only_once_it_is_ready() {
        let ctx = egui::Context::default();
        let mut view = CubeView::new(Cube::solved());
        // No `gpu::init` yet: the painter draws polygons, no callback
        let shapes = frame(&mut view, &ctx);
        assert_eq!(callbacks(&shapes), 0);
        assert!(!shapes.is_empty());
        gpu::mark_ready(&ctx);
        assert_eq!(callbacks(&frame(&mut view, &ctx)), 1);
        // The setting turns it off again
        view.gpu = false;
        assert_eq!(callbacks(&frame(&mut view, &ctx)), 0);
    }

    /// Breaks if a cube that a page's edge cuts is drawn by the graphics card: it came out squashed, seen in a real window.
    /// [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn a_cube_partly_out_of_sight_is_drawn_whole_by_the_painter() {
        let ctx = egui::Context::default();
        gpu::mark_ready(&ctx);
        let mut cube = CubeView::new(Cube::solved());
        let mut drawn = |room: f32| {
            let shapes = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    egui::ScrollArea::vertical().max_height(room).show(ui, |ui| drop(cube.show(ui, 200.0)));
                });
            });
            (callbacks(&shapes.shapes), shapes.shapes.iter().filter(|shape| matches!(shape.shape, Shape::Path(_))).count())
        };
        let (card, painter) = drawn(300.0);
        assert_eq!((card, painter), (1, 0), "in sight");
        let (card, painter) = drawn(120.0);
        assert!(card == 0 && painter > 20, "cut: {card} by the card, {painter} pieces by the painter");
    }

    #[test]
    fn cubes_shown_together_get_a_slot_each_and_start_again_next_frame() {
        let ctx = egui::Context::default();
        gpu::mark_ready(&ctx);
        let slots = |ctx: &egui::Context| {
            let mut slots = Vec::new();
            let _ = ctx.run(egui::RawInput::default(), |ctx| {
                slots.extend([gpu::next_slot(ctx), gpu::next_slot(ctx)]);
            });
            slots
        };
        assert_eq!(slots(&ctx), [0, 1]);
        assert_eq!(slots(&ctx), [0, 1]);
    }

    #[test]
    fn what_slides_is_told_from_the_rest() {
        let (own, middle, two) = ([true, false, false], [false, true, false], [true, true, false]);
        for (token, want) in [
            ("U", (0, own, 1.0)),
            ("B'", (5, own, -1.0)),
            ("R2", (1, own, 2.0)),
            ("R2'", (1, own, 2.0)),
            ("M", (4, middle, 1.0)),
            ("E'", (3, middle, -1.0)),
            ("S2", (2, middle, 2.0)),
            ("r", (1, two, 1.0)),
            ("Lw'", (4, two, -1.0)),
        ] {
            assert_eq!(sliding(token), Some(want), "{token}");
        }
        for other in ["", "x", "y2", "z'", "R4", "5U", "Q"] {
            assert_eq!(sliding(other), None, "{other}");
        }
    }

    /// Breaks if a dot or a circle reaches past the picture's square, where it is cut, at rest or on the way. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn the_circles_stay_in_their_square() {
        let ctx = egui::Context::default();
        for (side, turn) in [100.0, 134.0, 400.0].into_iter().flat_map(|side| ["Rw", "U", "f'", "Dw2", "l", "b"].map(|turn| (side, turn))) {
            let mut cube = CubeView::new(Cube::solved());
            cube.play(turn);
            for step in 0..20 {
                cube.turning = cube.advance(f64::from(step) * 0.01);
                let mut square = egui::Rect::NOTHING;
                let drawn = ctx.run(egui::RawInput::default(), |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| square = cube.show_circles(ui, side, false).rect);
                });
                for clipped in &drawn.shapes {
                    if let Shape::Circle(round) = &clipped.shape {
                        let reach = egui::Rect::from_center_size(round.center, Vec2::splat(2.0 * round.radius + round.stroke.width));
                        assert!(square.contains_rect(reach), "{turn}, step {step}: {reach:?} is past {square:?}");
                    }
                }
            }
        }
    }

    /// Breaks if a slice or a wide move jumps, leaves another cube than the move does, or goes on after the cube was set
    /// anew in the middle of it, as a step back in a replay does. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn slices_and_wide_moves_slide_and_end_on_the_cube_they_make() {
        let start = Cube::solved().apply("R U2 F' L D2 B R'");
        for token in ["M", "M'", "M2", "E", "E'", "E2", "S", "S'", "S2", "r", "Uw'", "f2", "Lw", "d'", "b"] {
            let mut view = CubeView::new(start.clone());
            view.play(token);
            view.advance(0.0);
            let half = view.advance(0.09).unwrap_or_else(|| panic!("{token} jumps"));
            assert!(half.layers[1] && half.angle != 0.0, "{token}: {half:?}");
            assert_eq!(view.advance(5.0), None);
            assert_eq!(view.cube.stickers(), start.apply(token).stickers(), "{token}");
            view.play(token);
            view.advance(6.0);
            assert!(view.advance(6.09).is_some());
            view.set(start.clone());
            assert_eq!(view.advance(6.1), None);
            assert_eq!(view.cube.stickers(), start.stickers(), "{token}: set anew");
        }
    }

    #[test]
    fn moves_are_played_in_order_and_end_on_the_cube_they_make() {
        let mut view = CubeView::new(Cube::solved());
        for token in ["R", "y", "U2", "M", "F'"] {
            view.play(token);
        }
        let want = Cube::solved().apply("R y U2 M F'");
        assert_eq!(view.cube().colors(), want.colors());
        // Mid-way through the first: the R layer is turning, nothing is applied yet
        assert_eq!(view.advance(0.0), Some(Turning::of_face(1, 0.0)));
        let turning = view.advance(0.01).unwrap();
        assert!(turning.face == 1 && turning.angle > 0.0 && turning.angle < std::f32::consts::FRAC_PI_2);
        assert!(view.busy());
        // Long after: all played, the cube at rest
        let mut now = 0.0;
        while view.busy() {
            now += 0.05;
            view.advance(now);
            assert!(now < 10.0, "the moves never end");
        }
        assert_eq!(view.advance(now + 1.0), None);
        assert_eq!(view.cube().colors(), want.colors());
        // A cube set at once drops what was waiting
        view.play("L");
        view.set(Cube::solved());
        assert!(!view.busy() && view.cube().colors() == Cube::solved().colors());
    }
}
