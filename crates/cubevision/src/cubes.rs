//! The cube on screen as the live mode and the replay show it: turned as the one in the hands or kept still, alone or with
//! a second one beside it. Why one place: both modes have the same switches and remember them together.
//! [Claude Opus 5.6, 2026-12-23]

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use cube_decode::orientation::{Mat3, Quat, quat_conj, quat_mul, quat_of, slerp};
use cube_view::CubeView;
use eframe::egui;

use crate::replay::matrix;
use crate::theme;

/// The second cube
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Second {
    #[default]
    None,
    /// The three faces the first one hides
    Behind,
    /// The same side, kept still while the first one turns
    Still,
    /// No cube: its stickers as points on nine circles, a circle for each layer. [Claude Opus 5.6, 2026-12-23]
    Circles,
}

impl Second {
    pub const ALL: [Second; 4] = [Second::None, Second::Behind, Second::Still, Second::Circles];

    /// Its name in the settings' file
    pub fn key(self) -> &'static str {
        match self {
            Second::None => "none",
            Second::Behind => "behind",
            Second::Still => "still",
            Second::Circles => "circles",
        }
    }

    pub fn of(key: &str) -> Option<Second> {
        Second::ALL.into_iter().find(|second| second.key() == key)
    }

    fn label(self) -> &'static str {
        match self {
            Second::None => "One cube",
            Second::Behind => "Front and back",
            Second::Still => "Turning and still",
            Second::Circles => "Cube and circles",
        }
    }
}

/// What the user chose, shared by the first screen (which saves it) and the modes (which change it)
#[derive(Debug, Default)]
pub struct Look {
    spin: AtomicBool,
    second: AtomicU8,
}

impl Look {
    pub fn new(spin: bool, second: Second) -> Self {
        Look { spin: AtomicBool::new(spin), second: AtomicU8::new(second as u8) }
    }

    /// Whether the cube turns as the one in the hands
    pub fn spin(&self) -> bool {
        self.spin.load(Ordering::Relaxed)
    }

    pub fn second(&self) -> Second {
        Second::ALL.into_iter().find(|second| *second as u8 == self.second.load(Ordering::Relaxed)).unwrap_or_default()
    }

    /// The switches, for a screen's top bar (drawn from the right). `why_not`: why the cube cannot turn as the one in the
    /// hands, said in place of the switch's own words
    pub fn controls(&self, ui: &mut egui::Ui, why_not: Option<&str>) {
        let mut second = self.second();
        egui::ComboBox::from_id_salt("second cube").selected_text(second.label()).width(170.0).show_ui(ui, |ui| {
            for one in Second::ALL {
                ui.selectable_value(&mut second, one, one.label());
            }
        });
        self.second.store(second as u8, Ordering::Relaxed);
        let mut spin = self.spin() && why_not.is_none();
        let switch = ui.add_enabled(why_not.is_none(), egui::Button::selectable(spin, "Turn with my cube"));
        let switch =
            switch.on_hover_text("The cube on screen turns the way you hold yours").on_disabled_hover_text(why_not.unwrap_or_default());
        if switch.clicked() {
            spin = !spin;
            self.spin.store(spin, Ordering::Relaxed);
        }
    }
}

/// Seconds the cube on screen takes to make most of the way to where the camera saw it: the reader's small tremors are
/// smoothed, a turn is still followed at once to the eye
const CATCH_UP: f64 = 0.06;
/// Under this it has arrived, degrees
const ARRIVED: f64 = 0.2;

/// What: how the cube is held on screen, moving smoothly to how it was last seen. Why: the camera gives 30 holds a second,
/// or 6 on a slow computer, and the screen draws 60 or 120 times.
#[derive(Clone, Debug)]
pub struct Glide {
    shown: Quat,
    at: Option<f64>,
}

impl Default for Glide {
    fn default() -> Self {
        Glide { shown: [1.0, 0.0, 0.0, 0.0], at: None }
    }
}

impl Glide {
    /// On to `wanted`, at `now` (seconds). Whether it is still on its way
    pub fn towards(&mut self, wanted: &Mat3, now: f64) -> bool {
        let wanted = quat_of(wanted);
        let elapsed = self.at.map_or(f64::INFINITY, |at| (now - at).max(0.0));
        self.at = Some(now);
        self.shown = slerp(&self.shown, &wanted, 1.0 - (-elapsed / CATCH_UP).exp());
        let left = 2.0 * quat_mul(&quat_conj(&self.shown), &wanted)[0].abs().min(1.0).acos().to_degrees();
        left > ARRIVED
    }

    pub fn held(&self) -> [[f32; 3]; 3] {
        matrix(&self.shown)
    }
}

/// The side of each cube in a room of this size, for one or two of them next to each other
fn side(room: egui::Vec2, two: bool, gap: f32) -> f32 {
    let width = if two { (room.x - gap) / 2.0 } else { room.x };
    width.min(room.y).max(40.0)
}

/// What: the cube, and the second one when asked for, in the middle of a room. `still`: how the second one is held when it
/// is the one that stays still. The first is drawn as `cube.held` says.
pub fn show(ui: &mut egui::Ui, cube: &mut CubeView, room: egui::Vec2, second: Second, still: &[[f32; 3]; 3]) {
    let two = second != Second::None;
    let gap = ui.spacing().item_spacing.x;
    // Room for the words under them
    let side = side(room - egui::vec2(0.0, if two { 18.0 } else { 0.0 }), two, gap);
    let wide = if two { side * 2.0 + gap } else { side };
    // Its height is told, so that a video beside it stands level with it: a plain row starts from the middle of the video and
    // hung below it, onto the moves. [Claude Opus 5.6, 2026-12-23]
    let taken = egui::vec2(ui.available_width().min(room.x), if two { side + 18.0 } else { side });
    ui.allocate_ui_with_layout(taken, egui::Layout::left_to_right(egui::Align::Min), |ui| {
        ui.add_space(((ui.available_width().min(room.x) - wide) / 2.0).max(0.0));
        if !two {
            cube.show(ui, side);
            return;
        }
        let named = |ui: &mut egui::Ui, name: &str, draw: &mut dyn FnMut(&mut egui::Ui)| {
            ui.allocate_ui_with_layout(egui::vec2(side, side + 18.0), egui::Layout::top_down(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                draw(ui);
                ui.label(theme::faint(name));
            });
        };
        let (first, other) = match second {
            Second::Behind => ("Front", "Back"),
            Second::Circles => ("Cube", "Circles"),
            _ => ("Turning", "Still"),
        };
        named(ui, first, &mut |ui| drop(cube.show(ui, side)));
        if second == Second::Circles {
            named(ui, other, &mut |ui| drop(cube.show_circles(ui, side, false)));
            return;
        }
        let held = if second == Second::Behind { cube.held } else { *still };
        named(ui, other, &mut |ui| drop(cube.show_too(ui, side, &held, second == Second::Behind)));
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use cube_decode::orientation::{IDENTITY, rotation_of};

    /// Breaks if a choice is not kept as it was made. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn a_choice_is_kept() {
        for second in Second::ALL {
            assert_eq!((Second::of(second.key()), Look::new(true, second).second()), (Some(second), second));
        }
        assert_eq!(Second::of("three"), None);
        assert!(Look::new(true, Second::None).spin() && !Look::default().spin());
    }

    /// Breaks if the cube jumps to a new hold, never gets there, or starts from somewhere else than where the cube is first
    /// seen. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn the_cube_glides_to_where_it_was_seen() {
        let mut glide = Glide::default();
        assert!(!glide.towards(&IDENTITY, 10.0));
        let y = rotation_of("y");
        assert!(glide.towards(&y, 10.016), "a frame later it is on its way");
        let part = glide.held()[0][0];
        assert!(part > 0.0 && part < 1.0, "{part}");
        let frames = (1..120).take_while(|i| glide.towards(&y, 10.016 + f64::from(*i) / 60.0)).count();
        assert!(frames < 40, "{frames} frames");
        assert!(glide.held()[0][0].abs() < 0.01);
        // Seen first already turned: there at once
        assert!(!Glide::default().towards(&y, 3.0));
    }

    /// Breaks if two cubes do not fit where one did. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn two_cubes_share_the_room() {
        let room = egui::vec2(300.0, 200.0);
        assert_eq!((side(room, false, 10.0), side(room, true, 10.0)), (200.0, 145.0));
        assert_eq!(side(egui::vec2(900.0, 200.0), true, 10.0), 200.0);
    }
}
