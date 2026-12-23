pub mod audio;
pub mod haptics;
pub mod i18n;
pub mod input;
pub mod leaderboard;
pub mod meshes;
pub mod renderer;
pub mod storage;
pub mod ui;

pub fn run() {
    if let Err(err) = renderer::run() {
        log::error!("KAZE client exited with error: {err}");
    }
}
