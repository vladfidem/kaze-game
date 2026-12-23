pub mod i18n;
pub mod renderer;

pub fn run() {
    if let Err(err) = renderer::run() {
        log::error!("KAZE client exited with error: {err}");
    }
}
