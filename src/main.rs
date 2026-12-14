use std::process::ExitCode;

use ascii_image_studio::cli::Cli;
use ascii_image_studio::pipeline::{load_rgb_grid, pixelize, save_pixel_grid};
use clap::Parser;

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("错误: {error:#}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> anyhow::Result<()> {
    let (cfg, output_path) = cli.into_config()?;
    let src = load_rgb_grid(&cli.input)?;
    let grid = pixelize(&src, &cfg)?;
    let scale = cfg.scale.resolve(grid.width);
    let (out_w, out_h) = save_pixel_grid(&grid, scale, &output_path)?;
    println!(
        "Saved {out_w}x{out_h} ({}x{} @ {scale}x, {} colors) -> {}",
        grid.width,
        grid.height,
        grid.unique_color_count(),
        output_path.display()
    );
    Ok(())
}
